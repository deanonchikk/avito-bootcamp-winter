import os
import json
import random
import re
import math
import time
from tempfile import mkdtemp
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

MODEL_NAME = "ai-forever/ruBert-large"
MAX_LENGTH = 256
STRIDE = 64
MAX_ANSWER_TOKENS = 24
BATCH_SIZE = 4
GRAD_ACCUM = 4
EPOCHS = 3
TOP_K = 20
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
HOLDOUT_SIZE = 0.15
DEVICE = torch.device("cuda")

def make_context(payload, vertical):
    parts = [f"Категория: {vertical}\n"]
    buyer_ranges = []
    length = len(parts[0])
    for msg in json.loads(payload):
        marker = "ПРОДАВЕЦ: " if msg["side"] else "ПОКУПАТЕЛЬ: "
        text = msg.get("text") or ""
        parts.append(marker)
        length += len(marker)
        start = length
        parts.append(text)
        length += len(text)
        if not msg["side"]:
            buyer_ranges.append((start, length))
        parts.append("\n")
        length += 1
    return "".join(parts), buyer_ranges

def matching_spans(context, buyer_ranges, target):
    if target == "NONE":
        return []
    spans = []
    for left, right in buyer_ranges:
        start = left
        while True:
            i = context.find(target, start, right)
            if i < 0:
                break
            j = i + len(target)
            left_ok = not (target[0].isalnum() and i > left and context[i - 1].isalnum())
            right_ok = not (target[-1].isalnum() and j < right and context[j].isalnum())
            if left_ok and right_ok:
                spans.append((i, j))
            start = i + 1
    return spans

QUESTION = "Какая максимальная цена приемлема для покупателя?"
def encode_frame(df, training=False):
    features, examples = [], []
    stats = {"positive": 0, "no_literal_span": 0, "not_token_aligned": 0}
    for row in tqdm(df.itertuples(index=False), total=len(df)):
        context, buyer_ranges = make_context(row.payload, row.vertical)
        examples.append({"chat_id": row.chat_id, "vertical": row.vertical, "target": row.target, "context": context, "buyer_ranges": buyer_ranges})
        spans = matching_spans(context, buyer_ranges, row.target)
        encoded = tokenizer(QUESTION, context, truncation="only_second", max_length=MAX_LENGTH, stride=STRIDE, return_overflowing_tokens=True, return_offsets_mapping=True)
        windows = []
        representable = False
        for k in range(len(encoded["input_ids"])):
            ids = encoded["input_ids"][k]
            seq = encoded.sequence_ids(k)
            offsets = [tuple(x) if seq[i] == 1 else None for i, x in enumerate(encoded["offset_mapping"][k])]
            cls = ids.index(tokenizer.cls_token_id)
            starts = {off[0]: i for i, off in enumerate(offsets) if off is not None and off[1] > off[0]}
            ends = {off[1]: i for i, off in enumerate(offsets) if off is not None and off[1] > off[0]}
            aligned = [(starts[a], ends[b]) for a, b in spans if a in starts and b in ends and starts[a] <= ends[b] and ends[b] - starts[a] + 1 <= MAX_ANSWER_TOKENS]
            if aligned:
                representable = True
            a, b = aligned[0] if aligned else (cls, cls)
            feature = {key: encoded[key][k] for key in tokenizer.model_input_names if key in encoded}
            assert "token_type_ids" in feature
            assert all(feature["token_type_ids"][i] == x for i, x in enumerate(seq) if x is not None)
            feature.update({"example_index": len(examples) - 1, "offsets": offsets, "cls_index": cls, "start_positions": a, "end_positions": b})
            windows.append(feature)
        if row.target != "NONE":
            stats["positive"] += 1
            if not spans:
                stats["no_literal_span"] += 1
            elif not representable:
                stats["not_token_aligned"] += 1
        if not training or row.target == "NONE" or representable:
            features.extend(windows)
    print("Диагностика разметки:", stats, "окон:", len(features))
    return examples, features
class Features(Dataset):
    def __init__(self, features, training):
        self.features = features
        self.training = training
    def __len__(self):
        return len(self.features)
    def __getitem__(self, i):
        feature = self.features[i]
        keys = [k for k in tokenizer.model_input_names if k in feature]
        if self.training:
            keys += ["start_positions", "end_positions"]
        return {k: feature[k] for k in keys}


def collate_features(batch):
    labels = {key: torch.tensor([x[key] for x in batch], dtype=torch.long) for key in ("start_positions", "end_positions") if key in batch[0]}
    inputs = [{k: v for k, v in x.items() if k not in labels} for x in batch]
    return {**padding_collator(inputs), **labels}


def decode_window(starts, ends, feature, example, candidates, top_k):
    offsets = feature["offsets"]
    cls_score = float(starts[feature["cls_index"]] + ends[feature["cls_index"]])
    for a, off_a in enumerate(offsets):
        if off_a is None or off_a[0] == off_a[1]:
            continue
        for b in range(a, min(a + MAX_ANSWER_TOKENS, len(offsets))):
            off_b = offsets[b]
            if off_b is None or off_b[0] == off_b[1]:
                continue
            left, right = off_a[0], off_b[1]
            if not any(x <= left < right <= y for x, y in example["buyer_ranges"]):
                continue
            value = example["context"][left:right]
            if not value or value != value.strip() or value == "NONE":
                continue
            score = float(starts[a] + ends[b] - cls_score)
            record = {"span": value, "score": score, "start": left, "end": right, "cls_score": cls_score}
            if top_k == 1:
                current = candidates[0]
                if current is None or score > current["score"] or (score == current["score"] and value < current["span"]):
                    candidates[0] = record
            elif value not in candidates or score > candidates[value]["score"]:
                candidates[value] = record

def predict_candidates(examples, features, top_k=1):
    assert top_k in (1, TOP_K)
    loader = DataLoader(Features(features, False), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_features)
    all_candidates = [[None] if top_k == 1 else {} for _ in examples]
    cursor = 0
    model.eval()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Кандидаты"):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                result = model(**batch)
            starts = result.start_logits.float().cpu().numpy()
            ends = result.end_logits.float().cpu().numpy()
            for i in range(len(starts)):
                feature = features[cursor + i]
                index = feature["example_index"]
                decode_window(starts[i], ends[i], feature, examples[index], all_candidates[index], top_k)
            cursor += len(starts)
    assert cursor == len(features)
    rows, best = [], []
    for ex, candidates in zip(examples, all_candidates):
        ranked = ([candidates[0]] if candidates[0] is not None else []) if top_k == 1 else sorted(candidates.values(), key=lambda x: (-x["score"], x["span"]))[:top_k]
        if top_k > 1:
            for rank, record in enumerate(ranked, 1):
                rows.append({"chat_id": ex["chat_id"], "rank": rank, **record})
        record = ranked[0] if ranked else {"span": "NONE", "score": float("-inf")}
        best.append({"chat_id": ex["chat_id"], "vertical": ex["vertical"], "target": ex["target"], "pred": record["span"], "score": record["score"]})
    return pd.DataFrame(best), pd.DataFrame(rows, columns=["chat_id", "rank", "span", "score", "start", "end", "cls_score"])


def initialize(path):
    global tokenizer, model, padding_collator
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    tokenizer.padding_side = "right"
    padding_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    model = AutoModelForQuestionAnswering.from_pretrained(path).to(DEVICE).eval()
