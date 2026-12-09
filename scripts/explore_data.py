import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = "DeepPavlov/rubert-base-cased"
SEED = 42
DIGITS = re.compile(r"\d+(?:[.,]\d+)?")
WORD_NUMBER = re.compile(
    r"\b(?:один|одна|одно|одну|два|две|двух|три|четыре|пять|шесть|семь|восемь|"
    r"девять|десять|одиннадцать|двенадцать|пятнадцать|двадцать|тридцать|сорок|"
    r"пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|"
    r"тысяч\w*|миллион\w*|миллиард\w*|полмиллиона|полтора|косарь|косар\w*|лям\w*)\b",
    re.IGNORECASE,
)
UNIT = re.compile(r"(?:тыс|т\.р\.|млн|миллион|лям|₽|руб|рубл|\d\s*[кk](?![а-яa-z]))", re.I)
RANGE = re.compile(r"(?:\d+\s*(?:-|–|—|до)\s*\d+|от\s+\d+\s+до\s+\d+)", re.I)
PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>")
ESCAPED_UNICODE = re.compile(r"\\u[0-9a-fA-F]{4}")


def load(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def num_percent(count, total):
    return f"{count} / {total} ({100 * count / total:.1f}%)" if total else "0 / 0"


def buyer_messages(row):
    return [message.get("text") or "" for message in json.loads(row["payload"]) if not message["side"]]


def build_context(row):
    parts = []
    spans = []
    size = 0
    for message in json.loads(row["payload"]):
        prefix = "ПРОДАВЕЦ: " if message["side"] else "ПОКУПАТЕЛЬ: "
        text = message.get("text") or ""
        part = prefix + text + "\n"
        if not message["side"] and row["target"] != "NONE":
            target = row["target"]
            pos = text.find(target)
            while pos >= 0:
                spans.append((size + len(prefix) + pos, size + len(prefix) + pos + len(target)))
                pos = text.find(target, pos + 1)
        parts.append(part)
        size += len(part)
    return "".join(parts), spans


def classify_format(target):
    features = []
    if DIGITS.search(target):
        features.append("есть цифры")
    if WORD_NUMBER.search(target):
        features.append("есть числительные или разряды словами")
    if UNIT.search(target):
        features.append("есть обозначение разряда или валюты")
    if re.search(r"\d[.,]\d", target):
        features.append("десятичный разделитель")
    if re.search(r"\d\s+\d", target):
        features.append("цифры разделены пробелом")
    if RANGE.search(target):
        features.append("похоже на диапазон")
    if not DIGITS.search(target):
        features.append("без цифр")
    return features


def sample_examples(rows, title, rng, n=5):
    print(f"\n{title} (случайная выборка до {n}):")
    for row in rng.sample(rows, min(n, len(rows))):
        print(f"\n  chat_id={row['chat_id']} vertical={row['vertical']} target={row['target']!r}")
        for message in json.loads(row["payload"]):
            role = "продавец" if message["side"] else "покупатель"
            print(f"  {role}: {message.get('text') or ''}")


def analyze(name, rows, tokenizer):
    rng = random.Random(SEED)
    positive = [row for row in rows if row["target"] != "NONE"]
    negatives = [row for row in rows if row["target"] == "NONE"]
    print(f"\n{'=' * 20} {name} {'=' * 20}")
    print(f"Диалогов: {len(rows)}; с ценой: {len(positive)}; NONE: {len(negatives)}")
    formats = Counter(feature for row in positive for feature in classify_format(row["target"]))
    print("\n1. Форматы таргета (признаки пересекаются; проценты от диалогов с ценой):")
    for feature, count in formats.most_common():
        print(f"  {feature}: {num_percent(count, len(positive))}")
    print("  Самые частые таргеты:", Counter(row["target"] for row in positive).most_common(15))
    sample_examples([r for r in positive if not DIGITS.search(r["target"])], "Таргеты без цифр", rng)

    numeric_groups = Counter()
    multiple = []
    range_rows = []
    none_digits = []
    repeated = []
    embedded = []
    for row in rows:
        messages = buyer_messages(row)
        text = "\n".join(messages)
        text = ESCAPED_UNICODE.sub(" ", PLACEHOLDER.sub(" ", text))
        numbers = DIGITS.findall(text)
        count = len(numbers)
        numeric_groups["0" if count == 0 else "1" if count == 1 else "2+"] += 1
        if row["target"] == "NONE" and numbers:
            none_digits.append(row)
        if row["target"] != "NONE":
            if count >= 2:
                multiple.append(row)
            if RANGE.search(text):
                range_rows.append(row)
            target = row["target"]
            occurrences = []
            for msg in messages:
                start = 0
                while (position := msg.find(target, start)) != -1:
                    end = position + len(target)
                    adjacent = (
                        target[0].isdigit() and position > 0 and msg[position - 1].isdigit()
                    ) or (
                        target[-1].isdigit() and end < len(msg) and msg[end].isdigit()
                    )
                    occurrences.append(adjacent)
                    start = position + 1
            if len(occurrences) > 1:
                repeated.append(row)
            if occurrences and all(occurrences):
                embedded.append(row)

    print("\n2. Числовые записи у покупателя (любые числа, не только цены):")
    print("  Все диалоги, 0 / 1 / 2+ записей:", dict(numeric_groups))
    print("  С ценой и 2+ числовыми записями:", num_percent(len(multiple), len(positive)))
    print("  С ценой и похожей на диапазон записью:", num_percent(len(range_rows), len(positive)))
    sample_examples(multiple, "Два или более числа у покупателя", rng)
    sample_examples(range_rows, "Записи, похожие на диапазон", rng, n=3)

    print("\n3. NONE и числовые записи покупателя:")
    print("  Покупатель написал хотя бы одну запись цифрами:", num_percent(len(none_digits), len(negatives)))
    sample_examples(none_digits, "NONE с цифрами у покупателя", rng)

    print("\n4. Повторные совпадения таргета:")
    print("  Несколько подстрок у покупателя:", num_percent(len(repeated), len(positive)))
    print("  Все подстроки примыкают к цифрам:", num_percent(len(embedded), len(positive)))
    sample_examples(repeated, "Таргет встречается несколько раз", rng)
    sample_examples(embedded, "Совпадения только внутри числа", rng)

    print("\n5. Длина диалогов в токенах и положение ответов:")
    lengths = []
    at_start = Counter()
    at_end = Counter()
    valid = 0
    missing = 0
    for row in rows:
        text, spans = build_context(row)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
        offsets = encoded["offset_mapping"]
        lengths.append(len(offsets) + 2)
        if row["target"] == "NONE":
            continue
        matches = []
        for start, end in spans:
            hits = [i for i, (left, right) in enumerate(offsets) if left < end and right > start]
            if hits:
                matches.append((hits[0], hits[-1]))
        if not matches:
            missing += 1
            continue
        valid += 1
        for limit in (512, 1024):
            capacity = limit - 2
            if any(last < capacity for first, last in matches):
                at_start[limit] += 1
            if any(first >= max(0, len(offsets) - capacity) for first, last in matches):
                at_end[limit] += 1
    quantiles = np.quantile(lengths, [.5, .9, .95, .99, 1])
    print("  Токенизатор:", TOKENIZER, "(2 специальных токена включены в длину)")
    print("  p50 / p90 / p95 / p99 / max:", [round(float(x), 1) for x in quantiles])
    for limit in (512, 1024):
        print(f"  Длиннее {limit} токенов:", num_percent(sum(x > limit for x in lengths), len(rows)))
        print(f"  Найденный ответ целиком в первых {limit - 2} токенах:", num_percent(at_start[limit], valid))
        print(f"  Найденный ответ целиком в последних {limit - 2} токенах:", num_percent(at_end[limit], valid))
    print("  Диалогов с ценой без дословного совпадения у покупателя:", missing)
    print("  Это оценка наличия хотя бы одного совпадения, включая совпадения внутри числа.")


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True, use_fast=True)
    for name in ("train_clean.csv", "val.csv"):
        analyze(name, load(name), tokenizer)


if __name__ == "__main__":
    main()
