import argparse
import gc
import hashlib
import importlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

import classic

REPOS = {
    'ruroberta': ('deanonchik/avito-price-ruroberta', '45f090f3254f1d49941a8e9a4136a2dd34c35e24', 4.25),
    'ruroberta_fast': ('deanonchik/avito-price-ruroberta-fast', '79a9fdf197bca56c76a8931f428fb16bb35fed61', .234375),
    'xlmr': ('deanonchik/avito-price-xlmr', 'd02cdff07043a68f165c05cf6210f7c81084186f', -6.7626953125),
    'rubert_large': ('deanonchik/avito-price-rubert-large', 'd47930f04201bd1011f079ee30e986520e477a59', 2.80859375),
}
CLASSIC = ('deanonchik/avito-price-classic-stack', '16ce179e45a1d00ad3d36f6d446781cbadef424e')
ADAPTER = ('deanonchik/avito-price-qwen35-lora', '034adeda35cb24469568643d4c5a69ec68acbcc4')
MODEL = 'Qwen/Qwen3.5-9B'
MODEL_REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
INSTRUCTION = 'Найди цену, которую сторона ПОКУПАТЕЛЬ предлагает или считает приемлемой. Верни только точный непрерывный фрагмент из одного сообщения ПОКУПАТЕЛЯ, сохранив написание, пробелы и знаки. Если такой цены нет, верни NONE. Не добавляй пояснений.'


def download(repo):
    return snapshot_download(repo_id=repo[0], revision=repo[1])


def run_qa(data, name, repo, cache):
    module = importlib.import_module('qa_' + name)
    module.initialize(download(repo))
    examples, features = module.encode_frame(data.assign(target='NONE'))
    if name == 'ruroberta':
        frame, candidates = module.predict_candidates(examples, features)
    else:
        frame, candidates = module.predict_candidates(examples, features, top_k=20)
    frame['prediction'] = frame.pred.where(frame.score > repo[2], 'NONE')
    frame[['chat_id', 'prediction']].to_csv(cache / f'{name}_pred.csv', index=False)
    candidates.to_csv(cache / f'{name}_scores.csv', index=False)
    del module.model, module.tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def run_classic(data, weights, cache):
    artifact = joblib.load(Path(weights) / 'stack.joblib')
    classic.features = artifact['features']
    candidates = classic.make_candidates(data[data.vertical.eq('Services')].copy())
    if candidates.empty:
        raise ValueError('Нет кандидатов классического стека для Services')
    scores = artifact['stack_model'].predict_proba(classic.logit_matrix(classic.predict_base(candidates, artifact['base'])))[:, 1]
    result = candidates[['chat_id', 'candidate']].copy()
    result['score'] = scores
    result = result.sort_values('score', ascending=False, kind='stable').drop_duplicates(['chat_id', 'candidate'])
    result['rank'] = result.groupby('chat_id').cumcount() + 1
    result[result['rank'] <= 5].to_csv(cache / 'stack_scores.csv', index=False)


def run_qwen(data, cache, batch_size):
    from peft import PeftModel
    processor = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REVISION)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=MODEL_REVISION, dtype=torch.bfloat16).to('cuda')
    model = PeftModel.from_pretrained(model, download(ADAPTER)).eval()
    model.config.use_cache = True
    records, items = [], []
    for row in tqdm(data.itertuples(index=False), total=len(data), desc='Qwen: подготовка'):
        messages = json.loads(row.payload)
        dialog = '\n'.join(('ПРОДАВЕЦ: ' if m.get('side') else 'ПОКУПАТЕЛЬ: ') + str(m.get('text') or '') for m in messages)
        buyers = [str(m.get('text') or '') for m in messages if not m.get('side')]
        text = processor.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': INSTRUCTION + '\n\nДИАЛОГ:\n' + dialog}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        length = len(tokenizer(text, add_special_tokens=False).input_ids)
        if length > 4096:
            records.append({'chat_id': row.chat_id, 'prediction': '', 'status': 'too_long', 'input_tokens': length})
        else:
            items.append((row.chat_id, text, buyers, length))
    items.sort(key=lambda x: x[3])
    for i in tqdm(range(0, len(items), batch_size), desc='Qwen: инференс'):
        batch = items[i:i + batch_size]
        inputs = tokenizer([x[1] for x in batch], padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True)
        answers = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for (chat_id, _, buyers, length), answer in zip(batch, answers):
            answer = answer.strip()
            valid = answer == 'NONE' or any(answer and answer in text for text in buyers)
            records.append({'chat_id': chat_id, 'prediction': answer, 'status': 'ok' if valid else 'invalid', 'input_tokens': length})
    pd.DataFrame(records).to_csv(cache / 'qwen.csv', index=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def read(path):
    return pd.read_csv(path, dtype={'chat_id': str, 'candidate': str, 'span': str, 'prediction': str}, keep_default_na=False)


def compose(data, cache, weights):
    names = ['ruroberta', 'ruroberta_fast', 'xlmr', 'rubert_large']
    short = ['ro', 'fast', 'xlm', 'bert']
    frames = {}
    merged = None
    for name, tag in zip(names, short):
        frames[tag] = read(cache / f'{name}_pred.csv').rename(columns={'prediction': tag})
        x = read(cache / f'{name}_scores.csv')
        x = x[x['rank'] <= 5].sort_values('rank').drop_duplicates(['chat_id', 'span'])
        x = x[['chat_id', 'span', 'score', 'rank']].rename(columns={'score': tag + '_score', 'rank': tag + '_rank'})
        merged = x if merged is None else merged.merge(x, on=['chat_id', 'span'], how='outer', validate='one_to_one')
    services = data[data.vertical.eq('Services')][['chat_id', 'vertical']].copy()
    merged = merged.merge(services[['chat_id']], on='chat_id', validate='many_to_one')
    stack = read(cache / 'stack_scores.csv')
    stack = stack[stack['rank'] <= 3].rename(columns={'candidate': 'span', 'score': 'stack_score', 'rank': 'stack_rank'})
    merged = merged.merge(stack, on=['chat_id', 'span'], how='outer', validate='one_to_one').merge(services[['chat_id']], on='chat_id', validate='many_to_one')
    for name in short:
        merged[name + '_present'] = merged[name + '_rank'].notna().astype(int)
        merged[name + '_score'] = pd.to_numeric(merged[name + '_score']).fillna(-40).clip(-50, 50)
        merged[name + '_rank'] = pd.to_numeric(merged[name + '_rank']).fillna(6)
    merged['stack_present'] = merged.stack_rank.notna().astype(int)
    merged['stack_score'] = pd.to_numeric(merged.stack_score).fillna(0)
    merged['stack_rank'] = pd.to_numeric(merged.stack_rank).fillna(4)
    merged['votes'] = sum(merged[name + '_rank'].eq(1).astype(int) for name in short) + merged.stack_rank.eq(1).astype(int)
    ranker = joblib.load(Path(weights) / 'services_ranker.joblib')
    ranked = merged[['chat_id', 'span']].copy()
    ranked['prob'] = ranker['model'].predict_proba(merged[ranker['features']])[:, 1]
    ranked = ranked.sort_values('prob', ascending=False, kind='stable').drop_duplicates('chat_id')
    services = services.merge(ranked, on='chat_id', how='left', validate='one_to_one').fillna({'span': 'NONE', 'prob': 0})
    services['service_v5'] = np.where(services.prob >= ranker['threshold'], services.span, 'NONE')
    result = data[['chat_id', 'vertical']].copy()
    for tag in ['fast', 'ro', 'xlm']:
        result = result.merge(frames[tag], on='chat_id', validate='one_to_one')
    def vote(row):
        values = [row[x] for x in ['fast', 'ro', 'xlm']]
        counts = Counter(values)
        return max(values, key=lambda x: (counts[x], -values.index(x)))
    result['v5'] = result.apply(vote, axis=1)
    result = result.merge(services[['chat_id', 'service_v5']], on='chat_id', how='left', validate='one_to_one')
    result.loc[result.vertical.eq('Services'), 'v5'] = result.loc[result.vertical.eq('Services'), 'service_v5']
    qwen = read(cache / 'qwen.csv')
    result = result.merge(qwen[['chat_id', 'prediction', 'status']], on='chat_id', validate='one_to_one')
    support = sum(result[tag].eq(result.prediction).astype(int) for tag in ['fast', 'ro', 'xlm'])
    use_qwen = result.status.eq('ok') & (~result.vertical.eq('Services') | support.ge(2))
    result['target_price'] = np.where(use_qwen, result.prediction, result.v5)
    assert result.chat_id.tolist() == data.chat_id.tolist() and result.chat_id.is_unique
    assert result.target_price.notna().all() and result.target_price.str.strip().ne('').all()
    return result[['chat_id', 'target_price']]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--cache', type=Path, default=Path('solution_cache'))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--reuse-predictions', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    data = read(args.test)
    assert {'chat_id', 'vertical', 'payload'}.issubset(data.columns) and data.chat_id.is_unique
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest_path = args.cache / 'manifest.json'
    manifest = {'test_sha256': hashlib.sha256(args.test.read_bytes()).hexdigest(), 'models': REPOS, 'classic': CLASSIC, 'adapter': ADAPTER, 'qwen_revision': MODEL_REVISION}
    manifest = json.loads(json.dumps(manifest))
    if args.resume or args.reuse_predictions:
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Кеш не соответствует входному файлу и версиям моделей')
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    weights = download(CLASSIC)
    if not args.reuse_predictions:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Для инференса требуется CUDA GPU с BF16')
        for name, repo in REPOS.items():
            print('QA:', name, flush=True)
            if not (args.resume and (args.cache / f'{name}_pred.csv').exists() and (args.cache / f'{name}_scores.csv').exists()):
                run_qa(data, name, repo, args.cache)
        run_classic(data, weights, args.cache)
        run_qwen(data, args.cache, args.batch_size)
    answer = compose(data, args.cache, weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answer.to_csv(args.output, index=False, lineterminator='\n')
    print('Сохранено:', args.output, '| строк:', len(answer))


if __name__ == '__main__':
    main()
