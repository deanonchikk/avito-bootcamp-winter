import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '6'

import joblib
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
os.chdir(root)
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=root / 'models/v6_classic/stack_retrained.joblib')
parser.add_argument('--reference', type=Path)
args = parser.parse_args()

if not (root / 'data/train_clean.csv').exists():
    subprocess.run([sys.executable, str(root / 'scripts/clean_data.py')], check=True)

notebook = json.loads((root / 'notebooks/stacking.ipynb').read_text())
env = {}
exec(''.join(notebook['cells'][1]['source']), env)
env['train'].loc[env['train'].chat_id.eq('40596743330'), 'target'] = '400'
for i in [3, 4, 6, 8]:
    print('Подготовка, ячейка', i, flush=True)
    exec(''.join(notebook['cells'][i]['source']), env)
print('Обучение базовых моделей', flush=True)
base = env['train_base'](env['trc'])
artifact = {'base': base, 'stack_model': env['stack_model'], 'features': env['features'], 'cat': env['cat']}

if args.reference is not None:
    test = pd.read_csv(root / 'data/test.csv', dtype=str, keep_default_na=False)
    candidates = env['make_candidates'](test[test.vertical.eq('Services')].copy())
    values = env['stack_model'].predict_proba(env['logit_matrix'](env['predict_base'](candidates, base)))[:, 1]
    result = candidates[['chat_id', 'candidate']].copy()
    result['score'] = values
    result = result.sort_values('score', ascending=False, kind='stable').drop_duplicates(['chat_id', 'candidate'])
    result['rank'] = result.groupby('chat_id').cumcount() + 1
    result = result[result['rank'] <= 5].reset_index(drop=True)
    expected = pd.read_csv(args.reference, dtype={'chat_id': str, 'candidate': str}, keep_default_na=False)
    if not result[['chat_id', 'candidate', 'rank']].equals(expected[['chat_id', 'candidate', 'rank']]):
        raise ValueError('Кандидаты или их порядок отличаются от сохранённого результата')
    delta = float(np.max(np.abs(result.score.to_numpy() - expected.score.to_numpy())))
    print('Максимальная разница скоров:', delta, flush=True)
    if delta >= 1e-8:
        raise ValueError('Скоры отличаются от сохранённого результата')

args.output.parent.mkdir(parents=True, exist_ok=True)
if args.output.exists():
    raise FileExistsError(f'Файл уже существует: {args.output}. Укажите новый путь через --output')
joblib.dump(artifact, args.output, compress=3)
print('Сохранён классический стек:', args.output, flush=True)
