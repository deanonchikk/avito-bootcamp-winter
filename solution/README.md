# Инференс v6

Нужны `test.csv`, CUDA GPU с BF16 и доступ к интернету. Модели скачиваются с Hugging Face без авторизации.

```bash
python3.12 -m venv .venv-solution
source .venv-solution/bin/activate
pip install -r solution/requirements.txt
python solution/pipeline.py --test data/test.csv --output answer.csv --cache solution_cache
```

Промежуточные файлы в `solution_cache/` содержат фрагменты переписок. Для того же `test.csv` можно продолжить запуск с `--resume` или собрать ответ из кеша с `--reuse-predictions`.

Для повторного обучения классического стека нужны `data/train.csv` и `data/val.csv`:

```bash
python solution/train_classic.py
```

Скрипт подготовит `train_clean.csv`, если его нет, и сохранит стек в `models/v6_classic/stack_retrained.joblib`. Мета-логрег для Services в этой команде не обучается: его готовая версия загружается с Hugging Face при инференсе. История его обучения — в `notebooks/v5_ensemble.ipynb`.
