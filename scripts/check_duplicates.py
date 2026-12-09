import json
import sys
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "duplicates_check.txt"
SPLITS = ("train", "val", "test")


class OutputTee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def load_split(name):
    df = pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
    df["dialog"] = df["payload"].map(
        lambda payload: json.dumps(
            json.loads(payload), ensure_ascii=False, sort_keys=True
        )
    )
    return df


def print_dialog(payload):
    for message in json.loads(payload):
        role = "Продавец" if message["side"] else "Покупатель"
        print(f"  {role}: {message.get('text') or ''}")


def print_rows(df):
    columns = [column for column in ("chat_id", "vertical", "target") if column in df]
    print(df[columns].to_string(index=False))


def inspect_duplicates(name, df):
    print(f"\n=== Дубликаты внутри {name} ===")
    print(f"Повторных chat_id: {df.duplicated('chat_id').sum()}")
    print(f"Полностью одинаковых строк: {df.duplicated().sum()}")
    print(f"Повторных диалогов: {df.duplicated('dialog').sum()}")

    repeated = df[df.duplicated("dialog", keep=False)]
    for number, (_, group) in enumerate(repeated.groupby("dialog", sort=False), 1):
        print(f"\nДиалог {number}:")
        print_rows(group)
        if "target" in group and group["target"].nunique() > 1:
            print("Разные ответы для одинакового диалога")
        print_dialog(group.iloc[0]["payload"])

    repeated_ids = df[df.duplicated("chat_id", keep=False)]
    different_dialogs = repeated_ids.groupby("chat_id")["dialog"].nunique()
    different_dialogs = different_dialogs[different_dialogs > 1]
    if not different_dialogs.empty:
        print("\nОдинаковые chat_id с разными диалогами:")
        print(different_dialogs.to_string())


def inspect_overlap(left_name, left, right_name, right):
    print(f"\n=== Пересечения {left_name} / {right_name} ===")
    shared_ids = set(left["chat_id"]) & set(right["chat_id"])
    shared_dialogs = set(left["dialog"]) & set(right["dialog"])
    print(f"Общих chat_id: {len(shared_ids)}")
    if shared_ids:
        print(", ".join(sorted(shared_ids)))
    print(f"Общих диалогов: {len(shared_dialogs)}")

    for number, dialog in enumerate(sorted(shared_dialogs), 1):
        print(f"\nДиалог {number}:")
        print(f"{left_name}:")
        print_rows(left[left["dialog"].eq(dialog)])
        print(f"{right_name}:")
        print_rows(right[right["dialog"].eq(dialog)])
        print_dialog(dialog)


def main():
    splits = {name: load_split(name) for name in SPLITS}
    for name, df in splits.items():
        inspect_duplicates(name, df)
    for left_name, right_name in combinations(SPLITS, 2):
        inspect_overlap(left_name, splits[left_name], right_name, splits[right_name])


if __name__ == "__main__":
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log:
        with redirect_stdout(OutputTee(sys.stdout, log)):
            main()
    print(f"\nРезультат сохранён: {LOG_PATH}")
