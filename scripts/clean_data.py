import csv
import json
from collections import Counter
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SOURCE_PATH = DATA_DIR / "train.csv"
OUTPUT_PATH = DATA_DIR / "train_clean.csv"
RESOLVED_TARGETS = {
    "28268150693": "200",
    "14217036246": "NONE",
    "37997838323": "NONE",
}
MASKED_TARGETS = {
    "12612309271": "35",
    "31960616873": "47",
    "39187758789": "2 700",
}
TARGET_CORRECTIONS = {
    "79881867374": ("3000", "3к"),
    "25926628922": ("2500\x1d", "2500"),
    "40596743330": ("400\n", "400 тыс"),
    "40556834923": ("2", "два"),
    "83742770308": ("220", "NONE"),
    "92871505685": ("2000 р", "NONE"),
    "34484696836": ("1 000 000", "миллиона"),
    "27945951589": ("160", "NONE"),
    "32145525866": ("7000", "NONE"),
    "50823096846": ("200к", "200 т"),
    "87398056810": ("7", "семь"),
    "35213569553": ("2", "две"),
    "70458825807": ("6000", "6"),
    "96390553057": ("3000", "NONE"),
    "56673328742": ("250 тыс", "250"),
    "19229867313": ("1000", "тысячу"),
    "43950901596": ("50", "пятьдесят"),
    "58079440989": ("3 рубля", "3р"),
    "40794596554": ("400 т", "NONE"),
}


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader), reader.fieldnames


def resolve_conflicts(rows):
    for chat_id, chosen_target in RESOLVED_TARGETS.items():
        matches = [row for row in rows if row["chat_id"] == chat_id]
        if len(matches) != 2 or len({row["target"] for row in matches}) != 2:
            raise ValueError(f"Неожиданные строки для chat_id={chat_id}")
        dialogs = {
            json.dumps(json.loads(row["payload"]), ensure_ascii=False, sort_keys=True)
            for row in matches
        }
        if len(dialogs) != 1 or len({row["vertical"] for row in matches}) != 1:
            raise ValueError(f"Разные диалоги или вертикали для chat_id={chat_id}")
        if sum(row["target"] == chosen_target for row in matches) != 1:
            raise ValueError(f"Не найден выбранный target для chat_id={chat_id}")

    return [
        row
        for row in rows
        if row["chat_id"] not in RESOLVED_TARGETS
        or row["target"] == RESOLVED_TARGETS[row["chat_id"]]
    ]


def remove_exact_duplicates(rows, fieldnames):
    seen = set()
    unique = []
    for row in rows:
        key = tuple(row[field] for field in fieldnames)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def correct_targets(rows):
    for chat_id, (old_target, new_target) in TARGET_CORRECTIONS.items():
        matches = [row for row in rows if row["chat_id"] == chat_id]
        if len(matches) != 1 or matches[0]["target"] != old_target:
            raise ValueError(f"Неожиданный target или число строк для chat_id={chat_id}")
        messages = json.loads(matches[0]["payload"])
        if new_target != "NONE" and not any(
            new_target in (message.get("text") or "")
            for message in messages
            if not message["side"]
        ):
            raise ValueError(f"Новый target отсутствует у покупателя: chat_id={chat_id}")
        matches[0]["target"] = new_target


def remove_masked_targets(rows):
    for chat_id, expected_target in MASKED_TARGETS.items():
        matches = [row for row in rows if row["chat_id"] == chat_id]
        if len(matches) != 1 or matches[0]["target"] != expected_target:
            raise ValueError(f"Неожиданный target или число строк для chat_id={chat_id}")
    return [row for row in rows if row["chat_id"] not in MASKED_TARGETS]


def main():
    rows, fieldnames = load_rows(SOURCE_PATH)
    resolved = resolve_conflicts(rows)
    cleaned = remove_exact_duplicates(resolved, fieldnames)

    repeated_ids = [
        chat_id for chat_id, count in Counter(row["chat_id"] for row in cleaned).items()
        if count > 1
    ]
    if repeated_ids:
        raise ValueError(f"Остались повторные chat_id: {repeated_ids}")

    unmasked = remove_masked_targets(cleaned)
    correct_targets(unmasked)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unmasked)

    print(f"Исходных строк: {len(rows)}")
    print(f"Исключено строк с конфликтующими ответами: {len(rows) - len(resolved)}")
    print(f"Исключено полных дубликатов: {len(resolved) - len(cleaned)}")
    print(f"Исключено диалогов с замаскированным таргетом: {len(cleaned) - len(unmasked)}")
    print(f"Исправлено таргетов: {len(TARGET_CORRECTIONS)}")
    print(f"Осталось строк: {len(unmasked)}")
    print(f"Сохранено: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
