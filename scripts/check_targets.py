import csv
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
LOG_PATH = PROJECT_DIR / "logs" / "targets_check.txt"
FILES = ("train_clean.csv", "val.csv")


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


def find_occurrences(messages, target):
    occurrences = []
    for message_index, message in enumerate(messages):
        text = message.get("text") or ""
        start = 0
        while (position := text.find(target, start)) != -1:
            end = position + len(target)
            attached_left = (
                target[0].isdigit()
                and position > 0
                and text[position - 1].isdigit()
            )
            attached_right = (
                target[-1].isdigit()
                and end < len(text)
                and text[end].isdigit()
            )
            occurrences.append({
                "message_index": message_index,
                "side": message["side"],
                "start": position,
                "end": end,
                "inside_digits": attached_left or attached_right,
            })
            start = position + 1
    return occurrences


def describe_dialog(row):
    messages = json.loads(row["payload"])
    occurrences = find_occurrences(messages, row["target"])
    buyer = [item for item in occurrences if not item["side"]]
    seller = [item for item in occurrences if item["side"]]
    if len(buyer) == 1:
        category = "Одно вхождение у покупателя"
    elif len(buyer) > 1:
        category = "Несколько вхождений у покупателя"
    elif seller:
        category = "Не найден у покупателя, найден у продавца"
    else:
        category = "Не найден ни у одного участника"
    return {
        "row": row,
        "messages": messages,
        "occurrences": occurrences,
        "buyer": buyer,
        "seller": seller,
        "category": category,
    }


def print_dialog(dialog):
    row = dialog["row"]
    print(f"\nchat_id: {row['chat_id']} | vertical: {row['vertical']}")
    print(f"target: {row['target']!r}")
    for index, message in enumerate(dialog["messages"]):
        role = "Продавец" if message["side"] else "Покупатель"
        print(f"  {index + 1}. {role}: {message.get('text') or ''}")
    for item in dialog["occurrences"]:
        role = "продавец" if item["side"] else "покупатель"
        warning = ", рядом другая цифра" if item["inside_digits"] else ""
        print(
            f"  Совпадение: сообщение {item['message_index'] + 1}, {role}, "
            f"позиции [{item['start']}:{item['end']}]{warning}"
        )


def check_file(filename):
    with (DATA_DIR / filename).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    dialogs = []
    none_count = 0
    for row in rows:
        if row["target"] == "NONE":
            none_count += 1
            continue
        if not row["target"]:
            raise ValueError(f"Пустой target: {filename}, chat_id={row['chat_id']}")
        dialogs.append(describe_dialog(row))

    categories = Counter(dialog["category"] for dialog in dialogs)
    labels = (
        "Одно вхождение у покупателя",
        "Несколько вхождений у покупателя",
        "Не найден у покупателя, найден у продавца",
        "Не найден ни у одного участника",
    )
    suspicious = [
        dialog for dialog in dialogs
        if dialog["buyer"] and all(item["inside_digits"] for item in dialog["buyer"])
    ]
    print(f"\n=== {filename} ===")
    print(f"Всего диалогов: {len(rows)}")
    print(f"Диалогов с NONE: {none_count}")
    print(f"Диалогов с ценой: {len(dialogs)}")
    print("\nТочное совпадение подстроки, количество диалогов:")
    for label in labels:
        count = categories[label]
        percent = count / len(dialogs) * 100 if dialogs else 0
        print(f"  {label}: {count} ({percent:.2f}%)")
    print(
        "\nИз диалогов с найденным у покупателя таргетом все совпадения "
        f"примыкают к другим цифрам: {len(suspicious)}"
    )
    print("Это диагностика, а не утверждение, что совпадение неверное.")

    for label in labels[2:]:
        examples = [dialog for dialog in dialogs if dialog["category"] == label]
        print(f"\n--- {label}: {len(examples)} диалогов ---")
        for dialog in examples:
            print_dialog(dialog)

    print(f"\n--- Все совпадения у покупателя примыкают к цифрам: {len(suspicious)} ---")
    for dialog in suspicious:
        print_dialog(dialog)

    multiple = [dialog for dialog in dialogs if len(dialog["buyer"]) > 1]
    print(f"\n--- Несколько вхождений у покупателя: первые 10 из {len(multiple)} ---")
    for dialog in multiple[:10]:
        print_dialog(dialog)


def main():
    for filename in FILES:
        check_file(filename)


if __name__ == "__main__":
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log:
        with redirect_stdout(OutputTee(sys.stdout, log)):
            main()
    print(f"\nРезультат сохранён: {LOG_PATH}")
