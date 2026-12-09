import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPLITS = ("train", "val", "test")
RANDOM_STATE = 42
STRUCTURE_FEATURES = [
    "n_messages",
    "n_buyer",
    "chars",
    "buyer_chars",
    "numbers",
    "buyer_numbers",
    "buyer_has_number",
]


def load_split(name):
    df = pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
    messages = df["payload"].map(json.loads)
    df["canonical"] = messages.map(
        lambda dialog: json.dumps(dialog, ensure_ascii=False, sort_keys=True)
    )
    df["text"] = messages.map(
        lambda dialog: " ".join(
            ("продавец " if message["side"] else "покупатель ")
            + (message.get("text") or "")
            for message in dialog
        )
    )
    df["buyer"] = messages.map(
        lambda dialog: " ".join(
            message.get("text") or ""
            for message in dialog
            if not message["side"]
        )
    )
    df["n_messages"] = messages.map(len)
    df["n_buyer"] = messages.map(
        lambda dialog: sum(not message["side"] for message in dialog)
    )
    df["chars"] = messages.map(
        lambda dialog: sum(len(message.get("text") or "") for message in dialog)
    )
    df["buyer_chars"] = messages.map(
        lambda dialog: sum(
            len(message.get("text") or "")
            for message in dialog
            if not message["side"]
        )
    )
    df["numbers"] = df["text"].str.count(r"\d+")
    df["buyer_numbers"] = df["buyer"].str.count(r"\d+")
    df["buyer_has_number"] = df["buyer_numbers"].gt(0).astype(int)
    df["source"] = name
    return df


def target_in_buyer_message(row):
    messages = json.loads(row.payload)
    return any(
        row.target in (message.get("text") or "")
        for message in messages
        if not message["side"]
    )


def print_split_statistics(name, df):
    print(f"\n=== {name}: статистика ===")
    print(f"Строк: {len(df)}")
    print(f"Уникальных chat_id: {df['chat_id'].nunique()}")
    print(f"Уникальных диалогов: {df['canonical'].nunique()}")
    print("Вертикали, %:")
    print((df["vertical"].value_counts(normalize=True) * 100).round(2))

    mean_features = [
        "n_messages", "n_buyer", "chars", "buyer_chars", "numbers", "buyer_has_number"
    ]
    print("\nСредние значения признаков:")
    print(df[mean_features].mean().round(3))
    print("\nКвантили количества сообщений и длины текста:")
    print(df[["n_messages", "chars", "buyer_chars"]].quantile([0.5, 0.9, 0.99]).round(1))

    if "target" not in df:
        return

    print(f"\nДоля NONE: {df['target'].eq('NONE').mean() * 100:.2f}%")
    target_stats = df.groupby("vertical")["target"].agg(
        n="size", none_percent=lambda targets: targets.eq("NONE").mean() * 100
    )
    print("Таргеты по вертикалям:")
    print(target_stats.round(2))
    positive = df[df["target"].ne("NONE")]
    missing = sum(not target_in_buyer_message(row) for row in positive.itertuples())
    print(f"Ответов, отсутствующих в сообщениях покупателя: {missing}")


def print_overlap(left_name, left, right_name, right):
    print(f"\n=== Пересечения {left_name} / {right_name} ===")
    for column, label in [
        ("chat_id", "chat_id"),
        ("canonical", "Полные диалоги"),
        ("buyer", "Тексты покупателя"),
    ]:
        overlap = set(left[column]) & set(right[column])
        print(f"{label}: {len(overlap)}")

    if "target" in left and "target" in right:
        shared = left[["canonical", "target"]].merge(
            right[["canonical", "target"]], on="canonical"
        )
        conflicts = shared["target_x"].ne(shared["target_y"]).sum()
        print(f"Совпадений диалогов: {len(shared)}, разных ответов: {conflicts}")


def make_classifier():
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)


def make_text_vectorizer(max_features):
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=max_features,
        sublinear_tf=True,
    )


def split_for_validation(data, right_name):
    labels = data["source"].eq(right_name).astype(int)
    train, holdout = train_test_split(
        np.arange(len(data)), test_size=0.3, stratify=labels, random_state=RANDOM_STATE
    )
    return labels, train, holdout


def print_adversarial_validation(left_name, left, right_name, right):
    data = pd.concat([left, right], ignore_index=True)
    labels, train, holdout = split_for_validation(data, right_name)
    transformers = {
        "структура": ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(), StandardScaler()), STRUCTURE_FEATURES),
            ("vertical", OneHotEncoder(handle_unknown="ignore"), ["vertical"]),
        ]),
        "текст": ColumnTransformer([
            ("text", make_text_vectorizer(100_000), "text"),
            ("vertical", OneHotEncoder(handle_unknown="ignore"), ["vertical"]),
        ]),
    }

    print(f"\n=== Adversarial validation: {left_name} / {right_name} ===")
    for name, transformer in transformers.items():
        model = make_pipeline(transformer, make_classifier())
        model.fit(data.iloc[train], labels.iloc[train])
        scores = model.predict_proba(data.iloc[holdout])[:, 1]
        auc = roc_auc_score(labels.iloc[holdout], scores)
        print(f"{name}: ROC-AUC = {auc:.4f}, holdout = {len(holdout)}")

        if name == "текст":
            features = model[0].get_feature_names_out()
            coefficients = model[1].coef_[0]
            for split_name, indices in [
                (left_name, np.argsort(coefficients)[:12]),
                (right_name, np.argsort(coefficients)[-12:][::-1]),
            ]:
                top = [(features[i], round(coefficients[i], 3)) for i in indices]
                print(f"Признаки {split_name}: {top}")


def print_adversarial_by_vertical(left_name, left, right_name, right):
    print(f"\n=== Adversarial validation по вертикалям: {left_name} / {right_name} ===")
    for vertical in sorted(left["vertical"].unique()):
        data = pd.concat([
            left[left["vertical"].eq(vertical)],
            right[right["vertical"].eq(vertical)],
        ], ignore_index=True)
        labels, train, holdout = split_for_validation(data, right_name)
        model = make_pipeline(make_text_vectorizer(50_000), make_classifier())
        model.fit(data["text"].iloc[train], labels.iloc[train])
        scores = model.predict_proba(data["text"].iloc[holdout])[:, 1]
        auc = roc_auc_score(labels.iloc[holdout], scores)
        print(f"{vertical}: ROC-AUC = {auc:.4f}, holdout = {len(holdout)}")


def main():
    splits = {name: load_split(name) for name in SPLITS}
    for name, df in splits.items():
        print_split_statistics(name, df)

    for left_name, right_name in combinations(SPLITS, 2):
        left, right = splits[left_name], splits[right_name]
        print_overlap(left_name, left, right_name, right)
        print_adversarial_validation(left_name, left, right_name, right)
        print_adversarial_by_vertical(left_name, left, right_name, right)


if __name__ == "__main__":
    main()
