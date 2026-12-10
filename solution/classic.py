import json
import re
import numpy as np
import pandas as pd

word_number = r"(?:ноль|один|одна|одно|дв[ае]|двое|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|сотк[ау]|сотн[яу]|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы)"
number = r"(?:\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
word_re = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)

unit = (
    r"(?:тыс(?:яч(?:а|и)?|\.)?|тыщ\.?|"
    r"т[ \u00a0]+р\.?|т\.?р\.?|т\.?|"
    r"кк|к|млн\.?|миллион(?:а|ов)?|мил\.?|мл\.?|лям(?:а|ов)?|"
    r"руб(?:лей|ля|ль|\.)?|р\.?|₽|доллар(?:ов|а)?|\$)"
)

pattern = re.compile(rf"(?<![\w])(?:{number}|{word_number})(?:[ \u00a0]+(?:{word_number}|{unit})|(?:{unit}))*(?![\w])", re.I)

grouped_number = r"(?:\d{1,3}(?:\.\d{3}){2,}|\d{1,3}['’]\d{3}|\d{4}[ \u00a0]\d{3})"
grouped_pattern = re.compile(
    rf"(?<![\w])(?P<amount>{grouped_number})(?:[ \u00a0]*{unit})?(?![\w])", re.I
)

def candidate_spans(text):
    spans = set()
    for match in pattern.finditer(text):
        start, end = match.span()
        tokens = list(re.finditer(r"[^\s]+", text[start:end]))
        ends = {end}
        ends.update(start + token.end() for token in tokens)
        ends.update(start + dot.end() - 1 for dot in re.finditer(r"[а-яёa-z]\.", text[start:end], re.I))
        starts = {start}
        starts.update(
            start + token.start()
            for token in tokens
            if re.match(rf"(?:{number}|{word_number})", token.group(), re.I)
        )
        for candidate_start in starts:
            for candidate_end in ends:
                if candidate_start < candidate_end:
                    spans.add((candidate_start, candidate_end))

    for match in grouped_pattern.finditer(text):
        start, end = match.span()
        spans.add((start, match.end("amount")))
        spans.add((start, end))
        if re.search(r"[а-яёa-z]\.$", match.group(), re.I):
            spans.add((start, end - 1))
    return sorted(spans)




def words(text):
    return [x.lower() for x in word_re.findall(text)]

def make_candidates(df, span_finder=None):
    if span_finder is None:
        span_finder = candidate_spans
    records = []
    for row in df.itertuples(index=False):
        messages = json.loads(row.payload)
        buyers = [i for i, x in enumerate(messages) if not x.get("side")]
        for mi in buyers:
            text = str(messages[mi].get("text") or "")
            for start, end in span_finder(text):
                value = text[start:end]
                left = words(text[max(0, start-100):start])
                right = words(text[end:end+100])
                prev = str(messages[mi-1].get("text") or "") if mi else ""
                nxt = str(messages[mi+1].get("text") or "") if mi+1 < len(messages) else ""
                prevw, nextw = words(prev), words(nxt)
                nums = re.findall(r"\d+(?:[.,]\d+)?", value)
                rec = {"chat_id": row.chat_id, "vertical": row.vertical, "candidate": value, "target": getattr(row, "target", ""),
                       "message_index": mi, "message_count": len(messages), "buyer_index": buyers.index(mi), "buyer_count": len(buyers),
                       "position": start / max(len(text), 1), "length": len(value), "digits": sum(x.isdigit() for x in value),
                       "number": float(nums[0].replace(",", ".")) if nums else 0, "message_length": len(text),
                       "prev_seller": int(mi > 0 and bool(messages[mi-1].get("side"))), "next_seller": int(mi+1 < len(messages) and bool(messages[mi+1].get("side"))),
                       "candidate_lower": value.lower(), "prefix": value[:3].lower(), "suffix": value[-5:].lower()}
                for j in range(1, 5):
                    rec[f"left{j}"] = left[-j] if len(left) >= j else "_"
                    rec[f"right{j}"] = right[j-1] if len(right) >= j else "_"
                for name, tokens in [("prev", prevw), ("next", nextw)]:
                    for j in range(3):
                        rec[f"{name}{j}"] = tokens[j] if len(tokens) > j else "_"
                for term in ["забер", "куп", "отдад", "торг", "цен", "дорог", "достав", "скид", "максим", "бюджет", "тысяч", "руб", "готов", "устро", "послед", "тыс", "год", "км"]:
                    for name, content in [("msg", text), ("before", text[:start]), ("after", text[end:]), ("prev", prev), ("next", nxt)]:
                        rec[f"{name}_{term}"] = int(term in content.lower())
                rec["context"] = ("вертикаль " + row.vertical + " сумма " + value + " текущая реплика " + text[max(0, start-100):start] + " <PRICE> " + text[end:end+100] + " предыдущая роль " + ("продавец" if mi and messages[mi-1].get("side") else "покупатель" if mi else "нет") + " предыдущая реплика " + prev[-200:])
                records.append(rec)
    return pd.DataFrame(records)



def raw_scores(candidates, models):
    cb, vectorizer, lr = models
    return cb.predict_proba(candidates[features])[:, 1], lr.predict_proba(vectorizer.transform(candidates.context))[:, 1]

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def predict_base(c, m):
    a,b=raw_scores(c,m[0])
    return np.column_stack((a,b,m[2].predict_proba(m[1].transform(c.context))[:,1]))

def logit_matrix(a):
    a=np.clip(a,1e-6,1-1e-6)
    return np.log(a/(1-a))