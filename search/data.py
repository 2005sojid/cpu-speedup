"""SciFact: documents, test queries, relevance labels and the nDCG@10 metric."""
import json

import numpy as np

from common import WORK

FOLDER = WORK / "scifact"


def _lines(name):
    return [json.loads(line) for line in (FOLDER / name).read_text(encoding="utf-8").splitlines()]


def _labels(part):
    labels = {}
    for line in (FOLDER / f"qrels/{part}.tsv").read_text().splitlines()[1:]:
        query, document, score = line.split("\t")
        if int(score) > 0:
            labels.setdefault(query, {})[document] = int(score)
    return labels


def documents():
    return {d["_id"]: (d["title"] + " " + d["text"]).strip() for d in _lines("corpus.jsonl")}


def queries(part="test"):
    """Returns {query id: text} and {query id: {document id: relevance}}."""
    labels = _labels(part)
    return {q["_id"]: q["text"] for q in _lines("queries.jsonl") if q["_id"] in labels}, labels


def calibration_texts(count=300):
    """Train queries and documents that are not an answer to any test query."""
    answers = {d for found in queries("test")[1].values() for d in found}
    texts = [text for key, text in documents().items() if key not in answers]
    picked = np.random.default_rng(0).choice(len(texts), count, replace=False)
    train = list(queries("train")[0].values())[:count]
    return train, [texts[i] for i in picked]


def ndcg10(ranking, labels):
    """Mean nDCG@10 in percent. ranking is {query id: [document ids, best first]}."""
    values = []
    for query, relevant in labels.items():
        gain = sum(relevant.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranking[query][:10]))
        ideal = sum(s / np.log2(i + 2) for i, s in enumerate(sorted(relevant.values(), reverse=True)[:10]))
        values.append(gain / ideal)
    return 100 * float(np.mean(values))
