"""nDCG@10 on SciFact. Usage: python -m search.accuracy search|rerank VARIANT"""
import json
import sys

import numpy as np

from common import WORK, save
from search.data import documents, ndcg10, queries
from search.model import Embedder, Reranker, folder

FILES = {"pytorch": "model.safetensors", "openvino": "model.bin", "openvino_int8": "model_int8.bin"}
CANDIDATES = WORK / "scifact/candidates.json"

task, variant = sys.argv[1:3]
corpus = documents()
keys = list(corpus)
questions, labels = queries()

if task == "search":
    model = Embedder(variant, 8, streams=8)
    vectors = model.embed_documents(list(corpus.values()))
    ranking = {}
    for q, text in questions.items():
        ranking[q] = [keys[i] for i in np.argsort(-(vectors @ model.embed_query(text)))[:50]]
    if variant == "pytorch":
        CANDIDATES.write_text(json.dumps(ranking))
else:
    # Every variant re-ranks the same 50 candidates, found by the original search model.
    model = Reranker(variant, 8, streams=8)
    ranking = {}
    for q, found in json.loads(CANDIDATES.read_text()).items():
        scores = model.score(questions[q], [corpus[d] for d in found])
        ranking[q] = [found[i] for i in np.argsort(-scores)]

size = (folder("bge-small" if task == "search" else "reranker") / FILES[variant]).stat().st_size
save(task, variant, "accuracy", {"nDCG@10": round(ndcg10(ranking, labels), 2), "size_mb": round(size / 1e6, 1)})
