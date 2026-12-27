"""Speed with raw text as input. Usage: python -m search.speed search|rerank VARIANT RUN [THREADS]"""
import json
import sys
import time

from common import WORK, save, summary, timed
from search.data import documents, queries
from search.model import Embedder, Reranker

task, variant, run_number = sys.argv[1:4]
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 4
corpus = documents()
questions, _ = queries()

if task == "search":
    result = summary(timed(Embedder(variant, threads).embed_query, list(questions.values()), warmup=20))
    model = Embedder(variant, threads, streams=threads)
    texts = list(corpus.values())[:400]
    model.embed_documents(texts[::4])
    start = time.perf_counter()
    model.embed_documents(texts)
    result["documents_per_second"] = round(len(texts) / (time.perf_counter() - start), 1)
else:
    model = Reranker(variant, threads, streams=threads)
    candidates = json.loads((WORK / "scifact/candidates.json").read_text())
    items = [(questions[q], [corpus[d] for d in found]) for q, found in list(candidates.items())[:40]]
    result = summary(timed(lambda item: model.score(*item), items, warmup=3))
save(task, variant, f"speed-{run_number}", result)
