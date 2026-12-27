"""bge-small (search) and MiniLM (re-ranking): one loader per runtime.

Texts are not grouped into batches. On a CPU it is faster to run one text per thread:
no time is lost on padding, and the threads do not wait for each other.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from transformers import AutoTokenizer

from common import WORK, openvino_model

VARIANTS = ["pytorch", "openvino", "openvino_int8"]
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def folder(name):
    return WORK / "models" / name


def torch_model(name):
    from transformers import AutoModel, AutoModelForSequenceClassification

    loader = AutoModel if name == "bge-small" else AutoModelForSequenceClassification
    return loader.from_pretrained(folder(name), dtype="float32").eval()


def _load_torch(name, threads, streams):
    import torch

    each = max(1, threads // streams)
    torch.set_num_threads(each)
    model = torch_model(name)

    def one(inputs):
        with torch.inference_mode():
            return model(**{k: torch.from_numpy(v) for k, v in inputs.items()})[0].numpy()

    if streams == 1:
        return lambda items: [one(inputs) for inputs in items]
    pool = ThreadPoolExecutor(streams, initializer=torch.set_num_threads, initargs=(each,))
    return lambda items: list(pool.map(one, items))


def _load_openvino(path, threads, streams):
    import openvino as ov

    model = openvino_model(path, threads, streams)
    if streams == 1:
        return lambda items: [model(inputs)[0].copy() for inputs in items]

    def run(items):
        outputs = {}
        queue = ov.AsyncInferQueue(model, streams)
        queue.set_callback(lambda request, index: outputs.update({index: request.get_output_tensor(0).data.copy()}))
        for index, inputs in enumerate(items):
            queue.start_async(inputs, index)
        queue.wait_all()
        return [outputs[i] for i in range(len(outputs))]

    return run


def load(name, variant, threads, streams=1):
    """Return a function: list of tokenized texts -> list of model outputs."""
    if variant == "pytorch":
        return _load_torch(name, threads, streams)
    file = {"openvino": "model.xml", "openvino_int8": "model_int8.xml"}[variant]
    return _load_openvino(folder(name) / file, threads, streams)


class TextModel:
    def __init__(self, name, variant, threads, streams=1):
        self.tokenizer = AutoTokenizer.from_pretrained(folder(name))
        self.run = load(name, variant, threads, streams)
        # OpenVINO prepares its code again for every new length, so lengths are rounded up to 16 tokens.
        self.multiple = 1 if variant == "pytorch" else 16

    def tokenize(self, text, second=None):
        encoded = self.tokenizer(
            [text], None if second is None else [second], padding=True, pad_to_multiple_of=self.multiple,
            truncation=True if second is None else "only_second", max_length=512, return_tensors="np",
        )
        return {k: encoded[k].astype(np.int64) for k in INPUTS}

    def _run_sorted(self, inputs):
        """Longest texts first, so that all threads finish at about the same time."""
        order = sorted(range(len(inputs)), key=lambda i: -inputs[i]["input_ids"].shape[1])
        outputs = [None] * len(inputs)
        for index, output in zip(order, self.run([inputs[i] for i in order])):
            outputs[index] = output
        return outputs


class Embedder(TextModel):
    def __init__(self, variant, threads, streams=1):
        super().__init__("bge-small", variant, threads, streams)

    def embed_documents(self, texts):
        vectors = np.stack([output[0, 0] for output in self._run_sorted([self.tokenize(t) for t in texts])])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_query(self, text):
        return self.embed_documents([QUERY_PREFIX + text])[0]


class Reranker(TextModel):
    def __init__(self, variant, threads, streams=1):
        super().__init__("reranker", variant, threads, streams)

    def score(self, query, texts):
        return np.array([output[0, 0] for output in self._run_sorted([self.tokenize(query, t) for t in texts])])
