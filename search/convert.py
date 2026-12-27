"""PyTorch -> ONNX -> OpenVINO -> OpenVINO INT8 for both models."""
import nncf
import openvino as ov
import torch

from search.data import calibration_texts
from search.model import INPUTS, QUERY_PREFIX, VARIANTS, TextModel, folder, load, torch_model

queries, texts = calibration_texts()

for name in ("bge-small", "reranker"):
    tokenize = TextModel(name, "pytorch", 8).tokenize
    if name == "bge-small":
        batches = [tokenize(t) for t in texts[:200] + [QUERY_PREFIX + q for q in queries[:100]]]
    else:
        batches = [tokenize(q, t) for q, t in zip(queries, texts)]

    # Two texts of any length: batch and token dimensions stay dynamic.
    example = {k: torch.zeros(2, 16, dtype=torch.int64) + (k == "attention_mask") for k in INPUTS}
    axes = {0: torch.export.Dim("batch"), 1: torch.export.Dim("tokens", max=512)}
    onnx_file = folder(name) / "model.onnx"
    torch.onnx.export(
        torch_model(name), kwargs=example, f=str(onnx_file), input_names=list(INPUTS), output_names=["output"],
        dynamic_shapes={k: axes for k in INPUTS}, dynamo=True, external_data=False,
    )
    model = ov.convert_model(onnx_file)
    ov.save_model(model, folder(name) / "model.xml", compress_to_fp16=False)

    quantized = nncf.quantize(model, nncf.Dataset(batches), subset_size=300, model_type=nncf.ModelType.TRANSFORMER)
    ov.save_model(quantized, folder(name) / "model_int8.xml")

    original, converted, small = (load(name, v, 8)(batches[:1])[0] for v in VARIANTS)
    print(name, "largest difference from PyTorch:", abs(converted - original).max(), "INT8:", abs(small - original).max(), flush=True)
