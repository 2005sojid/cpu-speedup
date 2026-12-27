"""Whisper small to CTranslate2 (FP32 and INT8), and its encoder to OpenVINO INT8."""
import nncf
import numpy as np
import openvino as ov
import torch
from ctranslate2.converters import TransformersConverter
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

from common import WORK
from speech.data import clips
from speech.model import SOURCE

for variant, kind in (("ctranslate2", "float32"), ("ctranslate2_int8", "int8")):
    converter = TransformersConverter(str(SOURCE), copy_files=["tokenizer.json", "preprocessor_config.json"])
    converter.convert(str(WORK / "models" / f"whisper-small-{variant}"), quantization=kind, force=True)
    print(variant, "ready", flush=True)


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = WhisperForConditionalGeneration.from_pretrained(SOURCE, dtype=torch.float32).eval().model.encoder

    def forward(self, features):
        return self.encoder(features).last_hidden_state


extract = WhisperFeatureExtractor.from_pretrained(SOURCE)
calibration = [
    extract(audio, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)
    for audio, _ in clips(40, skip=200)
]
torch.onnx.export(
    Encoder(), (torch.from_numpy(calibration[0]),), str(SOURCE / "encoder.onnx"),
    input_names=["features"], output_names=["hidden"], dynamo=True, external_data=False,
)
model = ov.convert_model(SOURCE / "encoder.onnx")
model.reshape([1, 80, 3000])
quantized = nncf.quantize(model, nncf.Dataset(calibration), subset_size=40, model_type=nncf.ModelType.TRANSFORMER)
ov.save_model(quantized, SOURCE / "encoder_int8.xml")
print("encoder ready")
