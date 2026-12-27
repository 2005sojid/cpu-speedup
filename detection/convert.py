"""PyTorch -> ONNX -> OpenVINO -> OpenVINO INT8, then compare the raw outputs."""
import nncf
import numpy as np
import openvino as ov
import torch

from common import WORK
from detection.model import SIZE, VARIANTS, image_ids, load, preprocess, read_image, torch_model

calibration = image_ids("calib")
example = preprocess(read_image(calibration[0]))[0]

torch.onnx.export(
    torch_model(), (torch.from_numpy(example),), str(WORK / "yolox_s.onnx"),
    opset_version=17, input_names=["images"], output_names=["output"], dynamo=False,
)

model = ov.convert_model(str(WORK / "yolox_s.onnx"))
model.reshape([1, 3, SIZE, SIZE])
ov.save_model(model, str(WORK / "yolox_s.xml"), compress_to_fp16=False)

dataset = nncf.Dataset(calibration, lambda image_id: preprocess(read_image(image_id))[0])
quantized = nncf.quantize(model, dataset, subset_size=300, preset=nncf.QuantizationPreset.MIXED)
ov.save_model(quantized, str(WORK / "yolox_s_int8.xml"))

reference = load("pytorch", 8)(example)
for variant in VARIANTS[1:]:
    difference = np.abs(load(variant, 8)(example) - reference).max()
    print(f"{variant}: largest difference from PyTorch {difference:.6f}")
