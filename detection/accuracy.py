"""COCO mAP on the 1,000 test images. Usage: python -m detection.accuracy VARIANT"""
import contextlib
import io
import sys

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import WORK, save
from detection.model import image_ids, load, postprocess, preprocess, read_image

FILES = {"pytorch": "yolox_s.pth", "onnxruntime": "yolox_s.onnx", "openvino": "yolox_s.bin", "openvino_int8": "yolox_s_int8.bin"}

variant = sys.argv[1]
run = load(variant, 6)
ids = image_ids("test")
with contextlib.redirect_stdout(io.StringIO()):
    truth = COCO(str(WORK / "coco/instances_val2017.json"))
categories = sorted(truth.getCatIds())

detections = []
for image_id in ids:
    x, scale = preprocess(read_image(image_id))
    for box, score, label in zip(*postprocess(run(x), scale)):
        detections.append({
            "image_id": image_id, "category_id": categories[int(label)],
            "bbox": [float(v) for v in box], "score": float(score),
        })

with contextlib.redirect_stdout(io.StringIO()):
    evaluation = COCOeval(truth, truth.loadRes(detections), "bbox")
    evaluation.params.imgIds = ids
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()

save("detection", variant, "accuracy", {
    "mAP": round(100 * evaluation.stats[0], 2),
    "mAP50": round(100 * evaluation.stats[1], 2),
    "size_mb": round((WORK / FILES[variant]).stat().st_size / 1e6, 1),
})
