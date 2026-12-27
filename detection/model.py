"""YOLOX-s: preprocessing, postprocessing and one loader per runtime."""
import json
import sys

import cv2
import numpy as np

from common import WORK, openvino_model

SIZE = 640
VARIANTS = ["pytorch", "onnxruntime", "openvino", "openvino_int8"]
cv2.setNumThreads(1)


def preprocess(image):
    """Resize with padding. Returns a 1x3x640x640 tensor and the scale."""
    height, width = image.shape[:2]
    scale = min(SIZE / height, SIZE / width)
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), scale


def _anchors():
    grids, strides = [], []
    for stride in (8, 16, 32):
        cells = SIZE // stride
        grids.append(np.stack(np.meshgrid(np.arange(cells), np.arange(cells)), -1).reshape(-1, 2))
        strides.append(np.full((cells * cells, 1), stride))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


GRID, STRIDE = _anchors()


def postprocess(output, scale, confidence=0.001, iou=0.65, limit=5000):
    """Raw head output (1x8400x85) to boxes [x, y, w, h] in the original image, scores and classes."""
    output = output[0]
    all_scores = output[:, 4:5] * output[:, 5:]
    rows, classes = np.nonzero(all_scores > confidence)
    scores = all_scores[rows, classes]
    if not len(scores):
        return np.zeros((0, 4)), scores, classes
    if len(scores) > limit:
        top = np.argpartition(-scores, limit)[:limit]
        rows, classes, scores = rows[top], classes[top], scores[top]
    centre = (output[rows, :2] + GRID[rows]) * STRIDE[rows]
    size = np.exp(output[rows, 2:4]) * STRIDE[rows]
    boxes = np.concatenate([centre - size / 2, size], 1) / scale
    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(), confidence, iou)
    keep = np.asarray(keep).reshape(-1).astype(int)
    keep = keep[np.argsort(-scores[keep])][:100]
    return boxes[keep], scores[keep], classes[keep]


def torch_model():
    import torch

    sys.path.insert(0, str(WORK / "YOLOX"))
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    channels = [256, 512, 1024]
    model = YOLOX(YOLOPAFPN(0.33, 0.5, in_channels=channels), YOLOXHead(80, 0.5, in_channels=channels))
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps, module.momentum = 1e-3, 0.03
    weights = torch.load(WORK / "yolox_s.pth", map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(weights)
    model.eval()
    model.head.decode_in_inference = False
    return model


def load(variant, threads):
    """Return a function: input tensor -> raw head output."""
    if variant == "pytorch":
        import torch

        torch.set_num_threads(threads)
        model = torch_model()

        def run(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x)).numpy()

        return run
    if variant == "onnxruntime":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(str(WORK / "yolox_s.onnx"), options, providers=["CPUExecutionProvider"])
        return lambda x: session.run(None, {"images": x})[0]
    model = openvino_model(WORK / {"openvino": "yolox_s.xml", "openvino_int8": "yolox_s_int8.xml"}[variant], threads)
    return lambda x: model(x)[0].copy()


def image_ids(part):
    """part is 'test' (1,000 images) or 'calib' (300 other images)."""
    return json.loads((WORK / "coco/split.json").read_text())[part]


def read_image(image_id):
    return cv2.imread(str(WORK / f"coco/val/{image_id:012d}.jpg"))
