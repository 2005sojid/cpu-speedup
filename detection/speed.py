"""Time per image, end to end. Usage: python -m detection.speed VARIANT RUN [THREADS]"""
import sys

from common import save, summary, timed
from detection.model import image_ids, load, postprocess, preprocess, read_image

variant, run_number = sys.argv[1], sys.argv[2]
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
model = load(variant, threads)


def detect(image):
    x, scale = preprocess(image)
    return postprocess(model(x), scale, confidence=0.25)


images = [read_image(i) for i in image_ids("test")[:200]]
save("detection", variant, f"speed-{run_number}", summary(timed(detect, images, warmup=15)))
