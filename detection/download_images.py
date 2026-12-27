"""Download 1,300 random COCO val2017 images: 1,000 for the test, 300 others for calibration."""
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import WORK

FOLDER = WORK / "coco"
URL = "http://images.cocodataset.org/val2017/"


def download(image):
    path = FOLDER / "val" / image["file_name"]
    for attempt in range(4):
        if path.exists():
            return
        try:
            path.write_bytes(urllib.request.urlopen(URL + image["file_name"], timeout=30).read())
        except OSError:
            time.sleep(2 * (attempt + 1))
    if not path.exists():
        raise RuntimeError(f"could not download {image['file_name']}")


if __name__ == "__main__":
    (FOLDER / "val").mkdir(parents=True, exist_ok=True)
    images = json.loads((FOLDER / "instances_val2017.json").read_text())["images"]
    images.sort(key=lambda image: image["id"])
    random.Random(0).shuffle(images)
    split = {"test": [i["id"] for i in images[:1000]], "calib": [i["id"] for i in images[1000:1300]]}
    (FOLDER / "split.json").write_text(json.dumps(split))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, images[:1300]))
    print("images ready")
