"""Random LibriSpeech test-clean clips of up to 30 seconds: the first 200 are the test, the next 40 are for calibration."""
import random

import soundfile

from common import WORK

FOLDER = WORK / "librispeech/LibriSpeech/test-clean"


def clips(count=200, skip=0):
    """Returns a list of (audio at 16 kHz, reference text)."""
    lines = []
    for file in sorted(FOLDER.glob("*/*/*.trans.txt")):
        for line in file.read_text().splitlines():
            name, text = line.split(" ", 1)
            lines.append((file.parent / f"{name}.flac", text))
    random.Random(0).shuffle(lines)
    selected = []
    for path, text in lines:
        if soundfile.info(path).duration <= 30:
            selected.append((soundfile.read(path, dtype="float32")[0], text))
        if len(selected) == skip + count:
            break
    return selected[skip:]
