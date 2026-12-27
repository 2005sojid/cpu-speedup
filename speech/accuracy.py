"""Word error rate on 200 clips. Usage: python -m speech.accuracy VARIANT"""
import sys

import jiwer
from transformers import WhisperTokenizer

from common import WORK, save
from speech.data import clips
from speech.model import SOURCE, load

MODELS = WORK / "models"
FILES = {
    "pytorch": [SOURCE / "model.safetensors"],
    "ctranslate2": [MODELS / "whisper-small-ctranslate2/model.bin"],
    "ctranslate2_int8": [MODELS / "whisper-small-ctranslate2_int8/model.bin"],
    "combined_int8": [MODELS / "whisper-small-ctranslate2_int8/model.bin", SOURCE / "encoder_int8.bin"],
}

variant = sys.argv[1]
transcribe = load(variant, 8)
normalize = WhisperTokenizer.from_pretrained(SOURCE).normalize
pairs = [(normalize(text), normalize(transcribe(audio))) for audio, text in clips()]
error = jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs])
size = sum(file.stat().st_size for file in FILES[variant])
save("speech", variant, "accuracy", {"WER": round(100 * error, 2), "size_mb": round(size / 1e6, 1)})
