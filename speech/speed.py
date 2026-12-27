"""Seconds of audio processed per second. Usage: python -m speech.speed VARIANT RUN [THREADS]"""
import sys

from common import save, summary, timed
from speech.data import clips
from speech.model import load

variant, run_number = sys.argv[1], sys.argv[2]
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
transcribe = load(variant, threads)
audio = [clip for clip, _ in clips(40)]
times = timed(transcribe, audio, warmup=3)
result = summary(times)
result["audio_seconds"] = round(sum(len(a) for a in audio) / 16000, 1)
result["times_faster_than_real_time"] = round(result["audio_seconds"] / (sum(times) / 1000), 2)
save("speech", variant, f"speed-{run_number}", result)
