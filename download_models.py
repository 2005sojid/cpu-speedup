"""Download the three Hugging Face models (about 1.2 GB)."""
from huggingface_hub import snapshot_download

from common import WORK

MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "whisper-small": "openai/whisper-small",
}

for folder, name in MODELS.items():
    snapshot_download(name, local_dir=WORK / "models" / folder, allow_patterns=["*.json", "*.txt", "model.safetensors", "README.md"])
    print(name, "ready", flush=True)
