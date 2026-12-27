#!/usr/bin/env bash
# Packages, models and test data. Everything goes to ~/cpu-speedup (about 5 GB).
set -euo pipefail
UV="${UV:-uv}"
REPO="$(cd "$(dirname "$0")" && pwd)"
export CPU_SPEEDUP_DATA="${CPU_SPEEDUP_DATA:-$HOME/cpu-speedup}"
mkdir -p "$CPU_SPEEDUP_DATA"/{coco,scifact,librispeech}
cd "$CPU_SPEEDUP_DATA"

[ -d .venv ] || "$UV" venv -q --python 3.12 .venv
"$UV" pip install -q --python .venv/bin/python torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
"$UV" pip install -q --python .venv/bin/python -r "$REPO/requirements.txt"

# Object detection: YOLOX-s and COCO val2017
[ -d YOLOX ] || git clone -q --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git
[ -s yolox_s.pth ] || curl -sfL -o yolox_s.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
if [ ! -s coco/instances_val2017.json ]; then
  curl -sfL -o coco/a.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  .venv/bin/python -m zipfile -e coco/a.zip coco/unpacked
  mv coco/unpacked/annotations/instances_val2017.json coco/
  rm -r coco/a.zip coco/unpacked
fi

# Search and re-ranking: SciFact
if [ ! -s scifact/corpus.jsonl ]; then
  curl -sfL -o scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
  .venv/bin/python -m zipfile -e scifact.zip .
  rm scifact.zip
fi

# Speech: LibriSpeech test-clean
if [ ! -d librispeech/LibriSpeech/test-clean ]; then
  curl -sfL -o librispeech.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
  tar xzf librispeech.tar.gz -C librispeech
  rm librispeech.tar.gz
fi

cd "$REPO"
PY="$CPU_SPEEDUP_DATA/.venv/bin/python"
"$PY" -m detection.download_images
"$PY" download_models.py
echo "setup finished"
