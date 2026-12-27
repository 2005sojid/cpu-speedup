#!/usr/bin/env bash
# Accuracy of every version. The original search model runs first: it picks the documents that are re-ranked.
set -e
cd "$(dirname "$0")"
for v in pytorch onnxruntime openvino openvino_int8; do bash run.sh detection.accuracy $v; done
for v in pytorch openvino openvino_int8; do bash run.sh search.accuracy search $v; bash run.sh search.accuracy rerank $v; done
for v in pytorch ctranslate2 ctranslate2_int8 combined_int8; do bash run.sh speech.accuracy $v; done
