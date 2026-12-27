#!/usr/bin/env bash
# Speed of every version, one at a time, pinned to 4 cores. Usage: bash speed.sh [RUN...], default "1 2"
cd "$(dirname "$0")"
one() { taskset -c 0,2,4,6 bash run.sh "$@" 4 2>&1 | grep " speed-"; }
for run in ${@:-1 2}; do
  for v in pytorch openvino_int8 onnxruntime openvino; do one detection.speed $v $run; done
  for v in pytorch openvino_int8 openvino; do one search.speed search $v $run; one search.speed rerank $v $run; done
  for v in pytorch combined_int8 ctranslate2_int8 ctranslate2; do one speech.speed $v $run; done
done
