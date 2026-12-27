# Targets and results

Written before the measurements of each task, so the result cannot move the goal.

| Task | Model | Test data | Speed target | Accuracy target |
|---|---|---|---|---|
| Object detection | YOLOX-s, 640x640 | COCO val2017, 1,000 random images | at least 2x | lose at most 1.0 mAP point |
| Document search | bge-small-en-v1.5 | SciFact, 5,183 documents, 300 queries | at least 2x | lose at most 1.0 nDCG@10 point |
| Re-ranking | ms-marco-MiniLM-L6-v2 | SciFact, top 50 documents for each of 300 queries | at least 2x | lose at most 1.0 nDCG@10 point |
| Speech to text | Whisper small | LibriSpeech test-clean, 200 random clips up to 30 s | at least 2x | add at most 0.5 WER point |

Rules
- "Before" is the original model in PyTorch, FP32, with the same number of threads and the same input.
- Time covers the whole path from raw input in memory to the final answer.
- Speed is measured twice, with every version alone in its own process.
- A task that misses its target is published as it is.

## Results

| Task | Speed | Speed target met | Accuracy change | Accuracy target met |
|---|---:|---|---:|---|
| Object detection | 3.6x | yes | -0.21 mAP | yes |
| Document search | 1.6x | no | -0.98 nDCG@10 | yes, barely |
| Re-ranking | 1.5x | no | +0.01 nDCG@10 | yes |
| Speech to text | 1.8x | no | +0.12 WER | yes |

What changed after the first measurement
- The first run gave 1.4x for search, 1.4x for re-ranking and 1.2x for speech.
- Search and re-ranking then moved from batches to one text per thread, for the original model as well. Batch sizes 1 to 16, two kinds of padding and ONNX Runtime INT8 were tried on 160 to 240 documents.
- Speech got a new version with the encoder in OpenVINO INT8. It was chosen by speed on 15 of the test clips, before its accuracy was measured.
- The targets and the test data stayed the same.
