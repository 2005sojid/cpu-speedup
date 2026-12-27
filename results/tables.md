# All results

Before is the original model in PyTorch. Median and 95th percentile: time of one request.
For document search the request is one query, and documents/s is the indexing speed.

## Object detection: YOLOX-s

| Version | images/s | Median, ms | 95th percentile, ms | mAP | Size, MB |
|---|---:|---:|---:|---:|---:|
| PyTorch (before) | 13.8 | 72 | 90 | 42.20 | 72 |
| ONNX Runtime | 19.8 | 51 | 57 | 42.20 | 36 |
| OpenVINO | 18.7 | 53 | 59 | 42.20 | 36 |
| OpenVINO INT8 | 50 | 20.0 | 22 | 41.99 | 9 |

## Document search: bge-small-en-v1.5

| Version | documents/s | Median, ms | 95th percentile, ms | nDCG@10 | Size, MB |
|---|---:|---:|---:|---:|---:|
| PyTorch (before) | 32 | 6.7 | 10.6 | 71.27 | 134 |
| OpenVINO | 26 | 6.3 | 8.9 | 71.27 | 133 |
| OpenVINO INT8 | 51 | 3.5 | 4.9 | 70.29 | 34 |

## Re-ranking: ms-marco-MiniLM-L6-v2

| Version | queries/s | Median, ms | 95th percentile, ms | nDCG@10 | Size, MB |
|---|---:|---:|---:|---:|---:|
| PyTorch (before) | 1.0 | 953 | 1,139 | 69.59 | 91 |
| OpenVINO | 0.8 | 1,181 | 1,452 | 69.59 | 91 |
| OpenVINO INT8 | 1.6 | 637 | 812 | 69.60 | 23 |

## Speech to text: Whisper small

| Version | x real time | Median, ms | 95th percentile, ms | WER | Size, MB |
|---|---:|---:|---:|---:|---:|
| PyTorch (before) | 6.3 | 1,211 | 1,796 | 3.19 | 967 |
| CTranslate2 | 4.7 | 1,609 | 2,506 | 3.24 | 967 |
| CTranslate2 INT8 | 7.7 | 971 | 1,481 | 3.24 | 248 |
| OpenVINO + CTranslate2, INT8 | 11.3 | 665 | 1,120 | 3.31 | 341 |
