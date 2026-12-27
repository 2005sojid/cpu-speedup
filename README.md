# CPU speed-up: faster models without a GPU

Four models that businesses run every day, made faster and smaller on an ordinary processor.
Same model, same job, no retraining. Quality is measured before and after.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Speed before and after for four models" width="100%">
</picture>

<!-- summary -->
| Task | Model | Speed before | Speed after | Gain | Quality before | Quality after | Size |
|---|---|---:|---:|---:|---:|---:|---:|
| Object detection | YOLOX-s | 13.8 images/s | 50 images/s | **3.6x** | mAP 42.2 | 42.0 | 72 → 9 MB |
| Document search | bge-small-en-v1.5 | 32 documents/s | 51 documents/s | **1.6x** | nDCG@10 71.3 | 70.3 | 134 → 34 MB |
| Re-ranking | ms-marco-MiniLM-L6-v2 | 1.0 queries/s | 1.6 queries/s | **1.5x** | nDCG@10 69.6 | 69.6 | 91 → 23 MB |
| Speech to text | Whisper small | 6.3 x real time | 11.3 x real time | **1.8x** | WER 3.2 | 3.3 | 967 → 341 MB |
<!-- /summary -->

mAP and nDCG@10 are quality scores, higher is better. WER is the share of wrong words, lower is better.
Every version, including the ones that did not help, is in [results/tables.md](results/tables.md).

## What each task is for

| Task | Where it is used |
|---|---|
| Object detection | Cameras, counting people and cars, safety, quality control |
| Document search | Finding the right passage in contracts, manuals, support articles; the search step of a chatbot |
| Re-ranking | Putting the best of the found passages first |
| Speech to text | Calls, meetings, voice notes, subtitles, with the audio staying on your own machine |

## What was done

- **Detection:** converted to OpenVINO and moved from 32-bit to 8-bit numbers (INT8), using 300 sample images to choose the number ranges.
- **Search and re-ranking:** the same INT8 step. Texts also run one per thread instead of in batches. The original model got that change too, so the gain in the table comes from the conversion alone.
- **Speech:** the part that listens runs in OpenVINO INT8, the part that writes runs in CTranslate2 INT8. Together they beat CTranslate2 alone.

## How it was measured

- Intel Core i9-14900K, 4 cores, Linux under WSL 2. No GPU.
- Time covers the whole path, from an image, text or sound in memory to the final answer.
- Every version runs alone in its own process. The numbers are the mean of two runs.
- Images, queries and clips used to tune INT8 are not in the test. The sample documents come from the same collection, but none of them answers a test query.
- Targets were written before the first measurement: [TARGETS.md](TARGETS.md).

## Good to know

- The goal was at least 2x everywhere. Detection reached it. Search, re-ranking and speech did not: they gained 1.5x to 1.8x.
- Search quality dropped by 0.98 points, just inside the 1.0 limit. If that matters to you, the 32-bit version keeps full quality.
- Converting a model is not enough. On text models, plain OpenVINO was slower than PyTorch. INT8 made the difference.
- The re-ranker was trained on web search questions. On these scientific texts it did not improve the search order (69.6 against 71.3), so test one on your own data before adding it.
- Your gain depends on the model and the processor. INT8 helps most on CPUs with VNNI instructions, like this one.
- Quality is measured on part of COCO and LibriSpeech, so do not compare it with published full-set numbers.

## Run it yourself

Needs Linux or WSL, [uv](https://docs.astral.sh/uv/), about 6 GB of disk and 16 GB of memory.

```bash
bash setup.sh                    # packages, models, test data
bash run.sh detection.convert    # make the fast versions
bash run.sh search.convert
bash run.sh speech.convert
bash accuracy.sh                 # quality of every version
bash speed.sh                    # speed of every version, two runs
bash run.sh report               # tables and charts
```

## Your model

I can do the same for your model. You send the model and a few hundred typical inputs. You get back a faster version, a before/after report on your hardware and the code to run it.
Contact: [github.com/2005sojid](https://github.com/2005sojid)

## Models and data

[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0),
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT),
[ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0),
[Whisper small](https://huggingface.co/openai/whisper-small) (Apache-2.0).
Test data: [COCO](https://cocodataset.org), [SciFact](https://github.com/allenai/scifact), [LibriSpeech](https://www.openslr.org/12).
Models and data are downloaded by the scripts and are not stored here. The code in this repository is under the [MIT license](LICENSE).
