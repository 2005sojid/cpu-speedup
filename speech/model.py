"""Whisper small with the same settings everywhere: English, greedy decoding, no timestamps."""
import numpy as np

from common import WORK, openvino_model

VARIANTS = ["pytorch", "ctranslate2", "ctranslate2_int8", "combined_int8"]
SOURCE = WORK / "models/whisper-small"


def _load_combined(threads):
    """OpenVINO INT8 listens to the audio (encoder), CTranslate2 INT8 writes the text (decoder)."""
    import ctranslate2
    from transformers import WhisperProcessor

    processor = WhisperProcessor.from_pretrained(SOURCE)
    encoder = openvino_model(SOURCE / "encoder_int8.xml", threads)
    folder = str(WORK / "models/whisper-small-ctranslate2_int8")
    decoder = ctranslate2.models.Whisper(folder, device="cpu", compute_type="int8", intra_threads=threads)
    prompt = processor.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])

    def run(audio):
        features = processor(audio, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)
        hidden = ctranslate2.StorageView.from_array(np.ascontiguousarray(encoder(features)[0]))
        result = decoder.generate(hidden, [prompt], beam_size=1)[0]
        return processor.decode(result.sequences_ids[0], skip_special_tokens=True)

    return run


def load(variant, threads):
    """Return a function: audio at 16 kHz -> text."""
    if variant == "pytorch":
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(threads)
        processor = WhisperProcessor.from_pretrained(SOURCE)
        model = WhisperForConditionalGeneration.from_pretrained(SOURCE, dtype=torch.float32).eval()

        def run(audio):
            features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                tokens = model.generate(features, language="en", task="transcribe", num_beams=1, do_sample=False)
            return processor.batch_decode(tokens, skip_special_tokens=True)[0]

        return run

    if variant == "combined_int8":
        return _load_combined(threads)

    from faster_whisper import WhisperModel

    kind = "int8" if variant.endswith("int8") else "float32"
    model = WhisperModel(str(WORK / "models" / f"whisper-small-{variant}"), device="cpu", compute_type=kind, cpu_threads=threads)

    def run(audio):
        segments, _ = model.transcribe(
            audio, language="en", beam_size=1, temperature=0, without_timestamps=True, condition_on_previous_text=False,
        )
        return "".join(segment.text for segment in segments)

    return run
