"""Measure Whisper speed/accuracy under speculative decoding, Medusa heads and int8 quantization.

Each run evaluates one configuration on one device and writes a JSON file with
per-utterance transcripts, timings and translations. Run one process per
configuration so that models, caches and thread pools do not interact.

    python benchmarks/asr_speedup.py tmp/fleurs-large/manifest.jsonl out.json --config small+spec
    python benchmarks/asr_speedup.py tmp/fleurs-large/manifest.jsonl out.json --config medusa-linear --device cuda

Techniques
- spec: speculative (assisted) decoding. A small draft model proposes tokens and the main
  model verifies them in one forward pass. With greedy decoding the output should match
  plain greedy decoding of the main model; plot_speedup.py checks this per utterance.
- medusa-*: Whisper-Medusa (Segal-Feldman et al., 2024; arXiv:2409.15869), extra decoding
  heads on whisper-large-v2 that predict several tokens per step (Medusa, arXiv:2401.10774).
  Needs `pip install --no-deps git+https://github.com/aiola-lab/whisper-medusa`.
- int8: PyTorch dynamic int8 quantization of Linear layers (CPU only).
"""
import argparse
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from speech_translate.evaluation import read_manifest  # noqa: E402

MODELS = {"tiny": "openai/whisper-tiny.en", "base": "openai/whisper-base.en",
          "small": "openai/whisper-small.en", "large-v2": "openai/whisper-large-v2"}
# Draft models must share the main model's tokenizer.
DRAFTS = {"base": "openai/whisper-tiny.en", "small": "openai/whisper-tiny.en",
          "large-v2": "distil-whisper/distil-large-v2"}
MEDUSA = {"medusa-linear": "aiola/whisper-medusa-linear-libri",
          "medusa-block": "aiola/whisper-medusa-block-libri"}
# name -> (size, technique)
CONFIGS = {
    "tiny": ("tiny", "fp32"),
    "base": ("base", "fp32"), "base+spec": ("base", "spec"), "base-int8": ("base", "int8"),
    "small": ("small", "fp32"), "small+spec": ("small", "spec"),
    "small-int8": ("small", "int8"), "small-int8+spec": ("small", "int8+spec"),
    "large-v2": ("large-v2", "fp32"), "large-v2+spec": ("large-v2", "spec"),
    "medusa-linear": ("large-v2", "medusa-linear"), "medusa-block": ("large-v2", "medusa-block"),
}
LANGUAGES = ("es", "fr", "de")


def load_audio(path):
    import soundfile as sf
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:
        from scipy.signal import resample_poly
        audio = resample_poly(audio, 16000, rate).astype(np.float32)
    return audio


def load_model(config, device, dtype):
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration
    size, technique = CONFIGS[config]
    if technique.startswith("medusa"):
        from whisper_medusa import WhisperMedusaModel
        name = MEDUSA[config]
        model = WhisperMedusaModel.from_pretrained(name, torch_dtype=dtype)
    else:
        name = MODELS[size]
        model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype)
    processor = AutoProcessor.from_pretrained(name)
    model = model.to(device).eval()
    if "int8" in technique:
        if device != "cpu":
            raise SystemExit("int8 dynamic quantization runs on CPU only")
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    draft = None
    if "spec" in technique:
        draft = WhisperForConditionalGeneration.from_pretrained(
            DRAFTS[size], torch_dtype=dtype).to(device).eval()
    return name, processor, model, draft


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", required=True, choices=CONFIGS)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--fp16", action="store_true", help="Half precision (GPU)")
    parser.add_argument("--threads", type=int, default=6, help="CPU threads")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Use only the first N utterances")
    parser.add_argument("--no-translate", action="store_true")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = args.device
    dtype = torch.float16 if args.fp16 else torch.float32
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    records = read_manifest(args.manifest)[:args.limit]
    size, technique = CONFIGS[args.config]
    name, processor, model, draft = load_model(args.config, device, dtype)
    normalize = processor.tokenizer.normalize  # Whisper's EnglishTextNormalizer
    multilingual = not name.endswith(".en") and "medusa" not in technique

    def transcribe(audio):
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt",
                           return_attention_mask=True)
        features = inputs.input_features.to(device, dtype)
        kwargs = dict(max_new_tokens=200, do_sample=False, num_beams=1)
        if "medusa" in technique:
            kwargs = dict(language="en", max_new_tokens=200)
        else:
            kwargs["attention_mask"] = inputs.attention_mask.to(device)
            if multilingual:
                kwargs.update(language="en", task="transcribe")
        if draft is not None:
            kwargs["assistant_model"] = draft
        with torch.inference_mode():
            sync()
            start = perf_counter()
            ids = model.generate(features, **kwargs)
            sync()
            elapsed = perf_counter() - start
            # Separate pass: encoder cost alone (main model, plus draft encoder if used).
            start = perf_counter()
            model.get_encoder()(features)
            if draft is not None:
                draft.get_encoder()(features)
            sync()
            encoder = perf_counter() - start
        ids = ids[0] if isinstance(ids, (tuple, list)) else ids
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        return (processor.batch_decode(ids, skip_special_tokens=True)[0].strip(), elapsed,
                int(ids.shape[-1]), encoder)

    audios = [load_audio(r["audio"]) for r in records]
    for audio in audios[:2]:  # warm up kernels and allocator
        transcribe(audio)

    samples = []
    for record, audio in zip(records, audios):
        times, encoders, texts = [], [], set()
        for _ in range(args.repeats):
            text, elapsed, tokens, encoder = transcribe(audio)
            times.append(elapsed)
            encoders.append(encoder)
            texts.add(text)
        samples.append({"id": record["id"], "audio_seconds": len(audio) / 16000,
                        "reference_english": record["english"], "hypothesis": text,
                        "deterministic": len(texts) == 1, "tokens": tokens,
                        "asr_seconds": times, "asr_seconds_mean": statistics.mean(times),
                        "asr_seconds_std": statistics.stdev(times) if len(times) > 1 else 0.0,
                        "encoder_seconds_mean": statistics.mean(encoders)})
        print(f"{record['id']}: {statistics.mean(times):.3f}s  {text[:60]}", flush=True)

    from jiwer import wer
    refs = [normalize(s["reference_english"]) for s in samples]
    hyps = [normalize(s["hypothesis"]) for s in samples]
    for sample, ref, hyp in zip(samples, refs, hyps):
        sample["wer"] = wer(ref, hyp) if ref.strip() else None
    audio_total = sum(s["audio_seconds"] for s in samples)
    asr_total = sum(s["asr_seconds_mean"] for s in samples)
    encoder_total = sum(s["encoder_seconds_mean"] for s in samples)
    summary = {"wer": wer(refs, hyps), "audio_seconds": audio_total, "asr_seconds": asr_total,
               "encoder_seconds": encoder_total, "decoder_seconds": asr_total - encoder_total,
               "asr_rtf": asr_total / audio_total}
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    report = {"config": args.config, "size": size, "technique": technique, "main_model": name,
              "draft_model": DRAFTS[size] if draft is not None else None,
              "device": device, "gpu": gpu, "fp16": args.fp16, "threads": args.threads,
              "setting": f"{device}-{'fp16' if args.fp16 else 'fp32'}" if device != "cpu"
              else f"cpu-{args.threads}t",
              "repeats": args.repeats,
              "machine": {"cpu": platform.processor(), "platform": platform.platform(),
                          "torch": torch.__version__},
              "summary": summary, "samples": samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))  # ASR results first

    if not args.no_translate:
        from sacrebleu.metrics import CHRF
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        summary["translation"] = {}
        by_id = {r["id"]: r for r in records}
        for language in LANGUAGES:
            mt_name = f"Helsinki-NLP/opus-mt-en-{language}"
            tokenizer = AutoTokenizer.from_pretrained(mt_name)
            mt = AutoModelForSeq2SeqLM.from_pretrained(mt_name).to(device).eval()
            hypotheses, references, mt_time = [], [], 0.0
            for sample in samples:
                with torch.inference_mode():
                    sync()
                    start = perf_counter()
                    batch = tokenizer(sample["hypothesis"], return_tensors="pt").to(device)
                    ids = mt.generate(**batch, max_new_tokens=512, num_beams=4, do_sample=False)
                    sync()
                    mt_time += perf_counter() - start
                translation = tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
                reference = by_id[sample["id"]]["references"][language]
                sample.setdefault("translations", {})[language] = translation
                sample.setdefault("chrf_pp", {})[language] = CHRF(word_order=2).sentence_score(
                    translation, [reference]).score
                hypotheses.append(translation)
                references.append(reference)
            summary["translation"][language] = {
                "chrf_pp": CHRF(word_order=2).corpus_score(hypotheses, [references]).score,
                "mt_seconds": mt_time,
                "end_to_end_rtf": (asr_total + mt_time) / audio_total}
            print(f"{language}: chrF++ {summary['translation'][language]['chrf_pp']:.2f}", flush=True)

    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"config": args.config, "setting": report["setting"], **{
        k: v for k, v in summary.items() if k != "translation"}}))


if __name__ == "__main__":
    main()
