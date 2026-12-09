import argparse
import json
from pathlib import Path

from .config import Config


def main():
    parser = argparse.ArgumentParser(description="Local English speech translation")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--asr-model", default="openai/whisper-base.en")
    parser.add_argument("--offline", action="store_true", help="Use cached HF model files only")
    parser.add_argument("--glossary", type=Path, help="JSON mapping ASR aliases to canonical English names")
    sub = parser.add_subparsers(dest="command", required=True)
    ui = sub.add_parser("ui")
    ui.add_argument("--port", type=int, default=7860)
    website = sub.add_parser("web", help="Website + REST API + microphone WebSocket")
    website.add_argument("--port", type=int, default=8000)
    website.add_argument("--host", default="127.0.0.1")
    preload = sub.add_parser("preload")
    preload.add_argument("--languages", nargs="+", choices=["es", "fr", "de"], default=["es", "fr", "de"])
    transcribe = sub.add_parser("transcribe")
    transcribe.add_argument("audio", type=Path)
    transcribe.add_argument("--language", choices=["es", "fr", "de"], default="es")
    transcribe.add_argument("--strategy", choices=["pause", "fixed", "punct"], default="pause")
    transcribe.add_argument("--raw", action="store_true")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("manifest", type=Path)
    evaluation.add_argument("--languages", nargs="+", choices=["es", "fr", "de"], default=["es", "fr", "de"])
    evaluation.add_argument("--strategy", choices=["pause", "fixed", "punct"], default="pause")
    evaluation.add_argument("--output", type=Path, default=Path("outputs/evaluation.json"))
    evaluation.add_argument("--comet", action="store_true")
    report = sub.add_parser("report", help="Markdown tables and error analysis from evaluation JSON files")
    report.add_argument("reports", nargs="+", type=Path, help="evaluation JSON files; the file stem labels each run")
    report.add_argument("--output", type=Path)
    rating = sub.add_parser("rating-sheet", help="CSV of sampled sentences for the human fluency/adequacy check")
    rating.add_argument("report", type=Path)
    rating.add_argument("--output", type=Path, default=Path("outputs/human-rating.csv"))
    rating.add_argument("--per-language", type=int, default=20)
    summary = sub.add_parser("rating-summary", help="Average the filled-in human rating CSV")
    summary.add_argument("csv", type=Path)
    google = sub.add_parser("compare-google", help="Score our translations against Google Cloud Translation")
    google.add_argument("report", type=Path, help="evaluation JSON from `live-translate evaluate`")
    google.add_argument("--languages", nargs="+", choices=["es", "fr", "de"], default=["es", "fr", "de"])
    google.add_argument("--output", type=Path, default=Path("outputs/google-comparison.json"))
    google.add_argument("--cache", type=Path, default=Path("outputs/google-cache.json"),
                        help="stores Google's answers so a rerun makes no new API calls")
    google.add_argument("--comet", action="store_true")
    args = parser.parse_args()
    if args.command == "compare-google":
        from . import comparison
        result = comparison.compare(json.loads(args.report.read_text()),
                                    comparison.GoogleTranslator(cache_path=args.cache), args.languages,
                                    comparison.load_comet() if args.comet else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(comparison.markdown_table(result))
        print("Saved:", args.output)
        return
    if args.command in {"report", "rating-sheet", "rating-summary"}:
        from . import reporting
        if args.command == "report":
            text = reporting.markdown_report({p.stem: json.loads(p.read_text()) for p in args.reports})
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text)
            print(text)
        elif args.command == "rating-sheet":
            rows = reporting.rating_sheet(json.loads(args.report.read_text()), args.output, args.per_language)
            print(f"Wrote {len(rows)} sentences to {args.output}. Fill in fluency_1_5 and adequacy_1_5.")
        else:
            print(json.dumps(reporting.summarize_ratings(args.csv), indent=2))
        return
    from .models import ModelStore
    from .pipeline import TranslationPipeline
    from .text import TextProcessor
    config = Config(asr_model=args.asr_model, device=args.device, local_files_only=args.offline)
    glossary = json.loads(args.glossary.read_text()) if args.glossary else {}
    models = ModelStore(config)
    pipeline = TranslationPipeline(models, config, TextProcessor(glossary))
    if args.command == "web":
        import uvicorn

        from .server import create_app
        uvicorn.run(create_app(pipeline), host=args.host, port=args.port)
    elif args.command == "ui":
        from .app import build_app
        build_app(pipeline).launch(server_name="127.0.0.1", server_port=args.port, share=False)
    elif args.command == "preload":
        models.warmup(args.languages)
        print("Models loaded successfully:", ", ".join(args.languages), "on", models.device)
    elif args.command == "transcribe":
        import soundfile as sf
        audio, rate = sf.read(args.audio)
        results = pipeline.audio(audio, rate, args.language, not args.raw, args.strategy)
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        from .evaluation import evaluate, read_manifest
        records = read_manifest(args.manifest)
        report = evaluate(pipeline, records, args.languages, args.strategy, args.comet)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report["languages"], ensure_ascii=False, indent=2))
        print("Saved:", args.output)


if __name__ == "__main__":
    main()
