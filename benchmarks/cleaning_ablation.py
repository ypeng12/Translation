"""Controlled check of the text-cleanup step on SYNTHETIC disfluencies.

FLEURS is read speech with almost no fillers, so cleanup cannot help there. This script takes the
recognized English from an evaluation JSON, inserts deterministic fillers and stutters, and compares
translating the disfluent text as-is (raw) against translating it after TextProcessor (cleaned).
It measures only what cleanup recovers from injected noise, not real spontaneous speech.
"""
import argparse
import json
import random
from pathlib import Path

from sacrebleu.metrics import CHRF

from speech_translate.config import Config
from speech_translate.models import ModelStore
from speech_translate.text import TextProcessor

FILLERS = ["um", "uh", "erm"]


def disfluent(text, rng):
    words = text.split()
    out = []
    for index, word in enumerate(words):
        if rng.random() < .10:
            out.append(rng.choice(FILLERS) + ",")
        if word.lower() in {"the", "a", "and", "to", "i"} and rng.random() < .35:
            out.append(word)  # stutter on a function word
        out.append(word)
    if rng.random() < .5:
        out.insert(0, "you know,")
    return " ".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--languages", nargs="+", default=["es", "fr", "de"])
    parser.add_argument("--seed", type=int, default=641)
    args = parser.parse_args()
    report = json.loads(args.evaluation.read_text())
    models, processor = ModelStore(Config()), TextProcessor()
    result = {"note": "Synthetic disfluencies injected into recognized English; not real spontaneous speech.",
              "seed": args.seed, "languages": {}}
    for language in args.languages:
        samples = [s for s in report["samples"] if s["language"] == language]
        rng = random.Random(args.seed)
        noisy = [disfluent(s["raw_english"], rng) for s in samples]
        references = [s["reference"] for s in samples]
        models.load_translation(language)
        variants = {"clean_input": [s["english"] for s in samples], "disfluent_raw": noisy,
                    "disfluent_cleaned": [processor.process(t) for t in noisy]}
        scores = {name: CHRF(word_order=2).corpus_score(
            [models.translate(t, language) for t in texts], [references]).score
            for name, texts in variants.items()}
        scores["cleaning_gain_chrf_pp"] = scores["disfluent_cleaned"] - scores["disfluent_raw"]
        result["languages"][language] = {"count": len(samples), "chrf_pp": scores}
        print(language, {k: round(v, 2) for k, v in scores.items()})
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
