"""Turn evaluation JSON into the tables, error analysis and human-rating files the proposal asks for."""
import csv
import difflib
import random
import re
from pathlib import Path

NEGATIONS = {"not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "cannot"}
TOKEN = re.compile(r"[\w%]+(?:'[\w]+)?")


def _words(text):
    return TOKEN.findall(text.lower())


def analyze_errors(reference, hypothesis):
    """Compare reference English with recognized English, flagging the risky error classes."""
    ref, hyp = _words(reference), _words(hypothesis)
    ref_cap = {w.lower() for w in re.findall(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z]+\b", reference)}
    hyp_words = set(hyp)
    changes = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op != "equal":
            changes.append({"reference": " ".join(ref[a0:a1]), "recognized": " ".join(hyp[b0:b1])})
    digits = lambda ws: [w for w in ws if any(c.isdigit() for c in w)]
    return {
        "word_errors": sum(max(len(c["reference"].split()), len(c["recognized"].split())) for c in changes),
        "changes": changes,
        "name_errors": sorted(ref_cap - hyp_words),
        "number_mismatch": digits(ref) != digits(hyp),
        "negation_mismatch": [w for w in ref if w in NEGATIONS] != [w for w in hyp if w in NEGATIONS],
    }


def error_analysis(report):
    """Per-sample ASR error classes, using the human English transcript stored in the report."""
    rows, seen = [], set()
    for sample in report["samples"]:
        if sample["id"] in seen or "reference_english" not in sample:
            continue
        seen.add(sample["id"])
        rows.append({"id": sample["id"], **analyze_errors(sample["reference_english"], sample["raw_english"])})
    return rows


def _row(cells):
    return "| " + " | ".join(cells) + " |"


def markdown_report(reports):
    """reports: {label: evaluation report}. Returns Markdown for the README/benchmarks."""
    lines = ["## Accuracy: gold-text vs raw ASR vs cleaned ASR (chrF++)", "",
             _row(["Run", "Lang", "Gold text", "Raw ASR", "Cleaned ASR", "Cleaning delta",
                   "Accuracy ratio", "Target ≥ 80%", "COMET (cleaned)"]),
             _row(["---"] * 2 + ["---:"] * 6 + ["---:"])]
    for label, report in reports.items():
        for language, item in report["languages"].items():
            s = item["scores"]
            comet = s["processed"].get("comet")
            lines.append(_row([
                label, language, f"{s['gold_text']['chrf_pp']:.2f}", f"{s['raw_asr']['chrf_pp']:.2f}",
                f"{s['processed']['chrf_pp']:.2f}", f"{item['cleaning_delta_chrf_pp']:+.2f}",
                f"{item['accuracy_ratio_chrf_pp'] * 100:.1f}%" if item["accuracy_ratio_chrf_pp"] else "n/a",
                "yes" if item["ratio_target_met"] else "no", f"{comet:.3f}" if comet is not None else "not run"]))
    lines += ["", "## Speed: real-time factor and time per step", "",
              _row(["Run", "Lang", "Audio s", "RTF", "ASR s", "Cleanup s", "Translation s", "Bottleneck"]),
              _row(["---"] * 2 + ["---:"] * 5 + ["---"])]
    for label, report in reports.items():
        for language, item in report["languages"].items():
            steps = {"ASR": item["asr_seconds"], "Cleanup": item["processing_seconds"],
                     "Translation": item["translation_seconds"]}
            total = sum(steps.values()) or 1
            name, value = max(steps.items(), key=lambda p: p[1])
            lines.append(_row([label, language, f"{item['audio_seconds']:.1f}",
                               f"{item['rtf']:.3f}" if item["rtf"] is not None else "n/a",
                               f"{item['asr_seconds']:.2f}", f"{item['processing_seconds']:.3f}",
                               f"{item['translation_seconds']:.2f}", f"{name} ({value / total:.0%})"]))
    lines += ["", "## ASR error analysis (names, numbers, negations)", ""]
    for label, report in reports.items():
        analysis = error_analysis(report)
        if not analysis:
            lines.append(f"- {label}: no `reference_english` stored; re-run the evaluation.")
            continue
        lines.append(f"**{label}**: {sum(r['word_errors'] > 0 for r in analysis)} of {len(analysis)} "
                     f"recordings have word errors; names: {sum(bool(r['name_errors']) for r in analysis)}, "
                     f"numbers: {sum(r['number_mismatch'] for r in analysis)}, "
                     f"negations: {sum(r['negation_mismatch'] for r in analysis)}.")
        for r in analysis:
            for change in r["changes"]:
                lines.append(f"- `{r['id']}`: said “{change['reference'] or '∅'}” → heard “{change['recognized'] or '∅'}”")
    return "\n".join(lines) + "\n"


RATING_FIELDS = ["id", "language", "english_reference", "english_recognized", "translation",
                 "fluency_1_5", "adequacy_1_5", "notes"]


def rating_sheet(report, path, per_language=20, seed=641):
    """Write a CSV for the human check: fluency and adequacy, 1 to 5."""
    rng = random.Random(seed)
    by_language = {}
    for sample in report["samples"]:
        by_language.setdefault(sample["language"], []).append(sample)
    rows = []
    for language, samples in sorted(by_language.items()):
        pool = [s for s in samples if s["translation"].strip()]
        for sample in rng.sample(pool, min(per_language, len(pool))):
            rows.append({"id": sample["id"], "language": language,
                         "english_reference": sample.get("reference_english", ""),
                         "english_recognized": sample["english"], "translation": sample["translation"]})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, RATING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize_ratings(path, target=4.0):
    """Average filled-in ratings per language; unrated rows are counted but ignored."""
    sums = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            entry = sums.setdefault(row["language"], {"n": 0, "unrated": 0, "fluency": 0., "adequacy": 0.})
            try:
                fluency, adequacy = float(row["fluency_1_5"]), float(row["adequacy_1_5"])
            except (TypeError, ValueError):
                entry["unrated"] += 1
                continue
            if not (1 <= fluency <= 5 and 1 <= adequacy <= 5):
                raise ValueError(f"Ratings must be between 1 and 5 (sentence {row['id']})")
            entry["n"] += 1
            entry["fluency"] += fluency
            entry["adequacy"] += adequacy
    summary = {}
    for language, e in sums.items():
        n = e["n"]
        fluency, adequacy = (e["fluency"] / n, e["adequacy"] / n) if n else (None, None)
        summary[language] = {"rated": n, "unrated": e["unrated"], "fluency": fluency, "adequacy": adequacy,
                             "mean": (fluency + adequacy) / 2 if n else None,
                             "target_met": bool(n) and (fluency + adequacy) / 2 >= target}
    return summary
