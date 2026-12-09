"""Compare our OPUS-MT translations with an external translator (Google Cloud Translation).

Four systems are scored against the same human references:

- ours_asr:     OPUS-MT on our cleaned recognized English (already in the evaluation report)
- google_asr:   Google on that same recognized English. The fair head-to-head: only the translator differs.
- ours_gold:    OPUS-MT on the human English transcript (our ceiling)
- google_gold:  Google on the human English transcript (Google's ceiling)

Only public test text is sent to the API. The API key is read from the environment and sent in a
request header, never in a URL, a file or an error message.
"""
import json
import os
from pathlib import Path

import httpx

ENDPOINT = "https://translation.googleapis.com/language/translate/v2"
BATCH = 50
SYSTEMS = ("ours_asr", "google_asr", "ours_gold", "google_gold")


class GoogleTranslator:
    """Cloud Translation v2 with a persistent cache so reruns never pay twice for the same text."""

    def __init__(self, api_key=None, cache_path=None, client=None):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        self.client = client or httpx.Client(timeout=60)
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path and self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.calls = 0

    @staticmethod
    def _key(language, text):
        return f"{language}\t{text}"

    def __call__(self, texts, language):
        missing = list(dict.fromkeys(t for t in texts if self._key(language, t) not in self.cache))
        if missing and not self.api_key:
            raise ValueError("Set GOOGLE_API_KEY (Cloud Translation API key) or reuse a complete --cache file")
        for start in range(0, len(missing), BATCH):
            batch = missing[start:start + BATCH]
            for text, translation in zip(batch, self._request(batch, language)):
                self.cache[self._key(language, text)] = translation
            self._save()
        return [self.cache[self._key(language, t)] for t in texts]

    def _request(self, batch, language):
        self.calls += 1
        response = self.client.post(
            ENDPOINT, headers={"X-goog-api-key": self.api_key},
            json={"q": batch, "source": "en", "target": language, "format": "text"})
        if response.status_code != 200:
            # Report the API's own message only; never echo request headers.
            try:
                message = response.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = "no error message"
            raise ValueError(f"Google Translate request failed ({response.status_code}): {message}")
        translations = response.json()["data"]["translations"]
        if len(translations) != len(batch):
            raise ValueError("Google Translate returned a different number of translations than requested")
        return [item["translatedText"] for item in translations]

    def _save(self):
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8")


def load_comet():
    from comet import download_model, load_from_checkpoint
    return load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))


def comet_score(model, sources, hypotheses, references):
    examples = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(sources, hypotheses, references)]
    return float(model.predict(examples, batch_size=8, gpus=0, num_workers=2).system_score)


def compare(report, translator, languages=("es", "fr", "de"), comet_model=None):
    """Score the four systems per language. `translator(texts, language)` returns translations."""
    from sacrebleu.metrics import BLEU, CHRF

    result = {"source_report": report.get("config", {}), "languages": {}}
    for language in languages:
        rows = [s for s in report["samples"] if s["language"] == language]
        if not rows:
            raise ValueError(f"The evaluation report has no samples for {language}")
        references = [s["reference"] for s in rows]
        sources = [s["reference_english"] for s in rows]
        hypotheses = {
            "ours_asr": [s["translation"] for s in rows],
            "google_asr": translator([s["english"] for s in rows], language),
            "ours_gold": [s["gold_text_translation"] for s in rows],
            "google_gold": translator(sources, language),
        }
        scores = {}
        for name in SYSTEMS:
            scores[name] = {"chrf_pp": CHRF(word_order=2).corpus_score(hypotheses[name], [references]).score,
                            "bleu": BLEU().corpus_score(hypotheses[name], [references]).score}
            if comet_model is not None:
                scores[name]["comet"] = comet_score(comet_model, sources, hypotheses[name], references)
        result["languages"][language] = {
            "count": len(rows), "scores": scores,
            # Positive means Google is ahead on the identical recognized English.
            "google_minus_ours_chrf_pp": scores["google_asr"]["chrf_pp"] - scores["ours_asr"]["chrf_pp"],
            "hypotheses": {name: hypotheses[name] for name in SYSTEMS},
            "ids": [s["id"] for s in rows],
        }
    return result


def markdown_table(result):
    has_comet = all("comet" in lang["scores"]["ours_asr"] for lang in result["languages"].values())
    header = ["Lang", "System", "chrF++", "BLEU"] + (["COMET"] if has_comet else [])
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---", "---"] + ["---:"] * (len(header) - 2)) + " |"]
    labels = {"ours_asr": "Ours (OPUS-MT), recognized English", "google_asr": "Google, recognized English",
              "ours_gold": "Ours (OPUS-MT), human English", "google_gold": "Google, human English"}
    for language, item in result["languages"].items():
        for name in SYSTEMS:
            s = item["scores"][name]
            cells = [language, labels[name], f"{s['chrf_pp']:.2f}", f"{s['bleu']:.2f}"]
            if has_comet:
                cells.append(f"{s['comet']:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Google minus ours on the same recognized English (chrF++): " + ", ".join(
        f"{lang} {item['google_minus_ours_chrf_pp']:+.2f}" for lang, item in result["languages"].items())]
    return "\n".join(lines) + "\n"
