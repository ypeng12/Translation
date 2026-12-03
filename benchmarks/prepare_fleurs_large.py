"""Build a larger aligned FLEURS test sample (default 40 utterances) from the pinned test archive.

Rule, fixed before scoring: walk the English test TSV in file order, keep the first N distinct
sentence IDs that have a 3-25 s recording and identical es/fr/de reference text for every reading.
"""
import argparse
import csv
import io
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

from prepare_fleurs import LOCALES, ROOT, fetch


def tsv(locale, split):
    with urlopen(f"{ROOT}/{locale}/{split}.tsv", timeout=60) as response:
        return list(csv.reader(io.TextIOWrapper(response, encoding="utf-8"), delimiter="\t",
                               quoting=csv.QUOTE_NONE))


def prepare(folder, count, split="test"):
    folder.mkdir(parents=True, exist_ok=True)
    tables = {code: tsv(locale, split) for code, locale in LOCALES.items()}
    references = {}
    for code in ("es", "fr", "de"):
        seen = {}
        for sid, _, text, *_ in tables[code]:
            seen.setdefault(sid, set()).add(text)
        references[code] = {sid: next(iter(texts)) for sid, texts in seen.items() if len(texts) == 1}
    chosen = {}
    for sid, filename, text, _, _, samples, *_ in tables["en"]:
        if sid in chosen or not all(sid in references[c] for c in ("es", "fr", "de")):
            continue
        if 3 <= int(samples) / 16000 <= 25:
            chosen[sid] = (filename, text)
        if len(chosen) == count:
            break
    archive = folder / f"{split}.tar.gz"
    fetch(f"{ROOT}/en_us/audio/{split}.tar.gz", archive)
    rows = []
    with tarfile.open(archive, "r:gz") as compressed:
        for sid, (filename, text) in chosen.items():
            with compressed.extractfile(f"{split}/{filename}") as source, (folder / filename).open("wb") as target:
                shutil.copyfileobj(source, target)
            rows.append({"id": f"fleurs-{split}-{sid}", "audio": filename, "english": text,
                         "references": {c: references[c][sid] for c in ("es", "fr", "de")}})
    manifest = folder / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return manifest, len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("tmp/fleurs-test"))
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    print(*prepare(args.folder, args.count))
