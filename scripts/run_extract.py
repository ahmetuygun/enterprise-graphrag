"""100 belgeyi extractor'dan gecirir, tahminleri diske yazar.

  .venv/bin/python scripts/run_extract.py
  .venv/bin/python scripts/run_extract.py --extractor openai --limit 3

Gold (vertexSet/labels) extractor'a verilmez.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from extractors.base import Extractor
from extractors.spacy_extractor import SpaCyExtractor
from models.document import Document

SAMPLE_PATH = ROOT / "data" / "docred" / "sample_100.json"
SPACY_OUTPUT = ROOT / "data" / "docred" / "predictions_100.json"
OPENAI_OUTPUT = ROOT / "data" / "docred" / "predictions_openai.json"


def load_documents(path: Path) -> list[Document]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [Document(title=row["title"], sents=row["sents"]) for row in rows]


def build_extractor(name: str) -> Extractor:
    """Java factory: switch (name) { case "spacy" -> new SpaCyExtractor(); ... }"""
    if name == "spacy":
        return SpaCyExtractor()
    if name == "openai":
        from extractors.openai_extractor import OpenAIExtractor

        return OpenAIExtractor()
    raise SystemExit(f"Bilinmeyen extractor: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocRED sample uzerinde extract calistir")
    parser.add_argument(
        "--extractor",
        choices=["spacy", "openai"],
        default="spacy",
        help="spacy = local NER; openai = internet + API key",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ilk N belge (openai icin ucuz deneme: --limit 1)",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    documents = load_documents(SAMPLE_PATH)
    if args.limit is not None:
        documents = documents[: args.limit]

    output_path = args.output or (OPENAI_OUTPUT if args.extractor == "openai" else SPACY_OUTPUT)
    extractor = build_extractor(args.extractor)

    # Onceki yarim kosu varsa devam et (100 OpenAI cagrisini basta kaybetmeyelim)
    predictions = []
    done_titles: set[str] = set()
    if output_path.exists():
        predictions = json.loads(output_path.read_text(encoding="utf-8"))
        done_titles = {row["title"] for row in predictions}
        if done_titles:
            print(f"Mevcut cikti: {len(done_titles)} belge, kalanlar islenecek -> {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for i, document in enumerate(documents, start=1):
        if document.title in done_titles:
            print(f"[{i:3}/{len(documents)}] {document.title!r}: atlandi (zaten var)")
            continue
        result = extractor.extract(document)
        predictions.append(
            {
                "title": document.title,
                "entities": [asdict(entity) for entity in result.entities],
                "relationships": [asdict(rel) for rel in result.relationships],
            }
        )
        done_titles.add(document.title)
        output_path.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{i:3}/{len(documents)}] {document.title!r}: "
            f"{len(result.entities)} entity, {len(result.relationships)} iliski"
        )

    print(f"\nYazildi -> {output_path}")


if __name__ == "__main__":
    main()
