"""100 belgeyi extractor'dan gecirir, tahminleri diske yazar.

Gold (vertexSet/labels) okunur ama extractor'a verilmez.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from extractors.spacy_extractor import SpaCyExtractor
from models.document import Document

SAMPLE_PATH = ROOT / "data" / "docred" / "sample_100.json"
OUTPUT_PATH = ROOT / "data" / "docred" / "predictions_100.json"


def load_documents(path: Path) -> list[Document]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [Document(title=row["title"], sents=row["sents"]) for row in rows]


def main() -> None:
    documents = load_documents(SAMPLE_PATH)
    extractor = SpaCyExtractor()

    predictions = []
    for i, document in enumerate(documents, start=1):
        result = extractor.extract(document)
        predictions.append(
            {
                "title": document.title,
                "entities": [asdict(entity) for entity in result.entities],
                "relationships": [asdict(rel) for rel in result.relationships],
            }
        )
        print(
            f"[{i:3}/{len(documents)}] {document.title!r}: "
            f"{len(result.entities)} entity, {len(result.relationships)} iliski"
        )

    OUTPUT_PATH.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nYazildi -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
