"""DocRED'i Hugging Face'ten indirir, ilk 100 belgeyi diske yazar.

Java karsiligi:
    HTTP GET -> gzip ac -> JSON parse -> List.subList(0, 100) -> dosyaya yaz

Bagimlilik yok: yalnizca Python standart kutuphanesi.
"""

from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path

DOCUMENT_COUNT = 100
HF_BASE = "https://huggingface.co/datasets/thunlp/docred/resolve/main/data"

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "docred" / "raw"
OUTPUT_PATH = ROOT / "data" / "docred" / "sample_100.json"


def download(filename: str) -> Path:
    """Tek bir dosyayi Hugging Face'ten RAW_DIR'e indirir.

    Java: Files.copy(new URL(url).openStream(), path)
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / filename
    if dest.exists():
        print(f"Zaten var, atliyorum: {dest}")
        return dest

    url = f"{HF_BASE}/{filename}"
    print(f"Indiriliyor: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "enterprise-graphrag-tutorial"})
    with urllib.request.urlopen(request) as response, dest.open("wb") as out:
        out.write(response.read())
    print(f"Kaydedildi: {dest} ({dest.stat().st_size} byte)")
    return dest


def load_gzip_json(path: Path):
    """gzip icindeki JSON'u acar. Java: new GZIPInputStream + ObjectMapper."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def to_plain_labels(raw_labels: list, relation_names: dict[str, str]) -> list[dict]:
    """DocRED'in h/t/r alanlarini bizim Relationship alanlarina cevirir."""
    labels = []
    for raw in raw_labels:
        relation_id = raw["r"]
        labels.append(
            {
                "head": raw["h"],
                "tail": raw["t"],
                "relation_id": relation_id,
                "relation_text": relation_names.get(relation_id, relation_id),
                "evidence": raw["evidence"],
            }
        )
    return labels


def main() -> None:
    annotated_path = download("train_annotated.json.gz")
    rel_info_path = download("rel_info.json.gz")

    documents = load_gzip_json(annotated_path)
    relation_names = load_gzip_json(rel_info_path)

    sample = []
    for doc in documents[:DOCUMENT_COUNT]:
        sample.append(
            {
                "title": doc["title"],
                "sents": doc["sents"],
                "vertexSet": doc["vertexSet"],
                "labels": to_plain_labels(doc.get("labels", []), relation_names),
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")

    first = sample[0]
    print(f"\n{len(sample)} belge yazildi -> {OUTPUT_PATH}")
    print(f"Ilk belge: {first['title']}")
    print(f"  cumle sayisi : {len(first['sents'])}")
    print(f"  entity sayisi: {len(first['vertexSet'])}")
    print(f"  iliski sayisi: {len(first['labels'])}")
    print("\nvertexSet + labels = ground truth. Extractor sadece title + sents gorecek.")


if __name__ == "__main__":
    main()
