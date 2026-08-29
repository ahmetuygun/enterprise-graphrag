"""Extractor entity ciktilarini DocRED gold (vertexSet) ile karsilastirir.

  .venv/bin/python scripts/evaluate_entities.py
  .venv/bin/python scripts/evaluate_entities.py --pred data/docred/predictions_openai.json

Micro = tum belgelerin TP/FP/FN'sini toplayip tek oran hesapla.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.entity_metrics import Counts, entity_surface_keys, match_entities

GOLD_PATH = ROOT / "data" / "docred" / "sample_100.json"
PRED_PATH = ROOT / "data" / "docred" / "predictions_100.json"


def gold_keys_from_vertex_set(vertex_set: list) -> list[set[str]]:
    """DocRED vertexSet -> her gold entity icin isim kumesi.

    vertexSet[i] ayni varligin mention listesidir.
    """
    keys = []
    for mentions in vertex_set:
        texts = [m["name"] for m in mentions]
        # DocRED'de ayri name alani yok; ilk mention kanonik ad kabul
        canonical = texts[0] if texts else ""
        keys.append(entity_surface_keys(canonical, texts))
    return keys


def pred_keys_from_entities(entities: list) -> list[set[str]]:
    """predictions_100.json entities -> her tahmin entity icin isim kumesi."""
    keys = []
    for entity in entities:
        mention_texts = [m["text"] for m in entity.get("mentions", [])]
        keys.append(entity_surface_keys(entity.get("name", ""), mention_texts))
    return keys


def evaluate_corpus(gold_docs: list, pred_docs: list) -> tuple[Counts, list[tuple[str, Counts]]]:
    """Belge belgesi eslestir, sayaclari topla.

    pred_docs title ile gold'a baglanir (sira kayarsa diye index degil title).
    """
    pred_by_title = {row["title"]: row for row in pred_docs}
    total = Counts(tp=0, fp=0, fn=0)
    per_doc: list[tuple[str, Counts]] = []

    for gold in gold_docs:
        title = gold["title"]
        pred = pred_by_title.get(title)
        if pred is None:
            raise SystemExit(f"Tahmin dosyasinda bu title yok: {title}")

        counts = match_entities(
            gold_keys_from_vertex_set(gold["vertexSet"]),
            pred_keys_from_entities(pred.get("entities", [])),
        )
        per_doc.append((title, counts))
        total = Counts(
            tp=total.tp + counts.tp,
            fp=total.fp + counts.fp,
            fn=total.fn + counts.fn,
        )
    return total, per_doc


def _pct(value: float) -> str:
    return f"{100 * value:5.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred",
        type=Path,
        default=PRED_PATH,
        help="Tahmin JSON (spacy veya openai ciktisi)",
    )
    args = parser.parse_args()
    pred_path = args.pred if args.pred.is_absolute() else ROOT / args.pred

    if not pred_path.exists():
        raise SystemExit(
            f"{pred_path} yok. Once: .venv/bin/python scripts/run_extract.py"
        )

    gold_docs = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    pred_docs = json.loads(pred_path.read_text(encoding="utf-8"))
    pred_titles = {row["title"] for row in pred_docs}
    skipped = [row["title"] for row in gold_docs if row["title"] not in pred_titles]
    gold_docs = [row for row in gold_docs if row["title"] in pred_titles]
    if skipped:
        print(f"Atlanan (tahmin yok): {len(skipped)} belge")

    total, per_doc = evaluate_corpus(gold_docs, pred_docs)

    print(f"Tahmin dosyasi: {pred_path}")
    print("Entity eslestirme: isim kesisimi (normalize), 1-1 greedy")
    print(f"Belgeler: {len(per_doc)}")
    print(f"TP={total.tp}  FP={total.fp}  FN={total.fn}")
    print(
        f"Precision {_pct(total.precision())}   "
        f"Recall {_pct(total.recall())}   "
        f"F1 {_pct(total.f1())}"
    )
    print()
    print("Ilk 5 belge (debug icin):")
    for title, counts in per_doc[:5]:
        print(
            f"  {title!r}: TP={counts.tp} FP={counts.fp} FN={counts.fn} "
            f"P={_pct(counts.precision())} R={_pct(counts.recall())}"
        )


if __name__ == "__main__":
    main()
