"""Tahmin iliskilerini DocRED gold labels ile karsilastirir.

  .venv/bin/python scripts/evaluate_relationships.py
  .venv/bin/python scripts/evaluate_relationships.py --pred data/docred/predictions_openai.json

Iki skor:
  typed   = (head, tail, relation)  — dogru kenar + dogru tip
  untyped = (head, tail)            — dogru cift, tip yanlis olsa da TP
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.entity_metrics import Counts, align_entities, entity_surface_keys
from evaluation.relationship_metrics import match_relationships, relation_keys

GOLD_PATH = ROOT / "data" / "docred" / "sample_100.json"
PRED_PATH = ROOT / "data" / "docred" / "predictions_100.json"


def gold_entity_keys(vertex_set: list) -> list[set[str]]:
    keys = []
    for mentions in vertex_set:
        texts = [m["name"] for m in mentions]
        keys.append(entity_surface_keys(texts[0] if texts else "", texts))
    return keys


def pred_entity_keys(entities: list) -> list[set[str]]:
    keys = []
    for entity in entities:
        mention_texts = [m["text"] for m in entity.get("mentions", [])]
        keys.append(entity_surface_keys(entity.get("name", ""), mention_texts))
    return keys


def gold_triples(labels: list) -> list[tuple[int, int, set[str]]]:
    triples = []
    for label in labels:
        triples.append(
            (
                int(label["head"]),
                int(label["tail"]),
                relation_keys(label.get("relation_id", ""), label.get("relation_text", "")),
            )
        )
    return triples


def pred_triples_in_gold_ids(
    pred_doc: dict,
    pred_index_to_gold: dict[int, int],
) -> list[tuple[int, int, set[str]]]:
    """source_id/target_id'yi gold vertexSet indeksine cevir. Hizalanmayan entity'li kenar dusar (FP)."""
    entities = pred_doc.get("entities", [])
    # list index -> Entity.id ; hizalama list index uzerinden
    id_to_gold: dict[int, int] = {}
    for pred_index, entity in enumerate(entities):
        gold_index = pred_index_to_gold.get(pred_index)
        if gold_index is None:
            continue
        id_to_gold[int(entity.get("id", pred_index))] = gold_index

    triples = []
    for rel in pred_doc.get("relationships", []):
        source_gold = id_to_gold.get(int(rel["source_id"]))
        target_gold = id_to_gold.get(int(rel["target_id"]))
        if source_gold is None or target_gold is None:
            # entity gold'a oturmadi -> bu kenar eslesemez, yine de pred sayisine girsin
            triples.append((-1, -1, relation_keys(rel.get("relation_id", ""), rel.get("relation_text", ""))))
            continue
        triples.append(
            (
                source_gold,
                target_gold,
                relation_keys(rel.get("relation_id", ""), rel.get("relation_text", "")),
            )
        )
    return triples


def evaluate_doc(gold: dict, pred: dict) -> tuple[Counts, Counts]:
    mapping = align_entities(gold_entity_keys(gold["vertexSet"]), pred_entity_keys(pred.get("entities", [])))
    gold_rel = gold_triples(gold.get("labels", []))
    pred_rel = pred_triples_in_gold_ids(pred, mapping)
    typed = match_relationships(gold_rel, pred_rel, require_type=True)
    untyped = match_relationships(gold_rel, pred_rel, require_type=False)
    return typed, untyped


def evaluate_corpus(gold_docs: list, pred_docs: list) -> tuple[Counts, Counts, list]:
    pred_by_title = {row["title"]: row for row in pred_docs}
    typed_total = Counts(0, 0, 0)
    untyped_total = Counts(0, 0, 0)
    per_doc = []
    for gold in gold_docs:
        pred = pred_by_title.get(gold["title"])
        if pred is None:
            raise SystemExit(f"Tahmin dosyasinda bu title yok: {gold['title']}")
        typed, untyped = evaluate_doc(gold, pred)
        per_doc.append((gold["title"], typed, untyped))
        typed_total = Counts(
            typed_total.tp + typed.tp,
            typed_total.fp + typed.fp,
            typed_total.fn + typed.fn,
        )
        untyped_total = Counts(
            untyped_total.tp + untyped.tp,
            untyped_total.fp + untyped.fp,
            untyped_total.fn + untyped.fn,
        )
    return typed_total, untyped_total, per_doc


def _pct(value: float) -> str:
    return f"{100 * value:5.1f}%"


def _line(name: str, counts: Counts) -> str:
    return (
        f"{name:8}  TP={counts.tp:4} FP={counts.fp:4} FN={counts.fn:4}  "
        f"P={_pct(counts.precision())} R={_pct(counts.recall())} F1={_pct(counts.f1())}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=PRED_PATH)
    args = parser.parse_args()
    pred_path = args.pred if args.pred.is_absolute() else ROOT / args.pred
    if not pred_path.exists():
        raise SystemExit(f"{pred_path} yok. Once extract calistir.")

    gold_docs = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    pred_docs = json.loads(pred_path.read_text(encoding="utf-8"))
    pred_titles = {row["title"] for row in pred_docs}
    skipped = [row["title"] for row in gold_docs if row["title"] not in pred_titles]
    gold_docs = [row for row in gold_docs if row["title"] in pred_titles]
    if skipped:
        print(f"Atlanan (tahmin yok): {len(skipped)} belge")

    typed, untyped, per_doc = evaluate_corpus(gold_docs, pred_docs)
    print(f"Tahmin dosyasi: {pred_path}")
    print(f"Belgeler: {len(per_doc)}")
    print("Iliski eslestirme: once entity isim hizasi, sonra kenar")
    print(_line("typed", typed))
    print(_line("untyped", untyped))
    print()
    print("typed   = dogru iki entity + dogru tip (P17/country)")
    print("untyped = dogru iki entity (spaCy RELATED bile kenar TP olabilir)")
    print()
    print("Ilk 5 belge:")
    for title, t, u in per_doc[:5]:
        print(f"  {title!r}")
        print(f"    {_line('typed', t)}")
        print(f"    {_line('untyped', u)}")


if __name__ == "__main__":
    main()
