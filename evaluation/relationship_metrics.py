"""Iliski (kenar) eslestirme: once entity hizala, sonra (head, tail, tip).

Gold label:  head/tail = vertexSet indeksi, relation_id=P17, relation_text=country
Pred label:  source_id/target_id = bizim Entity.id  (gold indeksine esit degil)

Bu yuzden once isimle entity hizalariz, sonra ucuyu (h, t, r) bakariz.
"""

from __future__ import annotations

import re

from evaluation.entity_metrics import Counts


def normalize_relation(text: str) -> str:
    """'Country' ve 'country' ayni. P17 oldugu gibi kalir."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def relation_keys(relation_id: str, relation_text: str) -> set[str]:
    """P17 veya 'country' — ikisinden biri tutsa tip eslesir."""
    keys = {normalize_relation(relation_id), normalize_relation(relation_text)}
    keys.discard("")
    return keys


def match_relationships(
    gold: list[tuple[int, int, set[str]]],
    pred: list[tuple[int, int, set[str]]],
    require_type: bool,
) -> Counts:
    """1-1 greedy.

    require_type=True  -> (head, tail, rel)  DocRED resmi uculu
    require_type=False -> (head, tail)       kenar var mi, tip umursama
    """
    used_gold: set[int] = set()
    tp = 0
    for pred_h, pred_t, pred_rel in pred:
        for gold_index, (gold_h, gold_t, gold_rel) in enumerate(gold):
            if gold_index in used_gold:
                continue
            if (pred_h, pred_t) != (gold_h, gold_t):
                continue
            if require_type and not (pred_rel & gold_rel):
                continue
            used_gold.add(gold_index)
            tp += 1
            break
    return Counts(tp=tp, fp=len(pred) - tp, fn=len(gold) - tp)
