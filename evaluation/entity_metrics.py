"""Entity eslestirme ve precision / recall / F1.

Java kafasinda:
    List<Entity> gold, pred
    TP = eslesenler
    FP = tahminde olup gold'da olmayan
    FN = gold'da olup tahminde olmayan

    precision = TP / (TP + FP)   // tahminlerimin kaci dogru?
    recall    = TP / (TP + FN)   // gold'un ne kadarini buldum?
    f1        = 2PR / (P + R)    // ikisinin dengesi
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Counts:
    """Bir karsilastirmanin ham sayaclari. Java: record Counts(int tp, int fp, int fn)."""

    tp: int
    fp: int
    fn: int

    def precision(self) -> float:
        # Sifira bolme: hic tahmin yoksa precision tanimsiz, 0 kabul ederiz
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    def f1(self) -> float:
        p, r = self.precision(), self.recall()
        return (2 * p * r / (p + r)) if (p + r) else 0.0


def normalize_name(text: str) -> str:
    """Karsilastirma anahtari: kucuk harf, fazladan bosluk yok.

    Gold:  "Zest Airways, Inc."
    Pred:  "Zest Airways , Inc."   (spaCy token join bosluk birakir)
    normalize sonrasi ikisi de "zest airways,inc." olur.
    """
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"\s*,\s*", ",", collapsed)


def entity_surface_keys(name: str, mention_texts: list[str]) -> set[str]:
    """Bir entity'yi tanimlayan yuzeysel isimler.

    Gold'da tek entity birden fazla ad tasiyabilir
    (AirAsia Zest + Zest Airways). Mentions'i da anahtara katariz ki
    extractor ayri entity verse bile isim kesisiyorsa eslesebilsin.
    """
    keys = {normalize_name(name)} if name else set()
    keys.update(normalize_name(text) for text in mention_texts if text)
    keys.discard("")
    return keys


def align_entities(gold_keys: list[set[str]], pred_keys: list[set[str]]) -> dict[int, int]:
    """pred list index -> gold list index. 1-1 greedy isim kesisimi."""
    used_gold: set[int] = set()
    mapping: dict[int, int] = {}
    for pred_index, pred in enumerate(pred_keys):
        for gold_index, gold in enumerate(gold_keys):
            if gold_index in used_gold:
                continue
            if pred & gold:
                used_gold.add(gold_index)
                mapping[pred_index] = gold_index
                break
    return mapping


def match_entities(gold_keys: list[set[str]], pred_keys: list[set[str]]) -> Counts:
    """1-1 eslestirme: her gold entity en fazla bir pred entity ile eslesir.

    Iki entity eslesir <=> isim kumesinde ortak eleman var.
    Greedy: her pred icin henuz alinmamis ilk gold'u kapar.
    """
    mapping = align_entities(gold_keys, pred_keys)
    tp = len(mapping)
    fp = len(pred_keys) - tp
    fn = len(gold_keys) - tp
    return Counts(tp=tp, fp=fp, fn=fn)
