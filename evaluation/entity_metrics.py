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


def match_entities(gold_keys: list[set[str]], pred_keys: list[set[str]]) -> Counts:
    """1-1 eslestirme: her gold entity en fazla bir pred entity ile eslesir.

    Iki entity eslesir <=> isim kumesinde ortak eleman var.
    Greedy: her pred icin henuz alinmamis ilk gold'u kapar.
    """
    used_gold: set[int] = set()
    tp = 0
    for pred in pred_keys:
        for gold_index, gold in enumerate(gold_keys):
            if gold_index in used_gold:
                continue
            if pred & gold:  # kume kesisimi bos degil
                used_gold.add(gold_index)
                tp += 1
                break
    fp = len(pred_keys) - tp  # eslesmeyen tahmin = false positive
    fn = len(gold_keys) - tp  # eslesmeyen gold = false negative
    return Counts(tp=tp, fp=fp, fn=fn)
