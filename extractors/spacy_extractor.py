"""spaCy NER + ayni cumledeki entity ciftlerinden iliski.

spaCy iliski tipi (country, part of) bilmez. Bu surumde kenar:
    "A ve B ayni cumlede gecti" -> related to
Java: class SpaCyExtractor implements Extractor
"""

from collections import defaultdict

from models.document import Document
from models.entity import Entity, Mention
from models.relationship import Relationship

from extractors.base import ExtractionResult, Extractor

# spaCy etiketi -> DocRED type
# Java: Map.of("PERSON", "PER", "ORG", "ORG", ...)
SPACY_TO_DOCRED = {
    "PERSON": "PER",
    "ORG": "ORG",
    "GPE": "LOC",
    "LOC": "LOC",
    "FAC": "LOC",
    "DATE": "TIME",
    "TIME": "TIME",
    "CARDINAL": "NUM",
    "ORDINAL": "NUM",
    "QUANTITY": "NUM",
    "PERCENT": "NUM",
    "MONEY": "NUM",
}


class SpaCyExtractor(Extractor):
    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        import spacy

        # parser/lemmatizer NER icin gerekmez; kapatmak hizlandirir
        self.nlp = spacy.load(model_name, disable=["parser", "lemmatizer"])

    def extract(self, document: Document) -> ExtractionResult:
        mentions: list[tuple[Mention, str]] = []
        for sent_id, tokens in enumerate(document.sents):
            mentions.extend(self._mentions_in_sentence(sent_id, tokens))

        entities = self._cluster_mentions(mentions)
        relationships = self._extract_relationships(entities)
        return ExtractionResult(entities=entities, relationships=relationships)

    def _mentions_in_sentence(self, sent_id: int, tokens: list[str]) -> list[tuple[Mention, str]]:
        text, token_spans = _join_tokens(tokens)
        doc = self.nlp(text)
        found: list[tuple[Mention, str]] = []
        for ent in doc.ents:
            start, end = _char_span_to_token_pos(ent.start_char, ent.end_char, token_spans)
            if start is None:
                continue
            mention = Mention(
                text=ent.text,
                sentence_id=sent_id,
                start=start,
                end=end,
            )
            found.append((mention, SPACY_TO_DOCRED.get(ent.label_, "MISC")))
        return found

    def _cluster_mentions(self, mentions: list[tuple[Mention, str]]) -> list[Entity]:
        """Ayni yuzeysel ada sahip mention'lari tek entity yapar.

        DocRED insan coreference kullanir (Royal Court Orchestra = Kungliga Hovkapellet).
        Biz v1'de sadece lowercase isim eslestiririz — basit ve eksik bir yaklasim.
        """
        groups: dict[str, list[tuple[Mention, str]]] = defaultdict(list)
        for mention, ent_type in mentions:
            groups[mention.text.strip().lower()].append((mention, ent_type))

        entities: list[Entity] = []
        for entity_id, grouped in enumerate(groups.values()):
            types = [ent_type for _, ent_type in grouped]
            majority_type = max(set(types), key=types.count)
            first_mention = grouped[0][0]
            entities.append(
                Entity(
                    id=entity_id,
                    name=first_mention.text,
                    type=majority_type,
                    mentions=[mention for mention, _ in grouped],
                )
            )
        return entities

    def _extract_relationships(self, entities: list[Entity]) -> list[Relationship]:
        """Ayni cumlede gecen entity ciftlerini kenar yapar.

        NER != relation extraction. spaCy "Philippines" ve "AirAsia Zest"
        bulur ama aralarindaki Wikidata bagini (P17 country) bilemez.
        """
        by_sentence: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for entity in entities:
            for mention in entity.mentions:
                by_sentence[mention.sentence_id].append((entity.id, mention.start))

        edges: dict[tuple[int, int], set[int]] = defaultdict(set)
        for sent_id, items in by_sentence.items():
            leftmost: dict[int, int] = {}
            for entity_id, start in items:
                if entity_id not in leftmost or start < leftmost[entity_id]:
                    leftmost[entity_id] = start
            ordered = sorted(leftmost, key=leftmost.get)
            for i, source_id in enumerate(ordered):
                for target_id in ordered[i + 1 :]:
                    edges[(source_id, target_id)].add(sent_id)

        return [
            Relationship(
                source_id=source_id,
                target_id=target_id,
                relation_id="RELATED",
                relation_text="related to",
                evidence=sorted(sentence_ids),
            )
            for (source_id, target_id), sentence_ids in edges.items()
        ]


def _join_tokens(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Token'lari boslukla birlestirir; her token'in karakter araligini tutar."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    parts: list[str] = []
    for i, token in enumerate(tokens):
        if i > 0:
            cursor += 1
        start = cursor
        end = start + len(token)
        spans.append((start, end))
        parts.append(token)
        cursor = end
    return " ".join(parts), spans


def _char_span_to_token_pos(
    char_start: int,
    char_end: int,
    token_spans: list[tuple[int, int]],
) -> tuple[int | None, int | None]:
    """spaCy karakter offset'ini DocRED token indeksine cevirir. pos = [start, end)."""
    start_i: int | None = None
    end_i: int | None = None
    for i, (tok_start, tok_end) in enumerate(token_spans):
        overlaps = tok_start < char_end and tok_end > char_start
        if not overlaps:
            continue
        if start_i is None:
            start_i = i
        end_i = i + 1
    return start_i, end_i
