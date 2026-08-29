"""OpenAI LLM ile entity + tipli iliski cikarimi.

Java: class OpenAIExtractor implements Extractor

SpaCyExtractor yerel NER idi ve iliski tipi RELATED idi.
Bu sinif her belge icin api.openai.com'a HTTP cagrisi atar;
model JSON dondurur, biz Entity/Relationship DTO'larina ceviririz.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from extractors.base import ExtractionResult, Extractor
from evaluation.entity_metrics import normalize_name
from models.document import Document
from models.entity import Entity, Mention
from models.relationship import Relationship

ROOT = Path(__file__).resolve().parent.parent
REL_INFO_PATH = ROOT / "data" / "docred" / "raw" / "rel_info.json.gz"
log = logging.getLogger("graphrag.openai")

# LLM'nin secebilecegi DocRED entity tipleri
EntityType = Literal["PER", "ORG", "LOC", "TIME", "NUM", "MISC"]

SYSTEM_PROMPT = """You extract a knowledge graph from a Wikipedia article.

Rules:
- Use ONLY facts stated in the numbered sentences. No outside knowledge.
- Merge coreferent names into ONE entity (aliases go in mentions).
- Entity types: PER, ORG, LOC, TIME, NUM, MISC.
- Relations must be specific (country, headquarters location, located in, part of, founder, ...).
  Do not use a generic "related to".
- sentence_id and evidence are 0-based sentence indexes from the input.
- source_name and target_name must match an entity name you extracted.
"""


# --- OpenAI'nin dolduracagi JSON sema (Java DTO / record) ---


class LlmMention(BaseModel):
    name: str
    sentence_id: int = Field(description="0-based sentence index")


class LlmEntity(BaseModel):
    name: str
    type: EntityType
    mentions: list[LlmMention]


class LlmRelationship(BaseModel):
    source_name: str
    target_name: str
    relation_text: str = Field(description="e.g. country, headquarters location")
    evidence: list[int]


class LlmGraph(BaseModel):
    entities: list[LlmEntity]
    relationships: list[LlmRelationship]


class OpenAIExtractor(Extractor):
    """Extractor implementasyonu: OpenAI Chat Completions + structured JSON."""

    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI

        _load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENAI_API_KEY yok. Proje kokune .env koy: OPENAI_API_KEY=sk-..."
            )
        # .env.example'daki ornek deger; OpenAI 401 doner
        if api_key.strip() in {"sk-your-key-here", "sk-your-****here"} or "your-key-here" in api_key:
            raise SystemExit(
                "OPENAI_API_KEY hala ornek deger (sk-your-key-here).\n"
                "https://platform.openai.com/account/api-keys adresinden gercek key al,\n"
                "proje kokundeki .env icine yaz: OPENAI_API_KEY=sk-..."
            )
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.client = OpenAI(api_key=api_key)
        self.relation_ids = _load_relation_ids()  # "country" -> "P17"
        _ensure_logging()
        log.info(
            "OpenAIExtractor hazir | model=%s | relation_id sozlugu=%s kayit (ornek: country->%s)",
            self.model,
            len(self.relation_ids),
            self.relation_ids.get("country", "?"),
        )

    def extract(self, document: Document) -> ExtractionResult:
        _step(
            "1. Belge geldi (extractor sadece title+sents gorur, gold yok)",
            incoming=_doc_shape(document),
        )

        user_prompt = _format_document(document)
        _step(
            "2. Belgeyi numarali duz metne cevirdik (OpenAI'ya gidecek USER mesaji)",
            incoming=_prompt_shape(user_prompt),
        )

        parsed = self._call_model(user_prompt)

        entities = _to_entities(document, parsed.entities)
        _step(
            "4. LLM entity'lerini bizim Entity DTO'ya map ettik (isim -> token start/end)",
            incoming=_llm_entities_shape(parsed.entities),
            outgoing=_entities_shape(entities),
        )

        relationships = _to_relationships(entities, parsed.relationships, self.relation_ids)
        _step(
            "5. LLM iliskilerini bizim Relationship DTO'ya map ettik (isim -> entity id, country -> P17)",
            incoming=_llm_rels_shape(parsed.relationships),
            outgoing=_rels_shape(relationships),
        )

        result = ExtractionResult(entities=entities, relationships=relationships)
        _step(
            "6. extract() bitti",
            outgoing={
                "ExtractionResult": {
                    "entities": f"list[Entity] len={len(entities)}",
                    "relationships": f"list[Relationship] len={len(relationships)}",
                }
            },
        )
        return result

    def _call_model(self, user_prompt: str) -> LlmGraph:
        """HTTP cagrisi. Java: RestClient.post(messages).body(LlmGraph.class)"""
        _step(
            "3a. OpenAI'ya istek atiyoruz: serbest metin DEGIL, response_format=LlmGraph (sema zorlamasi)",
            outgoing={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": _clip(SYSTEM_PROMPT, 160)},
                    {"role": "user", "content": _clip(user_prompt, 160)},
                ],
                "response_format": {
                    "type": "LlmGraph",
                    "entities": [{"name": "str", "type": "PER|ORG|LOC|TIME|NUM|MISC", "mentions": [{"name": "str", "sentence_id": 0}]}],
                    "relationships": [{"source_name": "str", "target_name": "str", "relation_text": "str", "evidence": [0]}],
                },
            },
        )
        completion = self.client.chat.completions.parse(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=LlmGraph,
        )
        graph = completion.choices[0].message.parsed
        if graph is None:
            graph = LlmGraph(entities=[], relationships=[])
        _step(
            "3b. OpenAI dondu: SDK parse etti, elimizde LlmGraph nesnesi (biz JSON string parse etmedik)",
            incoming=_llm_graph_shape(graph),
        )
        return graph


def _format_document(document: Document) -> str:
    """Modele token listesi degil, numarali duz cumle veririz."""
    lines = [f"Title: {document.title}", ""]
    for sent_id, tokens in enumerate(document.sents):
        lines.append(f"[{sent_id}] {' '.join(tokens)}")
    return "\n".join(lines)


def _to_entities(document: Document, llm_entities: list[LlmEntity]) -> list[Entity]:
    """LLM isimlerini DocRED token araligina oturtur (start/end)."""
    entities: list[Entity] = []
    for entity_id, raw in enumerate(llm_entities):
        mentions: list[Mention] = []
        seen: set[tuple[int, int, int]] = set()
        for raw_mention in raw.mentions:
            sent_id = raw_mention.sentence_id
            if not (0 <= sent_id < len(document.sents)):
                continue
            span = _find_token_span(document.sents[sent_id], raw_mention.name)
            if span is None:
                span = _find_token_span(document.sents[sent_id], raw.name)
            if span is None:
                continue
            start, end = span
            key = (sent_id, start, end)
            if key in seen:
                continue
            seen.add(key)
            mentions.append(
                Mention(
                    text=" ".join(document.sents[sent_id][start:end]),
                    sentence_id=sent_id,
                    start=start,
                    end=end,
                )
            )
        entities.append(
            Entity(
                id=entity_id,
                name=raw.name,
                type=raw.type,
                mentions=mentions,
            )
        )
    return entities


def _to_relationships(
    entities: list[Entity],
    llm_rels: list[LlmRelationship],
    relation_ids: dict[str, str],
) -> list[Relationship]:
    """source_name/target_name stringlerini entity id'ye cevirir."""
    by_name: dict[str, int] = {}
    for entity in entities:
        by_name[normalize_name(entity.name)] = entity.id
        for mention in entity.mentions:
            by_name.setdefault(normalize_name(mention.text), entity.id)

    relationships: list[Relationship] = []
    for raw in llm_rels:
        source_id = by_name.get(normalize_name(raw.source_name))
        target_id = by_name.get(normalize_name(raw.target_name))
        if source_id is None or target_id is None or source_id == target_id:
            continue
        text = raw.relation_text.strip()
        relationships.append(
            Relationship(
                source_id=source_id,
                target_id=target_id,
                relation_id=relation_ids.get(text.lower(), text),
                relation_text=text,
                evidence=sorted({i for i in raw.evidence if i >= 0}),
            )
        )
    return relationships


def _find_token_span(tokens: list[str], name: str) -> tuple[int, int] | None:
    """Ismi cumle token'lari icinde ara. Eslesmezse None.

    LLM "Philippines" der; DocRED token listesinde start/end lazim.
    """
    needle = normalize_name(name)
    if not needle:
        return None
    for start in range(len(tokens)):
        for end in range(start + 1, len(tokens) + 1):
            candidate = normalize_name(" ".join(tokens[start:end]))
            if candidate == needle:
                return start, end
            if len(candidate) > len(needle):
                break
    return None


def _load_relation_ids() -> dict[str, str]:
    """rel_info: P17 -> country  ==>  country -> P17"""
    if not REL_INFO_PATH.exists():
        return {}
    with gzip.open(REL_INFO_PATH, "rt", encoding="utf-8") as f:
        pid_to_name: dict[str, str] = json.load(f)
    return {name.lower(): pid for pid, name in pid_to_name.items()}


def _load_dotenv() -> None:
    """Java .properties: proje kokundeki .env, ortam degiskenini ezer.

    Onceki denemede shell'de kalan ornek key'in .env'i ezmesini istemeyiz.
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        os.environ[key.strip()] = value.strip().strip("'").strip('"')


# --- Uctan uca log: tam veri degil, yapi + ilk ornek ---


def _ensure_logging() -> None:
    """Java: Logger.getLogger(...). setLevel(INFO). Cift satiri onlemek icin propagate=False."""
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _clip(text: str, limit: int = 160) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return f"{one_line[:limit]}...  [{len(text)} char toplam]"


def _step(title: str, incoming: object | None = None, outgoing: object | None = None) -> None:
    log.info("")
    log.info("==== %s ====", title)
    if incoming is not None:
        log.info("GIRDI yapisi:\n%s", json.dumps(incoming, ensure_ascii=False, indent=2, default=str))
    if outgoing is not None:
        log.info("CIKTI yapisi:\n%s", json.dumps(outgoing, ensure_ascii=False, indent=2, default=str))


def _doc_shape(document: Document) -> dict:
    first = document.sents[0] if document.sents else []
    return {
        "type": "Document",
        "title": document.title,
        "sents": f"list[list[str]]  ({len(document.sents)} cumle)",
        "ilk_cumle_ornek": {
            "sent_id": 0,
            "token_count": len(first),
            "ilk_tokenlar": first[:8],
            "not": "kalan tokenlar loglanmiyor",
        },
    }


def _prompt_shape(user_prompt: str) -> dict:
    lines = user_prompt.splitlines()
    return {
        "type": "str (USER message)",
        "line_count": len(lines),
        "baslik_satiri": lines[0] if lines else "",
        "ilk_cumle_satiri": next((ln for ln in lines if ln.startswith("[0]")), None),
        "onizleme": _clip(user_prompt, 200),
    }


def _llm_graph_shape(graph: LlmGraph) -> dict:
    return {
        "type": "LlmGraph",
        "entities": _llm_entities_shape(graph.entities),
        "relationships": _llm_rels_shape(graph.relationships),
    }


def _llm_entities_shape(entities: list[LlmEntity]) -> dict:
    first = None
    if entities:
        dump = entities[0].model_dump()
        extra = len(dump.get("mentions", [])) - 1
        if extra > 0:
            dump["mentions"] = [dump["mentions"][0], f"... +{extra} mention daha"]
        first = dump
    return {
        "type": "list[LlmEntity]",
        "count": len(entities),
        "item_fields": {"name": "str", "type": "PER|ORG|LOC|TIME|NUM|MISC", "mentions": [{"name": "str", "sentence_id": "int"}]},
        "ilk_ornek": first,
    }


def _llm_rels_shape(rels: list[LlmRelationship]) -> dict:
    return {
        "type": "list[LlmRelationship]",
        "count": len(rels),
        "item_fields": {
            "source_name": "str",
            "target_name": "str",
            "relation_text": "str  (country, part of, ...)",
            "evidence": "list[int]  (cumle no)",
        },
        "ilk_ornek": rels[0].model_dump() if rels else None,
    }


def _entities_shape(entities: list[Entity]) -> dict:
    first = None
    if entities:
        e = entities[0]
        mention_preview: list = []
        if e.mentions:
            m = e.mentions[0]
            mention_preview.append(
                {
                    "text": m.text,
                    "sentence_id": m.sentence_id,
                    "start": m.start,
                    "end": m.end,
                }
            )
            if len(e.mentions) > 1:
                mention_preview.append(f"... +{len(e.mentions) - 1} mention daha")
        else:
            mention_preview = []  # LLM isim verdi, token araligi bulunamadi
        first = {
            "id": e.id,
            "name": e.name,
            "type": e.type,
            "mentions": mention_preview,
        }
        if not e.mentions:
            first["not"] = "mentions bos: LLM isim verdi, token araligi bulunamadi"
    return {
        "type": "list[Entity]",
        "count": len(entities),
        "item_fields": {
            "id": "int",
            "name": "str",
            "type": "str",
            "mentions": [{"text": "str", "sentence_id": "int", "start": "int", "end": "int"}],
        },
        "ilk_ornek": first,
    }


def _rels_shape(rels: list[Relationship]) -> dict:
    first = None
    if rels:
        r = rels[0]
        first = {
            "source_id": r.source_id,
            "target_id": r.target_id,
            "relation_id": r.relation_id,
            "relation_text": r.relation_text,
            "evidence": r.evidence,
        }
    return {
        "type": "list[Relationship]",
        "count": len(rels),
        "item_fields": {
            "source_id": "int",
            "target_id": "int",
            "relation_id": "P17 veya metin",
            "relation_text": "str",
            "evidence": "list[int]",
        },
        "ilk_ornek": first,
    }
