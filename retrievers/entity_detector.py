"""Sorudan SADECE entity isimlerini cikarir. Iliski extract yok.

Java: class EntityDetector { List<String> detect(String question); }

OpenAIExtractor belgeden graf uretir (entity + REL).
Bu sinif kullanici sorusuna bakar, isim listesi doner; Neo4j'den 2-hop o isimlerle cekilir.
"""

from __future__ import annotations

import logging
import os

from pydantic import BaseModel, Field

from graph.client import load_dotenv

log = logging.getLogger("graphrag.detect")

SYSTEM_PROMPT = """You extract named entities from a user question.

Return only entity names that appear in the question (people, orgs, places, works).
No relationships. No types. No extra commentary.
If there is no entity, return an empty list.
"""


class DetectedNames(BaseModel):
    """OpenAI'nin dolduracagi sema. Iliski alani YOK."""

    names: list[str] = Field(description="Entity surface names from the question")


class EntityDetector:
    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI

        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("OPENAI_API_KEY yok.")
        if "your-key-here" in api_key:
            raise SystemExit("OPENAI_API_KEY ornek deger. .env icine gercek key yaz.")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.client = OpenAI(api_key=api_key)
        _ensure_logging()

    def detect(self, question: str) -> list[str]:
        log.info("")
        log.info("==== Entity detection (structured names only, no REL) ====")
        log.info("Soru: %s", question)
        completion = self.client.chat.completions.parse(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            response_format=DetectedNames,
        )
        parsed = completion.choices[0].message.parsed
        names = parsed.names if parsed else []
        # bos / tekrar sil
        cleaned = []
        seen = set()
        for name in names:
            key = name.strip()
            if not key or key.lower() in seen:
                continue
            seen.add(key.lower())
            cleaned.append(key)
        log.info("Donen sema: DetectedNames { names: list[str] }")
        log.info("Isimler: %s", cleaned)
        return cleaned


def _ensure_logging() -> None:
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
