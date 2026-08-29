"""Extractor JSON'unu CALISAN Neo4j'e yazar (yeni container acmaz).

Graf semasi:

    (Document:GraphRAG {title})
         |
         | HAS_ENTITY
         v
    (Entity:GraphRAG {uid, name, type})
         |
         | REL {relation_id, relation_text}
         v
    (Entity:GraphRAG ...)

uid = "belgeBasligi::entityId"

Wipe sadece :GraphRAG etiketli dugumleri siler; senin eski grafina dokunmaz.

  .venv/bin/python scripts/load_neo4j.py
  http://localhost:7474
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRED = ROOT / "data" / "docred" / "predictions_openai.json"


def load_dotenv() -> None:
    """Proje kokundeki .env -> os.environ."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ[key.strip()] = value.strip().strip("'").strip('"')


def connect():
    """Mevcut docker 'neo4j' container: bolt://localhost:7687."""
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


def wipe(tx) -> None:
    """Sadece bu projenin dugumleri. MATCH (n) DELETE YAPMA."""
    tx.run("MATCH (n:GraphRAG) DETACH DELETE n")


def write_document(tx, doc: dict) -> None:
    title = doc["title"]

    # 1) Belge
    tx.run(
        "MERGE (d:Document:GraphRAG {title: $title})",
        title=title,
    )

    # 2) Entity + belgeye bagla
    for entity in doc.get("entities", []):
        uid = f"{title}::{entity['id']}"
        tx.run(
            """
            MERGE (e:Entity:GraphRAG {uid: $uid})
            SET e.name = $name, e.type = $type, e.doc_title = $title
            WITH e
            MATCH (d:Document:GraphRAG {title: $title})
            MERGE (d)-[:HAS_ENTITY]->(e)
            """,
            uid=uid,
            name=entity.get("name", ""),
            type=entity.get("type", ""),
            title=title,
        )

    # 3) Kenarlar
    for rel in doc.get("relationships", []):
        src = f"{title}::{rel['source_id']}"
        dst = f"{title}::{rel['target_id']}"
        if src == dst:
            continue
        tx.run(
            """
            MATCH (a:Entity:GraphRAG {uid: $src})
            MATCH (b:Entity:GraphRAG {uid: $dst})
            MERGE (a)-[r:REL {relation_id: $rid, relation_text: $text}]->(b)
            """,
            src=src,
            dst=dst,
            rid=rel.get("relation_id", ""),
            text=rel.get("relation_text", ""),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=DEFAULT_PRED)
    args = parser.parse_args()
    pred_path = args.pred if args.pred.is_absolute() else ROOT / args.pred
    if not pred_path.exists():
        raise SystemExit(f"{pred_path} yok. Once extract calistir.")

    load_dotenv()
    docs = json.loads(pred_path.read_text(encoding="utf-8"))

    driver = connect()
    try:
        with driver.session() as session:
            session.execute_write(wipe)
            for i, doc in enumerate(docs, start=1):
                session.execute_write(write_document, doc)
                print(f"[{i:3}/{len(docs)}] {doc['title']!r}")
    finally:
        driver.close()

    print()
    print("Yazildi. Browser: http://localhost:7474")
    print("MATCH (a:GraphRAG)-[r:REL]->(b:GraphRAG) RETURN a,r,b LIMIT 25")


if __name__ == "__main__":
    main()
