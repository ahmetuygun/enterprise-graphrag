"""Graf uzerinden en fazla 2 hop komsu getirir.

Java:
    public class GraphRetriever {
        ExtractionResult retrieve(String query);
    }

Akis:
    1) isimle seed Entity bul  (AirAsia Zest)
    2) REL kenarlarindan 0..2 hop yuru
    3) o alt grafin Entity + Relationship listesini don
"""

from __future__ import annotations

import logging
from textwrap import dedent

from extractors.base import ExtractionResult
from graph.client import connect
from models.entity import Entity
from models.relationship import Relationship

# Cypher'de degisken hop parametre olmaz; GraphRAG icin tavan 2.
MAX_HOPS = 2
log = logging.getLogger("graphrag.cypher")


def _ensure_logging() -> None:
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _log_cypher(title: str, cypher: str, params: dict, row_count: int) -> None:
    """Calisan sorguyu terminalde goster. Java: log.info(sql + bind params)."""
    log.info("")
    log.info("==== %s ====", title)
    log.info("Cypher:\n%s", dedent(cypher).strip())
    log.info("Params: %s", params)
    log.info("Satir: %s", row_count)


class GraphRetriever:
    def __init__(self) -> None:
        _ensure_logging()
        self.driver = connect()

    def close(self) -> None:
        self.driver.close()

    def retrieve(self, query: str, entity_names: list[str] | None = None) -> ExtractionResult:
        """entity_names doluysa LLM detection sonrasi seed; yoksa ham query CONTAINS."""
        if entity_names:
            seeds = self._find_seeds_from_names(entity_names)
        else:
            seeds = self._find_seeds(query)
        if not seeds:
            return ExtractionResult(entities=[], relationships=[])

        nodes = self._nodes_within_hops(seeds)
        rels = self._rels_among(nodes)
        return self._to_result(nodes, rels)

    def _find_seeds_from_names(self, names: list[str]) -> list[str]:
        """Birden fazla tespit edilen isim: name VEYA doc_title CONTAINS."""
        cypher = """
        MATCH (e:Entity:GraphRAG)
        WHERE any(n IN $names WHERE toLower(e.name) CONTAINS toLower(n))
           OR any(n IN $names WHERE toLower(coalesce(e.doc_title, '')) CONTAINS toLower(n))
        RETURN e.uid AS uid
        LIMIT 16
        """
        with self.driver.session() as session:
            uids = [row["uid"] for row in session.run(cypher, names=names)]
        _log_cypher("1. Seed: tespit edilen isimler", cypher, {"names": names}, len(uids))
        return uids

    def _find_seeds(self, query: str) -> list[str]:
        """Once entity name, yoksa belge basligi (AirAsia Zest bir Document.title)."""
        name = query.strip()
        with self.driver.session() as session:
            by_name = """
            MATCH (e:Entity:GraphRAG)
            WHERE toLower(e.name) CONTAINS toLower($name)
            RETURN e.uid AS uid
            LIMIT 8
            """
            uids = [row["uid"] for row in session.run(by_name, name=name)]
            _log_cypher("1a. Seed: entity name CONTAINS", by_name, {"name": name}, len(uids))
            if uids:
                return uids
            by_doc = """
            MATCH (e:Entity:GraphRAG)
            WHERE toLower(coalesce(e.doc_title, '')) CONTAINS toLower($name)
            RETURN e.uid AS uid
            LIMIT 8
            """
            uids = [row["uid"] for row in session.run(by_doc, name=name)]
            _log_cypher("1b. Seed yoktu; belge title CONTAINS", by_doc, {"name": name}, len(uids))
            return uids

    def _nodes_within_hops(self, seed_uids: list[str]) -> list[dict]:
        """Seed + en fazla 2 REL uzağındaki dugumler. HAS_ENTITY hop sayilmaz."""
        cypher = """
        MATCH (seed:Entity:GraphRAG)
        WHERE seed.uid IN $uids
        MATCH path = (seed)-[:REL*0..2]-(n:Entity:GraphRAG)
        WITH collect(DISTINCT n) AS nodes
        UNWIND nodes AS n
        RETURN n.uid AS uid, n.name AS name, n.type AS type, n.doc_title AS doc_title
        """
        with self.driver.session() as session:
            rows = [dict(row) for row in session.run(cypher, uids=seed_uids)]
        _log_cypher(
            "2. 2-hop dugumler  (REL*0..2, yon yok)",
            cypher,
            {"uids": seed_uids},
            len(rows),
        )
        return rows

    def _rels_among(self, nodes: list[dict]) -> list[dict]:
        """Sadece bu dugumlerin ARASINDAKI kenarlar (alt graf)."""
        uids = [n["uid"] for n in nodes]
        cypher = """
        MATCH (a:Entity:GraphRAG)-[r:REL]->(b:Entity:GraphRAG)
        WHERE a.uid IN $uids AND b.uid IN $uids
        RETURN a.uid AS source_uid,
               b.uid AS target_uid,
               r.relation_id AS relation_id,
               r.relation_text AS relation_text
        """
        with self.driver.session() as session:
            rows = [dict(row) for row in session.run(cypher, uids=uids)]
        _log_cypher(
            "3. Alt graf kenarlari (sadece bu uid'ler arasi REL)",
            cypher,
            {"uids": uids},
            len(rows),
        )
        return rows

    def _to_result(self, nodes: list[dict], rels: list[dict]) -> ExtractionResult:
        """Neo4j uid -> bizim Entity.id (0,1,2...). Extractor ile ayni DTO."""
        uid_to_id: dict[str, int] = {}
        entities: list[Entity] = []
        for i, node in enumerate(nodes):
            uid_to_id[node["uid"]] = i
            entities.append(
                Entity(
                    id=i,
                    name=node.get("name") or "",
                    type=node.get("type") or "",
                )
            )

        relationships: list[Relationship] = []
        for rel in rels:
            src = uid_to_id.get(rel["source_uid"])
            dst = uid_to_id.get(rel["target_uid"])
            if src is None or dst is None or src == dst:
                continue
            relationships.append(
                Relationship(
                    source_id=src,
                    target_id=dst,
                    relation_id=rel.get("relation_id") or "",
                    relation_text=rel.get("relation_text") or "",
                )
            )
        return ExtractionResult(entities=entities, relationships=relationships)
