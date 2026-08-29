"""Graf sorgu. Varsayilan: LLM entity isimleri -> 2-hop.

  .venv/bin/python scripts/query_graph.py "Where is Zest Airways based?"
  .venv/bin/python scripts/query_graph.py "Philippines" --no-detect
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrievers.entity_detector import EntityDetector
from retrievers.graph_retriever import GraphRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default="Where is Zest Airways based?")
    parser.add_argument(
        "--no-detect",
        action="store_true",
        help="LLM atlama; sorguyu direkt CONTAINS seed yap",
    )
    args = parser.parse_args()

    names: list[str] | None = None
    if not args.no_detect:
        names = EntityDetector().detect(args.query)
        if not names:
            print("LLM entity bulamadi; ham query ile devam.")
            names = None

    retriever = GraphRetriever()
    try:
        result = retriever.retrieve(args.query, entity_names=names)
    finally:
        retriever.close()

    print()
    print(f"query: {args.query!r}")
    if names is not None:
        print(f"detected names: {names}")
    print(f"entities: {len(result.entities)}   relationships: {len(result.relationships)}")
    print()
    print("Entities:")
    for e in result.entities:
        print(f"  [{e.id}] {e.name}  ({e.type})")
    print()
    print("Relationships:")
    by_id = {e.id: e.name for e in result.entities}
    for r in result.relationships:
        print(
            f"  {by_id[r.source_id]!r} -[{r.relation_text or r.relation_id}]-> {by_id[r.target_id]!r}"
        )


if __name__ == "__main__":
    main()
