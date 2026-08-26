from dataclasses import dataclass, field


@dataclass
class Relationship:
    """Graf kenari. Iki entity arasindaki yonlu iliski.

    Java karsiligi:
        public record Relationship(
            int sourceId, int targetId,
            String relationId, String relationText,
            List<Integer> evidence
        ) {}

    DocRED alani:
        {
          "head": 0,
          "tail": 2,
          "relation_id": "P17",
          "relation_text": "country",
          "evidence": [0, 3]
        }
    """

    source_id: int
    target_id: int
    relation_id: str
    relation_text: str
    evidence: list[int] = field(default_factory=list)
