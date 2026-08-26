from dataclasses import dataclass, field


@dataclass
class Mention:
    """Tek bir entity'nin belgede gorundugu yer.

    Java karsiligi:
        public record Mention(String text, int sentenceId, int start, int end) {}

    DocRED alani:
        { "name": "Stockholm", "sent_id": 0, "pos": [12, 13], "type": "LOC" }
    """

    text: str
    sentence_id: int
    start: int
    end: int


@dataclass
class Entity:
    """Graf dugumu. Ayni seyi anlatan mention'lar tek entity'de toplanir.

    Java karsiligi:
        public record Entity(int id, String name, String type, List<Mention> mentions) {}

    DocRED alani:
        vertexSet[i] = [ mention, mention, ... ]
        type degerleri: PER, ORG, LOC, TIME, NUM, MISC
    """

    id: int
    name: str
    type: str
    mentions: list[Mention] = field(default_factory=list)
