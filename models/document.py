from dataclasses import dataclass


@dataclass
class Document:
    """Extractor'in gordugu girdi. Ground truth (vertexSet/labels) burada yok.

    Java karsiligi:
        public record Document(String title, List<List<String>> sents) {}
    """

    title: str
    sents: list[list[str]]

    def text(self) -> str:
        """Token listelerini düz metne cevirir. Java: String.join(" ", tokens)."""
        return " ".join(" ".join(tokens) for tokens in self.sents)
