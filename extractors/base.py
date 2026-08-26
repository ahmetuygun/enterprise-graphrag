from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from models.document import Document
from models.entity import Entity
from models.relationship import Relationship


@dataclass
class ExtractionResult:
    """Extractor ciktisi. Java: record ExtractionResult(List<Entity> entities, List<Relationship> relationships)."""

    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)


class Extractor(ABC):
    """Tum extractor'larin uymasi gereken sozlesme. Java'daki interface.

    public interface Extractor {
        ExtractionResult extract(Document document);
    }
    """

    @abstractmethod
    def extract(self, document: Document) -> ExtractionResult:
        """Belgeden entity ve iliski cikarir. Gold label gormez."""
