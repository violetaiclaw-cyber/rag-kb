from abc import ABC, abstractmethod

from src.types import Chunk, CitationReport, GroundednessReport


class GroundednessScorer(ABC):
    @abstractmethod
    def score(self, response: str, chunks: list[Chunk]) -> GroundednessReport:
        ...


class CitationVerifier(ABC):
    @abstractmethod
    def verify(self, response: str, chunks: list[Chunk]) -> CitationReport:
        ...


class ContradictionDetector(ABC):
    @abstractmethod
    def detect(self, claim_a: str, claim_b: str) -> bool:
        ...
