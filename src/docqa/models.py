"""Domain and API models. Pydantic v2 throughout so the same types validate input and output."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    path: str
    text: str


class Chunk(BaseModel):
    """A retrievable unit. `index_text` adds the title and section so short chunks keep context."""

    model_config = ConfigDict(frozen=True)

    id: str
    doc_id: str
    title: str
    section: str
    text: str

    @property
    def index_text(self) -> str:
        return f"{self.title}. {self.section}. {self.text}"


class ScoredChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float


# ---- API request and response models -------------------------------------------------


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20)


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    retriever: str
    hits: list[Hit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int | None = Field(default=None, ge=1, le=10)


class Citation(BaseModel):
    marker: int = Field(description="The [n] number used in the answer text.")
    chunk_id: str
    doc_id: str
    title: str
    section: str


class Answer(BaseModel):
    question: str
    answer: str
    abstained: bool = Field(description="True when the service declined to answer.")
    grounded: bool = Field(
        description=(
            "True when every sentence carries a citation and every citation points at a "
            "retrieved passage."
        )
    )
    truncated: bool = Field(
        default=False,
        description="True when the generator hit its output token limit and the answer is cut off.",
    )
    citations: list[Citation]
    dropped_citations: list[int] = Field(
        default_factory=list,
        description="Markers the generator emitted that did not match any retrieved passage.",
    )
    coverage: float = Field(description="IDF-weighted share of question terms found in top hit.")
    relevance: float | None = Field(
        default=None, description="Reranker score of the top passage, when reranking is on."
    )
    retriever: str
    generator: str
    latency_ms: float


class DocumentInfo(BaseModel):
    id: str
    title: str
    chunks: int


class Health(BaseModel):
    status: str
    documents: int
    chunks: int
    retriever: str
    generator: str
