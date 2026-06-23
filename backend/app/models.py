from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    stream: bool = Field(default=True, description="SSE streaming mod")


class AskResponse(BaseModel):
    answer: str
    citations: list[str] = []
    sub_queries: list[str] = []
    retry_count: int = 0
    nodes_executed: list[str] = []


class IngestResponse(BaseModel):
    status: str
    chunks: int
    collection: str
    filename: str


class HealthResponse(BaseModel):
    status: str
    qdrant: bool
    ollama: bool
    postgres: bool = False
