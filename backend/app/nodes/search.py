"""search_node — Qdrant'tan retrieval yapar.

Her alt sorgu için k=5 döküman getirir. Toplamda max 20 döküman olur.
Retry durumunda feedback prompt'a eklenir (daha iyi sorgu için).
"""
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from app.agent.state import ResearchState
from app.config import settings
from app.ingestion.embedder import get_embeddings, get_qdrant_client


_vector_store_cache: dict = {}


def get_vector_store() -> QdrantVectorStore:
    """Vector store'u cache'le (her sorguda yeniden oluşturma)."""
    if "vs" not in _vector_store_cache:
        client = get_qdrant_client(settings.qdrant_url)
        embeddings = get_embeddings(settings.embedding_model)
        _vector_store_cache["vs"] = QdrantVectorStore(
            client=client,
            collection_name=settings.qdrant_collection,
            embedding=embeddings,
        )
        _vector_store_cache["embeddings"] = embeddings
    return _vector_store_cache["vs"]


def deduplicate_docs(docs: list[Document]) -> list[Document]:
    """Aynı içeriğe sahip dökümanları tekilleştirir (content bazlı, article bazlı DEĞIL).

    Article bazlı dedup çok agresif — aynı maddenin farklı chunk'larını atıyor.
    Sadece tamamen aynı içeriği tekrar edenleri ele.
    """
    seen_content: set = set()
    unique: list[Document] = []
    for doc in docs:
        # İçeriğin ilk 200 karakterını hash olarak kullan
        content_key = doc.page_content.strip()[:200]
        if content_key in seen_content:
            continue
        seen_content.add(content_key)
        unique.append(doc)
    return unique


async def search_node(state: ResearchState) -> ResearchState:
    """Her alt sorgu için Qdrant'ta arama yapar, sonuçları birleştirir.

    Retry durumunda feedback varsa, sorgu zenginleştirilir.
    """
    sub_queries = state.get("sub_queries", [])
    retry = state.get("retry_count", 0)
    feedback = state.get("feedback", "")

    if not sub_queries:
        sub_queries = [state["query"]]

    # Retry'da feedback varsa, son alt sorguya ekle
    effective_queries = list(sub_queries)
    if retry > 0 and feedback:
        effective_queries = sub_queries + [feedback]
        print(f"[search] Retry #{retry} — feedback ekleniyor: {feedback}")

    print(f"\n[search] {len(effective_queries)} sorgu, k={settings.retrieval_k}")
    vs = get_vector_store()

    docs_by_query: dict = {}
    all_docs: list[Document] = []

    for i, sq in enumerate(effective_queries, 1):
        try:
            docs = vs.similarity_search(sq, k=settings.retrieval_k)
            docs_by_query[sq] = docs
            all_docs.extend(docs)
            print(f"  [{i}] '{sq[:60]}...' → {len(docs)} döküman")
        except Exception as e:
            print(f"  [{i}] HATA: {e}")
            docs_by_query[sq] = []

    # Tekilleştir
    unique_docs = deduplicate_docs(all_docs)

    state["docs_by_query"] = docs_by_query
    state["all_docs"] = unique_docs
    state["search_round"] = state.get("search_round", 0) + 1
    state["nodes_executed"] = state.get("nodes_executed", []) + ["search"]

    print(f"[search] Toplam: {len(all_docs)} → tekilleştirilmiş: {len(unique_docs)}")

    return state
