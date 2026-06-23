"""Quick retrieval smoke test."""
from app.config import settings
from app.ingestion.embedder import get_embeddings, get_qdrant_client
from langchain_qdrant import QdrantVectorStore

embeddings = get_embeddings()
client = get_qdrant_client(settings.qdrant_url)
vs = QdrantVectorStore(
    client=client,
    collection_name=settings.qdrant_collection,
    embedding=embeddings,
)

queries = [
    "Kıdem tazminatına nasıl hak kazanılır?",
    "İhbar süreleri ne kadardır?",
    "Fazla mesai ücreti nasıl hesaplanır?",
    "Yıllık izin hakkı kaç gündür?",
    "İş sözleşmesinin feshi nasıl olur?",
    "İşçi sağlığı ve iş güvenliği yükümlülükleri nelerdir?",
]

for q in queries:
    print(f"\n{'=' * 70}")
    print(f">>> SORGU: {q}")
    print("=" * 70)
    docs = vs.similarity_search(q, k=3)
    for i, d in enumerate(docs, 1):
        meta = d.metadata
        article = meta.get("article", "?")
        snippet = d.page_content.replace("\n", " ")[:120]
        print(f"  [{i}] Madde {article} | {snippet}...")

print(f"\n{'=' * 70}")
print(f"[OK] {len(queries)} sorgu test edildi")
