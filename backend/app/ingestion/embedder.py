"""Embedding + Qdrant insert pipeline.

Local sentence-transformers kullanır. Türkçe hukuki metinler için önerilen
modeller registry'de listelenir; benchmark ile karşılaştırılabilir.

Önerilen modeller (Türkçe + hukuk):
  1. BAAI/bge-m3                        — 1024 dim, 568M, 100+ dil, top multilingual
  2. intfloat/multilingual-e5-large     — 1024 dim, 560M, MS multilingual
  3. emrecan/bert-base-turkish-mean-nli — 768 dim, 110M, Türkçe-specific
  4. sentence-transformers/paraphrase-multilingual-mpnet-base-v2 — 768 dim, 278M
"""
import os
from dataclasses import dataclass
from typing import Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


# ---------------------------------------------------------------------------
# Model registry — Türkçe / hukuki metinler için
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EmbeddingModelSpec:
    name: str
    dim: int
    size_mb: int
    languages: int
    note: str


EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    "BAAI/bge-m3": EmbeddingModelSpec(
        name="BAAI/bge-m3",
        dim=1024,
        size_mb=2300,
        languages=100,
        note="Default. Üst seviye multilingual, Türkçe dahil güçlü. Max seq 8192.",
    ),
    "intfloat/multilingual-e5-large": EmbeddingModelSpec(
        name="intfloat/multilingual-e5-large",
        dim=1024,
        size_mb=2200,
        languages=100,
        note="Microsoft multilingual-e5. bge-m3 ile karşılaştırılabilir kalite.",
    ),
    "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr": EmbeddingModelSpec(
        name="emrecan/bert-base-turkish-cased-mean-nli-stsb-tr",
        dim=768,
        size_mb=440,
        languages=1,
        note="Türkçe-specific. Küçük, hızlı. Hukuki jargon için fine-tune gerekebilir.",
    ),
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": EmbeddingModelSpec(
        name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        dim=768,
        size_mb=1100,
        languages=50,
        note="Sağlam multilingual, eski ama tutarlı. Düşük kaynak tüketimi.",
    ),
}


def get_model_spec(model_name: str) -> EmbeddingModelSpec:
    if model_name not in EMBEDDING_MODELS:
        raise ValueError(
            f"Bilinmeyen model: {model_name}. "
            f"Desteklenenler: {list(EMBEDDING_MODELS.keys())}"
        )
    return EMBEDDING_MODELS[model_name]


# ---------------------------------------------------------------------------
# Embedding yükleme
# ---------------------------------------------------------------------------

def get_embeddings(model_name: str = "BAAI/bge-m3", device: str = "cpu") -> HuggingFaceEmbeddings:
    """Local sentence-transformers embedding modeli yükler.

    bge-m3 için `query:` prefix önemli (asymmetric retrieval):
      - Query: "query: işçi kıdem tazminatı"
      - Document: metin olduğu gibi

    e5 modelleri için de prefix kullanılır.
    """
    cache_dir = os.environ.get("SENTENCE_TRANSFORMERS_HOME", "/app/.cache/sentence-transformers")
    os.makedirs(cache_dir, exist_ok=True)

    # e5 ve bge-m3 için query prompt
    model_kwargs = {"device": device, "trust_remote_code": True}
    encode_kwargs = {"normalize_embeddings": True, "batch_size": 8}

    if "e5" in model_name.lower() or "bge-m3" in model_name.lower():
        encode_kwargs["prompt"] = ""  # bge-m3 için boş prompt yeterli
    elif "e5" in model_name.lower():
        encode_kwargs["prompt"] = "query: "

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        cache_folder=cache_dir,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )
    print(f"[embedder] Model yüklendi: {model_name} (device={device})")
    return embeddings


# ---------------------------------------------------------------------------
# Qdrant işlemleri
# ---------------------------------------------------------------------------

def get_qdrant_client(url: str) -> QdrantClient:
    """Qdrant client oluşturur."""
    return QdrantClient(url=url, prefer_grpc=False, timeout=60)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int = 1024,
    recreate: bool = False,
) -> None:
    """Collection yoksa oluşturur. recreate=True ise silip yeniden yapar (model değişikliği için)."""
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)

    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False
        print(f"[embedder] Collection silindi: {collection_name}")

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE,
            ),
            optimizers_config=qmodels.OptimizersConfigDiff(default_segment_number=2),
        )
        print(f"[embedder] Collection oluşturuldu: {collection_name} (dim={vector_size})")
    else:
        info = client.get_collection(collection_name)
        print(
            f"[embedder] Collection mevcut: {collection_name} "
            f"(vectors={info.vectors_count}, dim={info.config.params.vectors.size})"
        )


def ingest_documents(
    documents: list[Document],
    qdrant_url: str,
    collection_name: str,
    embeddings: Optional[HuggingFaceEmbeddings] = None,
    batch_size: int = 32,
) -> int:
    """Chunk'ları embed edip Qdrant'a yazar.

    Returns: yazılan chunk sayısı.
    """
    if embeddings is None:
        embeddings = get_embeddings()

    client = get_qdrant_client(qdrant_url)
    ensure_collection(client, collection_name, vector_size=1024)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    total = len(documents)
    print(f"[embedder] {total} chunk Qdrant'a yazılıyor (batch={batch_size})...")

    for i in range(0, total, batch_size):
        batch = documents[i : i + batch_size]
        vector_store.add_documents(batch)
        done = min(i + batch_size, total)
        print(f"[embedder]   {done}/{total} yazıldı")

    info = client.get_collection(collection_name)
    print(f"[embedder] Bitti. Toplam vectors: {info.vectors_count}")
    return total


# ---------------------------------------------------------------------------
# Benchmark — hangi embedding modeli daha iyi?
# ---------------------------------------------------------------------------

def benchmark_embeddings(
    models: list[str],
    test_queries: list[dict],
    qdrant_url: str,
    collection_name: str = "benchmark",
) -> dict:
    """Birden fazla embedding modelini aynı test seti üzerinde karşılaştırır.

    test_queries formatı:
        [
            {"query": "kıdem tazminatı koşulları", "expected_articles": ["14", "17"]},
            ...
        ]

    Her model için:
        - retrieval recall@5 (expected article'lardan kaçı geldi)
        - retrieval mrr@5 (mean reciprocal rank)
        - ortalama latency
    """
    from langchain_qdrant import QdrantVectorStore
    import time

    results: dict = {}

    for model_name in models:
        spec = get_model_spec(model_name)
        print(f"\n[benchmark] === {model_name} (dim={spec.dim}, {spec.size_mb}MB) ===")

        # Geçici benchmark collection
        bench_collection = f"{collection_name}_{model_name.split('/')[-1].replace('-', '_')}"

        embeddings = get_embeddings(model_name)
        client = get_qdrant_client(qdrant_url)
        ensure_collection(client, bench_collection, vector_size=spec.dim, recreate=True)

        # Test chunk'ları oluştur
        bench_docs = []
        for q in test_queries:
            for art in q.get("expected_articles", []):
                bench_docs.append(
                    Document(
                        page_content=f"Madde {art}: Bu madde {q['query']} konusunu düzenler.",
                        metadata={"article": art, "query": q["query"]},
                    )
                )

        vs = QdrantVectorStore(client=client, collection_name=bench_collection, embedding=embeddings)
        vs.add_documents(bench_docs)

        # Her sorguyu çalıştır
        recalls = []
        mrrs = []
        latencies = []
        for q in test_queries:
            t0 = time.time()
            retrieved = vs.similarity_search(q["query"], k=5)
            latencies.append(time.time() - t0)

            retrieved_articles = [d.metadata.get("article") for d in retrieved]
            expected = set(q.get("expected_articles", []))
            hits = [a for a in retrieved_articles if a in expected]

            recall = len(hits) / len(expected) if expected else 0
            recalls.append(recall)

            # MRR
            for rank, art in enumerate(retrieved_articles, start=1):
                if art in expected:
                    mrrs.append(1.0 / rank)
                    break
            else:
                mrrs.append(0.0)

        avg_recall = sum(recalls) / len(recalls) if recalls else 0
        avg_mrr = sum(mrrs) / len(mrrs) if mrrs else 0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0

        results[model_name] = {
            "recall_at_5": round(avg_recall, 3),
            "mrr_at_5": round(avg_mrr, 3),
            "avg_latency_s": round(avg_latency, 3),
        }
        print(f"[benchmark] {model_name}: recall@5={avg_recall:.3f}, mrr@5={avg_mrr:.3f}, latency={avg_latency:.3f}s")

        # Cleanup
        client.delete_collection(bench_collection)

    print("\n[benchmark] === SONUÇLAR ===")
    for model, res in sorted(results.items(), key=lambda x: -x[1]["recall_at_5"]):
        print(f"  {model}: {res}")
    return results


# ---------------------------------------------------------------------------
# Tam ingestion pipeline
# ---------------------------------------------------------------------------

def main(
    pdf_path: str,
    qdrant_url: str = "http://localhost:6333",
    collection_name: str = "is_kanunu",
    use_article_chunking: bool = True,
    embedding_model: str = "BAAI/bge-m3",
) -> int:
    """Tam ingestion pipeline: PDF → chunk → embed → Qdrant."""
    from app.ingestion.loader import extract_text_from_pdf
    from app.ingestion.chunker import chunk_with_article_detection, chunk_turkish_text

    spec = get_model_spec(embedding_model)
    print(f"[pipeline] PDF: {pdf_path}")
    print(f"[pipeline] Embedding modeli: {embedding_model} (dim={spec.dim})")
    text = extract_text_from_pdf(pdf_path)

    print(f"[pipeline] Chunking ({'madde-bazlı' if use_article_chunking else 'recursive'})...")
    if use_article_chunking:
        documents = chunk_with_article_detection(text)
    else:
        documents = chunk_turkish_text(text)

    print(f"[pipeline] Embedding + Qdrant insert...")
    count = ingest_documents(documents, qdrant_url, collection_name)
    print(f"[pipeline] ✓ {count} chunk başarıyla indexlendi")
    return count


if __name__ == "__main__":
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/1.5.4857.pdf"
    url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:6333"
    coll = sys.argv[3] if len(sys.argv) > 3 else "is_kanunu"
    model = sys.argv[4] if len(sys.argv) > 4 else "BAAI/bge-m3"
    main(pdf, url, coll, embedding_model=model)
