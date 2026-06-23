"""CLI script — PDF'i Qdrant'a yükle.

Kullanım:
    # Lokal çalıştırma (venv aktifken)
    python -m scripts.ingest data/1.5.4857.pdf

    # Belirli model ile
    python -m scripts.ingest data/1.5.4857.pdf --model intfloat/multilingual-e5-large

    # Docker container içinde
    docker compose exec backend python -m scripts.ingest /data/1.5.4857.pdf

    # Benchmark modu (modelleri karşılaştır)
    python -m scripts.ingest --benchmark
"""
import argparse
import sys
from pathlib import Path

# Proje kökünü path'e ekle
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def cmd_ingest(args):
    from app.config import settings
    from app.ingestion.embedder import main as run_ingest

    pdf_path = args.pdf
    if not Path(pdf_path).exists():
        print(f"[ingest] HATA: PDF bulunamadı: {pdf_path}")
        sys.exit(1)

    print(f"[ingest] Hedef: {settings.qdrant_url} / collection={settings.qdrant_collection}")
    print(f"[ingest] Model: {args.model or settings.embedding_model}")

    count = run_ingest(
        pdf_path=pdf_path,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        use_article_chunking=not args.no_article_chunking,
        embedding_model=args.model or settings.embedding_model,
    )
    print(f"\n[ingest] ✓ {count} chunk indexlendi")


def cmd_benchmark(args):
    from app.config import settings
    from app.ingestion.embedder import benchmark_embeddings

    test_queries = [
        {"query": "kıdem tazminatı koşulları ve hesaplanması", "expected_articles": ["14", "17", "30"]},
        {"query": "iş sözleşmesinin feshi ve ihbar süreleri", "expected_articles": ["17", "18", "19"]},
        {"query": "fazla mesai ücreti hesaplaması", "expected_articles": ["41", "63"]},
        {"query": "yıllık izin hakkı ve süreleri", "expected_articles": ["53", "54", "55", "56", "57"]},
        {"query": "işçi sağlığı ve iş güvenliği", "expected_articles": ["77", "78", "79", "80"]},
    ]

    models = args.models or [
        "BAAI/bge-m3",
        "intfloat/multilingual-e5-large",
    ]

    print(f"[benchmark] {len(models)} model × {len(test_queries)} sorgu")
    results = benchmark_embeddings(
        models=models,
        test_queries=test_queries,
        qdrant_url=settings.qdrant_url,
    )
    return results


def cmd_collection_stats(args):
    from app.config import settings
    from app.ingestion.embedder import get_qdrant_client

    client = get_qdrant_client(settings.qdrant_url)
    info = client.get_collection(settings.qdrant_collection)
    print(f"Collection: {settings.qdrant_collection}")
    print(f"  vectors: {info.vectors_count}")
    print(f"  points: {info.points_count}")
    print(f"  status: {info.status}")
    print(f"  dim: {info.config.params.vectors.size}")


def main():
    parser = argparse.ArgumentParser(description="İş Kanunu ingestion CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="PDF'i Qdrant'a yükle")
    p_ingest.add_argument("pdf", nargs="?", default="data/1.5.4857.pdf", help="PDF dosya yolu")
    p_ingest.add_argument("--model", default=None, help="Embedding model adı")
    p_ingest.add_argument("--no-article-chunking", action="store_true", help="Recursive chunking kullan")
    p_ingest.set_defaults(func=cmd_ingest)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Embedding modellerini karşılaştır")
    p_bench.add_argument("--models", nargs="+", default=None, help="Test edilecek modeller")
    p_bench.set_defaults(func=cmd_benchmark)

    # stats
    p_stats = sub.add_parser("stats", help="Collection istatistikleri")
    p_stats.set_defaults(func=cmd_collection_stats)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
