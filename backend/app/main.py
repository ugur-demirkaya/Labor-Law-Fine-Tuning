"""FastAPI uygulaması — Phase 4: streaming agent + ingest.

Endpoints:
  GET  /health           - Servis sağlık kontrolü
  POST /ingest           - PDF yükle, chunk'la, embed et, Qdrant'a yaz
  POST /ask              - Soru sor, LangGraph agent çalıştır, SSE streaming
  GET  /collection/stats - Qdrant collection istatistikleri
  GET  /models           - Yüklü Ollama modelleri
"""
import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import build_graph
from app.agent.state import make_initial_state
from app.config import settings
from app.ingestion.chunker import chunk_with_article_detection, chunk_turkish_text
from app.ingestion.embedder import (
    ensure_collection,
    get_embeddings,
    get_qdrant_client,
    ingest_documents,
)
from app.ingestion.loader import extract_text_from_bytes
from app.models import AskRequest, HealthResponse, IngestResponse

_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: modelleri yükle, Qdrant kontrol et, agent graph compile et."""
    global _graph

    print(f"[startup] Ollama: {settings.ollama_url}")
    print(f"[startup] Qdrant: {settings.qdrant_url}")
    print(f"[startup] Plan model: {settings.ollama_plan_model}")
    print(f"[startup] Eval model: {settings.ollama_eval_model}")

    try:
        get_embeddings(settings.embedding_model)
        print("[startup] ✓ Embedding model yüklendi")
    except Exception as e:
        print(f"[startup] ⚠ Embedding model yüklenemedi: {e}")

    try:
        client = get_qdrant_client(settings.qdrant_url)
        ensure_collection(client, settings.qdrant_collection, vector_size=1024)
        print("[startup] ✓ Qdrant hazır")
    except Exception as e:
        print(f"[startup] ⚠ Qdrant hatası: {e}")

    try:
        _graph = build_graph()
        print("[startup] ✓ LangGraph agent compile edildi")
    except Exception as e:
        print(f"[startup] ⚠ Agent compile hatası: {e}")

    yield
    print("[shutdown] Kapanıyor")


app = FastAPI(
    title="İş Kanunu Araştırma Asistanı",
    description="Agentic RAG (LangGraph + fine-tuned Qwen 1.5B + Ollama + Qdrant)",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static frontend serve et
import os
_static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/")
async def root():
    """Ana sayfa — chat UI."""
    index = os.path.join(os.path.dirname(__file__), "..", "static", "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return {"message": "İş Kanunu API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
async def health():
    """Servis sağlık kontrolü."""
    qdrant_ok = False
    ollama_ok = False

    try:
        client = get_qdrant_client(settings.qdrant_url)
        client.get_collections()
        qdrant_ok = True
    except Exception:
        pass

    try:
        import httpx
        r = httpx.get(f"{settings.ollama_url}/api/tags", timeout=5)
        ollama_ok = r.status_code == 200
    except Exception:
        pass

    return HealthResponse(
        status="ok" if (qdrant_ok and ollama_ok) else "degraded",
        qdrant=qdrant_ok,
        ollama=ollama_ok,
    )


@app.get("/models")
async def list_models():
    """Ollama'da yüklü modelleri listele."""
    try:
        import httpx
        r = httpx.get(f"{settings.ollama_url}/api/tags", timeout=5)
        if r.status_code == 200:
            return {"models": r.json().get("models", [])}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama bağlantı hatası: {e}")
    return {"models": []}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(...),
    use_article_chunking: bool = True,
):
    """PDF yükle, chunk'la, embed et, Qdrant'a yaz."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Sadece PDF dosyaları kabul edilir")

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Dosya boş")

    try:
        text = extract_text_from_bytes(contents, file.filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"PDF okunamadı: {e}")

    if not text.strip():
        raise HTTPException(status_code=400, detail="PDF'ten metin çıkarılamadı (taranmış olabilir)")

    if use_article_chunking:
        documents = chunk_with_article_detection(text)
    else:
        documents = chunk_turkish_text(text, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    if not documents:
        raise HTTPException(status_code=400, detail="Chunk üretilemedi")

    try:
        count = ingest_documents(
            documents,
            qdrant_url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding/Qdrant hatası: {e}")

    return IngestResponse(
        status="ok",
        chunks=count,
        collection=settings.qdrant_collection,
        filename=file.filename,
    )


@app.get("/collection/stats")
async def collection_stats():
    """Qdrant collection istatistikleri."""
    try:
        client = get_qdrant_client(settings.qdrant_url)
        info = client.get_collection(settings.qdrant_collection)
        return {
            "collection": settings.qdrant_collection,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status.name if info.status else "unknown",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qdrant hatası: {e}")


async def _ask_stream_generator(req: AskRequest) -> AsyncIterator[str]:
    """SSE event generator.

    Her LangGraph node çalıştığında event gönderir, sonunda final sonucu yollar.
    Format: "data: {json}\\n\\n"
    """
    if _graph is None:
        yield f"data: {json.dumps({'error': 'Agent not initialized'})}\n\n"
        return

    initial_state = make_initial_state(req.query, session_id="api")
    print(f"\n[/ask] Yeni sorgu: {req.query}")

    try:
        async for event in _graph.astream(initial_state):
            # event: {node_name: state_delta}
            for node_name, state_delta in event.items():
                payload = {
                    "event": "node_complete",
                    "node": node_name,
                    "data": _serialize_state_event(node_name, state_delta),
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                print(f"[/ask] Node tamamlandı: {node_name}")

        # Final state'i çekmek için tekrar çalıştır veya astream_events kullan
        # Burada son event'i kullanıcıya gönder
        final_payload = {
            "event": "complete",
            "data": {"message": "Tüm node'lar tamamlandı"},
        }
        yield f"data: {json.dumps(final_payload)}\n\n"

    except Exception as e:
        print(f"[/ask] Hata: {e}")
        yield f"data: {json.dumps({'event': 'error', 'error': str(e)})}\n\n"

    yield "data: [DONE]\n\n"


def _serialize_state_event(node: str, state_delta: dict) -> dict:
    """Her node için state delta'dan client'a gönderilecek minimal veri."""
    if node == "plan":
        return {
            "sub_queries": state_delta.get("sub_queries", []),
            "reasoning": state_delta.get("planning_reasoning", ""),
        }
    elif node == "search":
        return {
            "docs_count": len(state_delta.get("all_docs", [])),
            "search_round": state_delta.get("search_round", 0),
        }
    elif node == "evaluate":
        return {
            "sufficient": state_delta.get("sufficiency", False),
            "reason": state_delta.get("sufficiency_reason", ""),
            "retry_count": state_delta.get("retry_count", 0),
        }
    elif node == "synthesize":
        return {
            "answer_preview": (state_delta.get("final_answer", "") or "")[:200],
            "citations_count": len(state_delta.get("citations", [])),
        }
    return {}


@app.post("/ask")
async def ask(req: AskRequest):
    """Soru sor, LangGraph agent çalıştır, SSE streaming ile sonuç gönder.

    İki mod var:
    - stream=true (default): Her node tamamlandığında event gönderir
    - stream=false: Sadece final sonucu JSON olarak döner
    """
    if not req.query or len(req.query.strip()) < 3:
        raise HTTPException(status_code=400, detail="Sorgu en az 3 karakter olmalı")

    if _graph is None:
        raise HTTPException(status_code=503, detail="Agent henüz hazır değil")

    if req.stream:
        return StreamingResponse(
            _ask_stream_generator(req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        # Non-streaming: tamamını bekle, JSON döndür
        initial_state = make_initial_state(req.query)
        result = await _graph.ainvoke(initial_state)
        return {
            "query": req.query,
            "answer": result.get("final_answer", ""),
            "citations": result.get("citations", []),
            "sub_queries": result.get("sub_queries", []),
            "retry_count": result.get("retry_count", 0),
            "nodes_executed": result.get("nodes_executed", []),
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
    )
