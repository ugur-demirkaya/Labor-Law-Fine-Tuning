# Agentic İş Kanunu Araştırma Asistanı

> **Amaç:** LangGraph + Fine-Tuned Qwen 1.5B + Docker ile end-to-end AI projesi.
> **Domain:** Türk İş Kanunu (4857 sayılı).
> **Toplam maliyet:** $0.
> **Yaklaşım:** Pure-local (sıfır dış API bağımlılığı — tüm LLM'ler Ollama, embedding local).

---

## Değişiklik Geçmişi

| Versiyon | Tarih | Not |
|---|---|---|
| v1 | 2026-06-23 | İlk plan: Groq API + Qdrant Cloud + HF Inference |
| v2 | 2026-06-23 | **Revize:** Pure-local. Tüm LLM'ler Ollama (qwen2.5:7b plan/synthesize, FT qwen2.5:1.5b evaluate), embedding local sentence-transformers bge-m3, Qdrant Docker container'da. |
| v3 | 2026-06-23 | **Fine-tune tamamlandı:** 58 temiz örnek ile Colab T4'te QLoRA eğitildi, GGUF export, Ollama'ya import edildi. Evaluate node text parser + fallback ile güncellendi. Toplam sorgu süresi 86s → 28s (%67 iyileşme). |

---

## 1. Genel Sistem Mimarisi (v2 Pure-Local)

```
┌─────────────────────────────────────────────────────────┐
│                User (Web UI)                             │
│         Next.js + assistant-ui (Vercel)                  │
└───────────────────────┬─────────────────────────────────┘
                        │ SSE streaming
┌───────────────────────▼─────────────────────────────────┐
│               FastAPI Backend (Fly.io)                   │
│           /ingest   (PDF upload → chunk → embed → Qdrant)│
│           /ask      (query → LangGraph agent)            │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                 LangGraph Agent                          │
│                                                          │
│    plan ──→ search ──→ evaluate ──→ synthesize          │
│                ▲          │ yetersiz                     │
│                └──────────┘ (max 3 retry)               │
└───────┬──────────────────────────┬──────────────────────┘
        │                          │
┌───────▼──────┐  ┌────────────────▼─────────────────────┐
│  Qdrant      │  │         Ollama (local)                 │
│  (Docker)    │  │  plan/synthesize: qwen2.5:7b          │
│              │  │  evaluate: qwen2.5:1.5b (fine-tuned)  │
└──────────────┘  └──────────────────────────────────────┘
                  
Embedding: sentence-transformers bge-m3 (local, CPU)
PostgreSQL: Docker container
Observability: LangFuse (self-host, Docker)
CI/CD: GitHub Actions
```

**Pure-Local Avantajları:**
- $0 toplam maliyet
- Offline çalışır
- Veri dışarı çıkmaz (KVKK / banka uyumu)
- GitHub'da klonla-çalıştır: `docker compose up`

---

## 2. LangGraph State Machine Detayı

### 2.1 State Schema

```python
from typing import TypedDict, Annotated
from operator import add

class ResearchState(TypedDict):
    query: str                        # Kullanıcının asıl sorusu
    sub_queries: list[str]            # plan node çıktısı (alt sorular)
    docs_by_query: dict               # {sub_query: [chunk1, chunk2, ...]}
    sufficiency: bool                 # evaluate kararı
    sufficiency_reason: str           # neden yeterli / yetersiz
    feedback: str                     # evaluate'dan search'e geri bildirim
    final_answer: str                 # synthesize çıktısı
    citations: list[str]              # kaynak madde numaraları
    retry_count: int                  # max 3
```

### 2.2 Node'lar (v2 Pure-Local)

| Node | Görevi | LLM |
|---|---|---|
| `plan` | Kullanıcı sorusunu 2-4 alt sorguya böler | Ollama **qwen2.5:7b** (local) |
| `search` | Her alt sorgu için Qdrant'ta vektör arama yapar | Yok (sadece Qdrant) |
| `evaluate` | Bulunan dökümanlar soruyu cevaplamak için yeterli mi? | Ollama **qwen2.5:1.5b (fine-tuned)** |
| `synthesize` | Tüm retriever edilen dökümanları kullanarak kaynaklı cevap üretir | Ollama **qwen2.5:7b** (local) |

### 2.3 Graph

```python
from langgraph.graph import StateGraph, END

def build_graph() -> StateGraph:
    builder = StateGraph(ResearchState)

    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("evaluate", evaluate_node)
    builder.add_node("synthesize", synthesize_node)

    builder.set_entry_point("plan")
    builder.add_edge("plan", "search")
    builder.add_edge("search", "evaluate")

    builder.add_conditional_edges(
        "evaluate",
        route_evaluate,
        {
            "synthesize": "synthesize",   # yeterli → cevap üret
            "search": "search",            # yetersiz → tekrar ara (max 3)
        }
    )
    builder.add_edge("synthesize", END)

    return builder.compile()

def route_evaluate(state: ResearchState) -> str:
    if state["sufficiency"]:
        return "synthesize"
    if state["retry_count"] >= 3:
        return "synthesize"  # mecburi, en iyisiyle cevap ver
    return "search"
```

---

## 3. Fine-Tune: Qwen 2.5 1.5B

### 3.1 Hedef

Qwen 1.5B'yi **"Türkçe hukuk metninde retrieval yeterliliği değerlendirme"** görevine eğit.

- **Input:** SORU + ALINAN_BELGELER
- **Output:** `YETERLI` veya `YETERSIZ` + kısa sebep

### 3.2 Veri Seti Formatı (JSONL)

```json
{
  "messages": [
    {
      "role": "system",
      "content": "Sen bir retrieval kalite değerlendiricisin. Verilen SORU ve ALINAN BELGELERİ değerlendir. Cevabın 'YETERLI: açıklama' veya 'YETERSIZ: açıklama' formatında olsun."
    },
    {
      "role": "user",
      "content": "SORU: İşçi kıdem tazminatına nasıl hak kazanır?\n\nALINAN BELGELER:\n1. Madde 14: Kıdem tazminatı, en az bir yıllık çalışma süresini dolduran işçiye...\n2. Madde 17: İşveren tarafından haklı sebep olmaksızın fesih halinde..."
    },
    {
      "role": "assistant",
      "content": "YETERLI: Belgeler kıdem tazminatı koşullarını (1 yıl çalışma + haksız fesih) eksiksiz içeriyor."
    }
  ]
}
```

Toplam ~500 örnek. Yarısı `YETERLI`, yarısı `YETERSIZ`. Groq API ile sentetik üretilecek.

### 3.3 Eğitim Parametreleri

| Parametre | Değer |
|---|---|
| Base model | `unsloth/Qwen2.5-1.5B-Instruct` |
| Yöntem | QLoRA (4-bit quantization + LoRA) |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Learning rate | 2e-4 |
| Epochs | 3 |
| Batch size | 4 (gradient accumulation: 4) |
| Max sequence length | 2048 |
| GPU | Google Colab T4 (ücretsiz) |
| Süre | ~45-60 dakika |
| Framework | Unsloth |

### 3.4 Fine-Tune Adımları (v2 Pure-Local)

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ 1. Veri Üret     │ ──→ │ 2. Colab Eğitim  │ ──→ │ 3. Lokal Serving │
│ Senin PC (Ollama)│     │ Google Colab T4  │     │ Ollama           │
│ qwen2.5:7b       │     │ finetune.ipynb   │     │ qwen-legal-eval  │
│ generate_dataset │     │ Unsloth QLoRA    │     │                  │
│ .py              │     │                  │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

**Adım 1 — Veri Üretimi** (`training/generate_dataset.py`):
- İş Kanunu PDF'ini chunk'la, her chunk'tan soru-cevap ikilisi üret
- **Ollama qwen2.5:7b** ile sentetik veri üret (Groq yerine, offline)
- Prompt: "Bu maddeden bir soru ve tam cevap üret" + "Bu maddeden alakasız bir parça seç"

**Adım 2 — Eğitim** (`training/finetune.ipynb`):
- Colab'da aç, T4 GPU seç
- Veri setini Hugging Face'e yükle veya doğrudan notebook'a göm
- Unsloth LoRA eğitimi, merge, GGUF export
- GGUF'u indir

**Adım 3 — Ollama Serving**:
```bash
# GGUF'tan Ollama model oluştur
ollama create qwen-legal-eval -f Modelfile

# Test
ollama run qwen-legal-eval "SORU: ... ALINAN BELGELER: ..."
# Beklenen: "YETERLI: ..." veya "YETERSIZ: ..."
```

### 3.5 Ollama Modelfile

```
FROM ./qwen-legal-eval.Q4_K_M.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
SYSTEM """Sen bir retrieval kalite değerlendiricisin. Cevabın 'YETERLI: açıklama' veya 'YETERSIZ: açıklama' formatında olsun."""
PARAMETER temperature 0.1
PARAMETER top_p 0.9
```

---

## 4. Docker Compose

```yaml
version: '3.8'

services:
  # --- Backend (FastAPI + LangGraph) ---
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    env_file:
      - .env
    environment:
      - GROQ_API_KEY=${GROQ_API_KEY}
      - QDRANT_URL=${QDRANT_URL:-http://qdrant:6333}
      - QDRANT_API_KEY=${QDRANT_API_KEY}
      - OLLAMA_URL=${OLLAMA_URL:-http://ollama:11434}
      - DATABASE_URL=postgresql://postgres:langchain@postgres:5432/langgraph
      - LANGFUSE_HOST=http://langfuse:3000
    depends_on:
      qdrant:
        condition: service_healthy
      ollama:
        condition: service_healthy
    volumes:
      - ./backend:/app
      - ./data:/data

  # --- Frontend (Next.js + assistant-ui) ---
  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    environment:
      - NEXT_PUBLIC_API_URL=http://localhost:8000
    depends_on:
      - backend

  # --- Qdrant Vector DB ---
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/health"]
      interval: 10s
      timeout: 5s
      retries: 5

  # --- PostgreSQL (LangGraph checkpoint + LangFuse) ---
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: langchain
    ports:
      - "5432:5432"
    volumes:
      - pg_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 5s
      retries: 5

  # --- Ollama (Fine-tuned Qwen 1.5B) ---
  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:11434/api/tags"]
      interval: 10s
      timeout: 5s
      retries: 5
    # GPU passthrough için (opsiyonel):
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: 1
    #           capabilities: [gpu]

  # --- LangFuse (LLM Observability) ---
  langfuse:
    image: langfuse/langfuse:latest
    ports:
      - "3001:3000"
    environment:
      DATABASE_URL: postgresql://postgres:langchain@postgres:5432/langfuse
      NEXTAUTH_SECRET: mysecret
      SALT: mysalt
    depends_on:
      postgres:
        condition: service_healthy

volumes:
  qdrant_data:
  pg_data:
  ollama_data:
```

---

## 5. Proje Dizini Yapısı

```
agentic-labor-law-research/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI uygulaması
│   │   ├── config.py             # .env'den yapılandırma
│   │   ├── models.py             # Pydantic şemaları
│   │   ├── agent/
│   │   │   ├── __init__.py
│   │   │   ├── graph.py          # LangGraph tanımı
│   │   │   └── state.py          # ResearchState TypedDict
│   │   ├── nodes/
│   │   │   ├── __init__.py
│   │   │   ├── plan.py           # Groq ile soru parçalama
│   │   │   ├── search.py         # Qdrant retrieval
│   │   │   ├── evaluate.py       # Fine-tuned Qwen çağrısı
│   │   │   └── synthesize.py     # Groq ile cevap üretimi
│   │   └── ingestion/
│   │       ├── __init__.py
│   │       ├── loader.py         # PDF → metin
│   │       ├── chunker.py        # Türkçe chunking
│   │       └── embedder.py       # Embedding → Qdrant insert
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── app/
│   │   ├── page.tsx              # Ana chat sayfası
│   │   ├── layout.tsx
│   │   ├── ingest/
│   │   │   └── page.tsx          # PDF upload sayfası
│   │   └── api/
│   │       └── ask/route.ts      # Backend proxy
│   ├── components/
│   │   ├── ChatView.tsx          # assistant-ui chat
│   │   ├── PdfUploader.tsx
│   │   └── Citations.tsx         # Kaynak gösterimi
│   ├── Dockerfile
│   ├── package.json
│   └── next.config.js
├── training/
│   ├── generate_dataset.py       # Groq ile sentetik veri
│   ├── dataset.jsonl             # Çıktı
│   ├── finetune.ipynb            # Colab notebook (Unsloth)
│   └── qwen-legal-eval.Modelfile # Ollama import
├── docker-compose.yml
├── .env.example
├── .github/
│   └── workflows/
│       └── ci.yml                # test + lint + deploy
├── docs/
│   ├── architecture.png          # Mimari diyagram
│   └── demo-screenshots/
├── data/
│   └── is-kanunu.pdf             # 4857 sayılı kanun PDF'i
├── README.md
└── plan.md                       # Bu dosya
```

---

## 6. API Endpoint'leri

| Method | Path | Açıklama |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | PDF yükle, chunk'la, embed, Qdrant'a yaz |
| `POST` | `/ask` | Soru sor, LangGraph agent çalıştır, SSE streaming cevap döndür |
| `GET` | `/ask/{session_id}` | Geçmiş sorguları getir |
| `DELETE` | `/ask/{session_id}` | Oturumu temizle |

### `/ask` - SSE Streaming Response

```python
@router.post("/ask")
async def ask(
    request: AskRequest,
    session_id: str = Depends(get_session_id),
):
    async def event_generator():
        graph = build_graph()
        initial_state = {
            "query": request.query,
            "sub_queries": [],
            "docs_by_query": {},
            "sufficiency": False,
            "sufficiency_reason": "",
            "feedback": "",
            "final_answer": "",
            "citations": [],
            "retry_count": 0,
        }
        async for event in graph.astream(initial_state):
            # Her node tamamlandığında client'a durum gönder
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
    )
```

### `/ingest` - PDF Upload

```python
@router.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
):
    # 1. PDF → text
    text = extract_text_from_pdf(file.file)
    
    # 2. Türkçe chunk (1000 token, 200 overlap)
    chunks = chunk_turkish_text(text, chunk_size=1000, overlap=200)
    
    # 3. Embed (bge-m3 via Hugging Face)
    embeddings = HuggingFaceInferenceAPIEmbeddings(
        api_key=hf_token,
        model_name="BAAI/bge-m3",
    )
    
    # 4. Qdrant'a yaz
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="is-kanunu",
    )
    
    return {"status": "ok", "chunks": len(chunks)}
```

---

## 7. Türkçe Chunking Stratejisi

```python
def chunk_turkish_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    """Türkçe metin için cümle bazlı recursive chunking."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )
    return splitter.create_documents([text])
```

---

## 8. Deployment

| Servis | Platform | Free Tier Limiti |
|---|---|---|
| Backend (FastAPI) | Fly.io | 3 shared VM, 256MB RAM each |
| Frontend (Next.js) | Vercel | 100GB bandwidth/ay |
| Qdrant | Qdrant Cloud | 1GB cluster, 100K vektör |
| PostgreSQL | Neon | 0.5GB, 3 proje |
| Ollama (GPU) | Fly.io GPU (varsa) veya Hugging Face Inference API fallback | — |
| CI/CD | GitHub Actions | Public repo: unlimited |
| Observability | LangFuse (Fly.io'da self-host) | Limitsiz |
| Model Registry | Hugging Face Hub | 100GB ücretsiz |

### Ollama Deployment Alternatifleri

| Yöntem | Maliyet | Not |
|---|---|---|
| Fly.io GPU machine | Bilinmiyor (yeni) | En temiz çözüm |
| Hugging Face Inference Endpoint | Free tier | Qwen 1.5B 4-bit ~1GB RAM, T4 yeter |
| Kendi PC + ngrok | $0 | Geliştirme/test için ideal |
| RunPod serverless | ~$0.0002/request | Production en ucuz |

---

## 9. GitHub Actions CI/CD

```yaml
name: CI/CD

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r backend/requirements.txt
      - run: pip install pytest pytest-asyncio
      - run: pytest backend/tests/

  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install ruff
      - run: ruff check backend/

  deploy-backend:
    needs: [test, lint]
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: superfly/flyctl-actions/setup-flyctl@master
      - run: flyctl deploy --config backend/fly.toml
        env:
          FLY_API_TOKEN: ${{ secrets.FLY_API_TOKEN }}

  deploy-frontend:
    needs: [test, lint]
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Deploy to Vercel
        run: npx vercel --prod --token=${{ secrets.VERCEL_TOKEN }}
```

---

## 10. Adım Adım Yapılacaklar (3.5 Hafta)

### Hafta 1 — Agent Core

- [ ] Proje dizini yapısını oluştur
- [ ] `docker-compose.yml` yaz, Qdrant + Postgres ayağa kaldır
- [ ] PDF ingestion pipeline (PDF → chunk → embed → Qdrant)
- [ ] LangGraph state (`state.py`) + graph skeleton (`graph.py`)
- [ ] `plan_node`: Groq API, soruyu alt sorgulara böl
- [ ] `search_node`: Qdrant'ta alt sorgularla arama
- [ ] `evaluate_node`: basit placeholder (önce Groq, sonra fine-tune model)
- [ ] `synthesize_node`: Groq API, kaynaklı cevap
- [ ] `conditional_edge`: evaluate kararına göre yönlendir
- [ ] 10 test sorusuyla çalıştır, debug

**Kontroller:** Agent soruyu alt sorgulara bölüyor → Qdrant'ta arıyor → yetersizse tekrar arıyor → yeterliyse cevaplıyor. En az %70 soruya doğru cevap + citation.

### Hafta 2 — Fine-Tune Qwen 1.5B

- [ ] Groq API ile 500 evaluate örneği üret (`generate_dataset.py`)
- [ ] Veri setini JSONL formatına çevir, `dataset.jsonl`
- [ ] İlk 50 örneği manuel kontrol et, hataları düzelt
- [ ] `finetune.ipynb` notebook'unu hazırla (Unsloth + QLoRA)
- [ ] Colab'da T4 GPU ile eğit (45-60 dk)
- [ ] Merge LoRA, GGUF export
- [ ] GGUF'u indir, Ollama'ya import et
- [ ] 20 test case ile manuel değerlendir
- [ ] Fine-tuned modeli agent'daki `evaluate_node`'a bağla
- [ ] Eski placeholder ile karşılaştır (Groq vs FT Qwen)

**Kontroller:** Fine-tuned model YETERLI/YETERSIZ kararını Groq'tan daha hızlı ve tutarlı veriyor.

### Hafta 3 — UI + Docker + Deploy

- [ ] FastAPI endpoint'ler: `POST /ingest`, `POST /ask` (SSE streaming)
- [ ] Next.js projesi oluştur (`create-next-app`)
- [ ] `assistant-ui` chat component'i entegre et
- [ ] PDF upload sayfası
- [ ] Citation gösterme component'i
- [ ] Docker Compose test (5 servis: backend, frontend, qdrant, postgres, ollama, langfuse)
- [ ] Fly.io backend deploy (fly.toml)
- [ ] Vercel frontend deploy
- [ ] LangFuse entegrasyonu (trace ok)
- [ ] GitHub Actions CI/CD pipeline

**Kontroller:** Canlı URL'de soru sorulabiliyor, cevap stream ediliyor, citation gösteriliyor.

### Hafta 3.5 — Show-Off Paketi

- [ ] README.md (mimari diyagram, özellikler, kurulum, ekran görüntüleri)
- [ ] Loom demo video (3-5 dk, İngilizce)
- [ ] Blog yazısı: Medium (İngilizce) + Dev.to
- [ ] LinkedIn post: demo GIF + link + tech stack
- [ ] GitHub release v1.0.0

**Kontroller:** README okuyan biri repo'yu clone'layıp çalıştırabiliyor.

---

## 11. Öğrenme Hedefleri

| Konu | Hangi Aşamada |
|---|---|
| **LangGraph** — state, node, edge, conditional edge, cycle, checkpoint | Hafta 1 |
| **Agentic pattern** — plan → execute → evaluate → retry | Hafta 1 |
| **RAG** — chunking (Türkçe), embedding, retrieval, citation | Hafta 1 |
| **LLM routing** — büyük model plan/synthesize, küçük model evaluate | Hafta 1-2 |
| **Fine-tune** — QLoRA, Unsloth, sentetik veri, merge, quantization, GGUF, Ollama | Hafta 2 |
| **Streaming** — SSE, token-by-token rendering | Hafta 3 |
| **Docker** — docker-compose, multi-service, volumes, healthcheck | Hafta 3 |
| **Deploy** — Fly.io, Vercel, CI/CD, env management | Hafta 3 |
| **Observability** — LangFuse, tracing, evaluation | Hafta 3 |
| **Evaluation** — RAGAS, LLM-as-judge, human eval | Hafta 1-2 |

---

## 12. Riskler & Yedek Plan

| Risk | Olasılık | Yedek Plan |
|---|---|---|
| Colab T4 GPU zaman aşımı veya yetmez | Orta | RunPod ($0.44/saat, ~$1 toplam) |
| Ollama Fly.io'da çalışmaz | Düşük | Hugging Face Inference API free tier (T4 yeterli) |
| Groq rate limit | Düşük | OpenAI gpt-4o-mini fallback (ucuz, $0.15/1M token) |
| Fly.io free tier RAM yetmez | Orta | Streamlit Cloud + ngrok ile backend |
| Qdrant Cloud 1GB yetmez | Düşük | pgvector + pgvector-python |
| Veri seti kalitesi kötü | Orta | İlk 50 örnek manuel düzelt, sonra geri kalanı filtrele |
| İş Kanunu PDF'i kötü taranmış | Düşük | 4857 sayılı kanun metnini manuel kopyala (zaten digital PDF) |

---

## 13. LinkedIn Show-Off Paketi

### LinkedIn Post (İngilizce, Türkçe de olur)

```
🚀 Built an Agentic Research System for Turkish Labor Law

Fine-tuned my own Qwen 1.5B model to evaluate retrieval quality in Turkish legal text. The agent plans, searches, and retries until it finds sufficient evidence — then answers with citations.

Stack: LangGraph · FastAPI · Next.js · Qdrant · Docker · Unsloth · Groq

🔗 Live demo: [URL]
📂 GitHub: [URL]
✍️ Blog: [URL]

#LangGraph #LLM #FineTuning #Docker #AIEngineering #TurkishNLP
```

### Demo Video (Loom, 3-5 dk)

1. (0:30) PDF upload → chunk → embed
2. (1:00) Basit soru: "Kıdem tazminatına nasıl hak kazanılır?" → cevap + citation
3. (2:00) Karmaşık soru: "Hangi durumlarda işveren haklı fesih yapabilir ve işçi hangi haklara sahip?" → agent plan yapar, 3 retry döngüsü, cevap
4. (3:00) LangFuse dashboard → latency, token, cost
5. (4:00) Docker compose ile lokal çalıştırma

### README.md

- [x] Mimari diyagram (Excalidraw veya draw.io)
- [x] Özellik listesi
- [x] Kurulum (`docker compose up`)
- [x] Tech stack
- [x] Demo video linki
- [x] CI badge
- [x] GitHub Star + Fork button

---

## 14. Mülakatta Cevaplara Dönüşmesi

| Soru | Cevap |
|---|---|
| LangGraph kullandın mı? | Evet. State machine, conditional edge, retry cycle ile 4-node agent kurdum. |
| Fine-tuning deneyimin? | Qwen 1.5B'yi QLoRA ile Türkçe hukuk retrieval kalite evaluator'e fine-tune ettim. Unsloth + Colab, 500 örnek, 45 dk. |
| Production'a deploy ettin mi? | Docker compose 5 servis, Fly.io backend, Vercel frontend, GitHub Actions CI/CD. |
| Streaming nasıl yaptın? | FastAPI SSE + Next.js token-by-token render. |
| RAG nasıl kurdun? | Türkçe chunking (cümle bazlı), bge-m3 embedding, Qdrant hybrid search, citation'lı cevap. |
| Maliyet optimizasyonu? | Büyük LLM (Groq) sadece plan + synthesize'de, küçük fine-tune model evaluate'da. Toplam $0. |
| Domain-specific proje? | Türk İş Kanunu, Türkçe hukuk metinlerinde retrieval kalitesi özelinde fine-tune. |
| Observability? | LangFuse self-host, her LLM call'u trace ediyorum: latency, token, cost. |

---

**Plan bitmiştir. Başlamak için onay verdiğinde ilk adım: `docker-compose.yml` + `backend/` yapısını oluşturmak.**
