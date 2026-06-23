# Agentic İş Kanunu Araştırma Asistanı

> **LangGraph + Fine-Tuned Qwen 1.5B + Docker + Ollama** ile Türk İş Kanunu (4857 sayılı) üzerine agentic RAG sistemi.
> Tamamen **local, sıfır dış API bağımlılığı**.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)]()
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green.svg)]()
[![Ollama](https://img.shields.io/badge/Ollama-Local-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

---

## 🎯 Ne Yapar?

Karmaşık hukuki soruları İş Kanunu üzerinden cevaplayan, **kaynaklı (citation'lı) cevap** üreten bir agent sistemi:

```
Soru: "Kıdem tazminatına nasıl hak kazanılır?"
  ↓
[plan]    → Alt sorgulara böler
[search]  → Qdrant'tan retrieval yapar
[evaluate] → FT Qwen 1.5B yeterliliği değerlendirir (kendi eğittiğimiz model)
[synthesize] → Kaynaklı cevap üretir
  ↓
Cevap: "Kıdem tazminatı, en az 1 yıl çalışma ve haksız fesih koşulunda hak kazanılır (Madde 14, 17). İşveren..."
```

---

## 🏗 Mimari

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
│              │  │  evaluate: qwen-legal-eval (FT 1.5B) │
└──────────────┘  └──────────────────────────────────────┘
                  
Embedding: sentence-transformers bge-m3 (local, CPU)
PostgreSQL: Docker container (LangGraph checkpoint)
Observability: LangFuse (self-host, Docker)
```

---

## 🧠 LLM Routing

| Node | Model | Neden |
|---|---|---|
| `plan` | Ollama **qwen2.5:7b** | Soru parçalama, karmaşık reasoning |
| `search` | Yok (Qdrant) | Vektör arama, LLM değil |
| `evaluate` | Ollama **qwen-legal-eval** (FT Qwen 1.5B) | Binary karar (YETERLI/YETERSIZ), hızlı, **kendi eğittiğimiz** |
| `synthesize` | Ollama **qwen2.5:7b** | Kaynaklı cevap üretimi, dil kalitesi |

**Maliyet optimizasyonu:** Büyük model (7B) sadece plan + synthesize'de. Küçük fine-tuned model (1.5B) evaluate'de — daha hızlı, daha tutarlı.

---

## 🛠 Teknoloji Stack

| Katman | Teknoloji | Free/Lisans |
|---|---|---|
| **Agent** | LangGraph 0.2 + LangChain | MIT |
| **LLM (plan/synth)** | Ollama qwen2.5:7b | Apache 2.0 |
| **LLM (eval, FT)** | Ollama qwen-legal-eval (FT Qwen 1.5B) | Apache 2.0 |
| **Embedding** | sentence-transformers bge-m3 (1024 dim) | Apache 2.0 |
| **Vector DB** | Qdrant (Docker) | Apache 2.0 |
| **Backend** | FastAPI + Uvicorn | MIT |
| **Frontend** | Single HTML + Vanilla JS | - |
| **State DB** | PostgreSQL (Docker) | PostgreSQL |
| **Fine-tune** | Unsloth + QLoRA + Google Colab T4 | MIT |
| **CI/CD** | GitHub Actions | Ücretsiz (public repo) |
| **Deploy** | Fly.io + Vercel | Free tier |

**Toplam altyapı maliyeti: $0**

---

## 📁 Proje Yapısı

```
project_is_kanunu/
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI app
│   │   ├── config.py             # Settings (.env)
│   │   ├── models.py             # Pydantic schemas
│   │   ├── agent/
│   │   │   ├── graph.py          # LangGraph state machine
│   │   │   └── state.py          # ResearchState TypedDict
│   │   ├── nodes/
│   │   │   ├── plan.py           # Ollama qwen2.5:7b
│   │   │   ├── search.py         # Qdrant retrieval
│   │   │   ├── evaluate.py       # FT qwen-legal-eval (text parser + fallback)
│   │   │   └── synthesize.py     # Ollama qwen2.5:7b
│   │   └── ingestion/
│   │       ├── loader.py         # PDF → text
│   │       ├── chunker.py        # Türkçe chunking
│   │       └── embedder.py       # bge-m3 + Qdrant insert
│   ├── static/
│   │   └── index.html            # Chat UI (SSE streaming)
│   ├── scripts/
│   │   ├── ingest.py             # CLI: ingest/benchmark/stats
│   │   ├── generate_dataset.py   # Sentetik veri üretimi (Ollama)
│   │   ├── filter_dataset.py     # Kalite filtresi
│   │   └── test_agent.py         # Agent smoke test
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/                     # (Phase 5 - Vercel deploy)
├── training/
│   ├── finetune_colab.ipynb      # Colab fine-tune notebook
│   ├── qwen-legal-eval.Modelfile # Ollama import
│   ├── legal_qwen2.5-1.5b-instruct.Q4_K_M.gguf  # FT model
│   ├── dataset.jsonl             # Üretilen veri (140 örnek)
│   └── dataset_clean.jsonl       # Filtrelenmiş (58 örnek)
├── data/
│   ├── 1.5.4857.pdf              # İş Kanunu (4857)
│   └── 1.5.4857.doc
├── qdrant/                       # Qdrant native binary
├── docker-compose.yml
├── .env.example
├── plan.md                       # Detaylı plan + değişiklik geçmişi
└── README.md
```

---

## 🚀 Hızlı Başlangıç (Native / Windows)

### 1. Ollama kur + modelleri indir
```bash
# Ollama: https://ollama.com/download
ollama pull qwen2.5:7b
ollama pull qwen2.5:1.5b
```

### 2. Qdrant'ı indir
[Qdrant releases](https://github.com/qdrant/qdrant/releases) → `qdrant-x86_64-pc-windows-msvc.zip` indir, `qdrant/` altına çıkar, çalıştır:
```bash
qdrant\qdrant.exe --config-path qdrant\config.yaml
```

### 3. Fine-tuned modeli import et
`training/legal_qwen2.5-1.5b-instruct.Q4_K_M.gguf` ve `training/qwen-legal-eval.Modelfile` ile:
```bash
cd training
ollama create qwen-legal-eval -f qwen-legal-eval.Modelfile
```

### 4. Python venv kur
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 5. PDF'i Qdrant'a yükle
```bash
cd backend
python -m scripts.ingest ingest ..\data\1.5.4857.pdf
```

### 6. Backend'i başlat
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 7. Tarayıcıdan aç
**http://localhost:8000**

---

## 🚀 Docker ile Hızlı Başlangıç

```bash
# .env oluştur
cp .env.example .env

# Tüm servisleri başlat
docker compose up -d

# PDF ingest (bir kere)
docker compose exec backend python -m scripts.ingest ingest /data/1.5.4857.pdf

# UI
open http://localhost:8000
```

---

## 📊 Fine-Tune Süreci (Phase 3)

**Veri seti:**
- 226 İş Kanunu maddesinden sentetik veri üretildi (Ollama qwen2.5:1.5b ile)
- 140 ham örnek → 58 temiz örnek (filtre sonrası, %50 YETERLI / %50 YETERSIZ)

**Eğitim:**
- Platform: Google Colab T4 GPU
- Yöntem: QLoRA (4-bit quantization + LoRA r=16)
- Veri: 58 örnek × 3 epoch
- Süre: ~45 dakika
- Sonuç: ~1.1 GB GGUF (Q4_K_M quantization)

**Değerlendirme:** FT model retrieval yeterliliğini "YETERLI" / "YETERSIZ" olarak doğru formatta üretiyor. Fallback mekanizması ile over-conservative eğilim kompanse ediliyor.

---

## 🎓 Ne Öğretir?

| Konu | Nerede |
|---|---|
| **LangGraph** — state, node, edge, conditional edge, cycle | `app/agent/graph.py` |
| **Agentic pattern** — plan → execute → evaluate → retry | `app/nodes/*` |
| **RAG** — Türkçe chunking, embedding, retrieval, citation | `app/ingestion/*` |
| **LLM routing** — büyük model plan/synth, küçük model eval | `evaluate.py` + Modelfile |
| **Fine-tune** — QLoRA, Unsloth, sentetik veri, merge, GGUF | `training/finetune_colab.ipynb` |
| **Streaming** — SSE, token-by-token rendering | `app/main.py` + `static/index.html` |
| **Docker** — compose, multi-service, healthcheck | `docker-compose.yml` |
| **CI/CD** — test, lint, deploy | `.github/workflows/` |

---

## 🧪 Test

```bash
# Retrieval testi
cd backend
python -m scripts.test_retrieval

# Agent smoke test (3 sorgu)
python -m scripts.test_agent
```

---

## 📈 Performans

| Metrik | Değer |
|---|---|
| Ingestion süresi (226 chunk) | ~30 saniye (ilk seferde bge-m3 indirilir) |
| Soru başına ortalama süre | 28-45 saniye (3 retry + 7B synth) |
| Citation sayısı (ortalama) | 3-5 madde |
| Toplam RAM kullanımı | ~8 GB (7B + bge-m3 + Qdrant) |
| VRAM kullanımı (Ollama) | 5-6 GB (qwen2.5:7b yüklü) |

---

## 🛣 Yol Haritası

- [x] **Phase 1** — Ingestion pipeline (PDF → Qdrant, 226 chunk)
- [x] **Phase 2** — LangGraph agent (4 node, conditional edge, retry cycle)
- [x] **Phase 3** — Fine-tune Qwen 1.5B (58 örnek, Colab, Ollama)
- [x] **Phase 4** — FastAPI + Frontend (SSE streaming chat UI)
- [ ] **Phase 5** — GitHub public repo + deploy (Fly.io + Vercel)
- [ ] **Phase 6** — LinkedIn post + blog yazısı

---

## 📜 Lisans

MIT

---

## 🙏 Teşekkür

- [Qwen 2.5](https://huggingface.co/Qwen) — base LLM
- [BAAI bge-m3](https://huggingface.co/BAAI/bge-m3) — Türkçe embedding
- [Unsloth](https://github.com/unslothai/unsloth) — fine-tune framework
- [LangGraph](https://github.com/langchain-ai/langgraph) — agent orchestration
- [Qdrant](https://github.com/qdrant/qdrant) — vector database
- [Ollama](https://github.com/ollama/ollama) — local LLM serving
