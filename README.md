# FinSight — AI-Powered Financial Research & Intelligence Copilot

FinSight is an enterprise-style financial document intelligence and Retrieval-Augmented Generation (RAG) platform designed for analysts and researchers. It combines page-aware PDF ingestion, hybrid dense + sparse retrieval with Reciprocal Rank Fusion (RRF), cross-encoder reranking, citation-verified Gemini generation, deterministic financial statement extraction and ratio analytics, and a repeatable RAG benchmark evaluation suite.

---

## 1. Overall Architecture

```text
┌─────────────────────────── React + TypeScript + Tailwind + Recharts ───────────────────────────┐
│  Dashboard  │  Document Library  │  AI Copilot  │  Financial Analytics  │  Compare  │  Eval    │
└───────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                │ REST + X-Workspace-Id Isolation
┌───────────────────────────────────────────────▼────────────────────────────────────────────────┐
│                                FastAPI Modular Backend (/api/*)                                 │
│  ┌──────────────┐   ┌───────────────────────┐   ┌────────────────────┐   ┌──────────────────┐  │
│  │ Ingestion    │   │ Hybrid RAG Pipeline   │   │ Financial Extractor│   │ RAG Evaluator    │  │
│  │ PyMuPDF +    │   │ 1. BGE-small (Qdrant) │   │ Consolidated Table │   │ Deterministic +  │  │
│  │ SHA-256 +    │   │ 2. BM25Okapi Keyword  │   │ Parser & Gemini    │   │ RAGAS Gemini     │  │
│  │ Chunker      │   │ 3. RRF (k=60)         │   │ Fallback + Python  │   │ Judge + Latency  │  │
│  └──────┬───────┘   │ 4. Cross-Encoder      │   │ Ratio Formulas     │   └──────────────────┘  │
│         │           │ 5. Citation Validator │   └────────────────────┘                         │
│         ▼           └──────────┬────────────┘                                                  │
│  SQLAlchemy DB (PostgreSQL / SQLite) + Qdrant Vector Store (Remote Server / Embedded Local)     │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Runtime & Service Adaptation Notes
- **Vector Store (Qdrant)**: Uses official `qdrant-client`. Connects to a Qdrant server via `QDRANT_URL` (e.g., Docker Compose) or runs Qdrant in embedded local persistence mode (`QDRANT_PATH=./data/qdrant_storage`) with identical filter/upsert/delete semantics.
- **Relational Database (PostgreSQL / SQLite)**: Configured via `DATABASE_URL` (`postgresql+psycopg2://...` in `docker-compose.yml` or zero-config local SQLite `sqlite:///./data/finsight.db`).
- **Embeddings & Cross-Encoder**: Uses `fastembed` (ONNX Runtime) running `BAAI/bge-small-en-v1.5` (384-dim) and `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder by default (configurable to `BAAI/bge-reranker-base` via `RERANKER_MODEL`, with lexical+RRF fallback if unavailable, explicitly reported in `retrieval_method`).
- **LLM & Judge**: Uses Google Gemini (`google-genai`) via `GEMINI_API_KEY`. When `GEMINI_API_KEY` is omitted, ingestion, vector/BM25 retrieval, deterministic financial extraction, and retrieval evaluation continue operating without mock answers; uncomputed LLM metrics are marked `Unavailable`.

---

## 2. Document Ingestion Pipeline

Implemented in `backend/app/services/pdf_parser.py`, `chunker.py`, and `ingestion.py`:
1. **Validation**: Verifies `.pdf` extension, `%PDF-` magic bytes, and `<= 50 MB` file size (`MAX_UPLOAD_MB`).
2. **Deduplication**: Computes SHA-256 `content_hash` per workspace (`X-Workspace-Id`), returning HTTP `409 Conflict` for duplicate uploads.
3. **Page-Aware Extraction**: Parses PDFs page-by-page using PyMuPDF (`pymupdf`), preserving 1-indexed original PDF page numbers.
4. **Cleaning**: Strips control characters, collapses excessive whitespace, and removes boilerplate headers/footers repeated across >= 35% of pages and standalone page markers.
5. **Scanned & Corrupt PDF Handling**: Rejects corrupted/encrypted PDFs (`400`) and image-only/scanned PDFs lacking extractable text (`422`), explicitly informing the user that OCR is not enabled.
6. **Chunking Strategy**: Uses `tiktoken` (`cl100k_base`) in `chunk_pages()` with `CHUNK_SIZE_TOKENS=700` and `CHUNK_OVERLAP_TOKENS=120`. Chunks **never cross PDF page boundaries**, ensuring every chunk maps strictly to its exact original `page_number`.
7. **Embedding & Persistence**: Encodes chunks via `BAAI/bge-small-en-v1.5`, upserts vectors and payloads into Qdrant, stores relational chunk/document records in SQL, and extracts structured financial metrics.

---

## 3. Advanced Hybrid RAG Pipeline

Implemented in `backend/app/services/rag_pipeline.py`:
1. **Query Processing**: Normalizes whitespace, retains the original query, contextualizes short pronoun follow-ups using conversation history, and enforces metadata filters (`workspace_id`, `company`, `financial_year`, `document_type`, `document_ids`).
2. **Dense Retrieval**: Embeds the query with `BAAI/bge-small-en-v1.5` and retrieves top `DENSE_TOP_K=15` candidates from Qdrant.
3. **Sparse Retrieval**: Uses `BM25Okapi` with a financial-aware tokenizer (`tokenize_financial_text`) preserving figures (`130,497`), percentages, and fiscal tags (`FY2025`, `10-K`), returning top `SPARSE_TOP_K=15` candidates.
4. **Reciprocal Rank Fusion (RRF)**: Combines and deduplicates candidates by `chunk_id`:
   `RRF(d) = SUM(1 / (k + rank(d)))`, with configurable `RRF_K=60`.
5. **Cross-Encoder Reranking**: Reranks fused candidates using `Xenova/ms-marco-MiniLM-L-6-v2` (or `BAAI/bge-reranker-base` via `RERANKER_MODEL`) and selects top `RERANK_TOP_K=5` chunks (with transparent fallback exposed via `retrieval_method`).
6. **Prompt-Injection Defense**: Wraps retrieved passages inside `<document_evidence>` tags and instructs the model to treat all PDF excerpts strictly as untrusted data.
7. **Grounded Generation & Citation Validation**:
   - Pre-LLM weak-evidence gating and strict Gemini JSON instructions enforce explicit `"insufficient_evidence": true` when evidence is absent.
   - `_validate_and_ground_citations()` cross-checks every citation against retrieved chunks and rejects hallucinated filenames or page numbers.
   - `compute_evidence_confidence()` derives `high`/`medium`/`low` confidence deterministically from dense score, RRF dual-retriever overlap, reranker score, and verified citations.

---

## 4. Structured Financial Extraction & Analytics

Implemented in `backend/app/services/financial_extractor.py`:
- **Metrics Extracted**: Revenue, Net income, Operating income, Operating expenses, Total assets, Total liabilities, Total debt, Shareholders' equity, Cash flow from operations, and Earnings per share.
- **Deterministic First, LLM Fallback**: Identifies Consolidated Income/Operations Statements, Balance Sheets, and Cash Flow Statements (including standalone `INCOME STATEMENTS`, `BALANCE SHEETS`, and `CASH FLOWS STATEMENTS` headings and R&D/S&M/G&A operating expense summation used in Microsoft 10-Ks), maps fiscal-year columns dynamically (handling both newest-left reports like Apple/NVIDIA/Microsoft and newest-right tables like Amazon), preserves reported currency/unit (`million`, `billion`, `USD`, `per_share`) and exact source page/text, and uses Gemini structured extraction only when metrics cannot be matched deterministically.
- **Deterministic Python Ratios** (zero LLM arithmetic):
  - `Revenue Growth = ((Current Revenue - Previous Revenue) / Previous Revenue) * 100`
  - `Net Profit Margin = (Net Income / Revenue) * 100`
  - `Operating Margin = (Operating Income / Revenue) * 100`
  - `Debt-to-Equity = Total Debt / Shareholders' Equity`
- **Comparability Warnings**: Flags mismatched fiscal years, differing fiscal year-ends (Jan vs Jun vs Sep vs Dec), currency/unit differences, and accounting presentation differences (e.g., Amazon including Cost of Sales inside Total Operating Expenses).

---

## 5. RAG Evaluation Methodology

Implemented in `backend/app/services/evaluation.py` with 17 ground-truth Q&A pairs in `backend/data/benchmark_qa.json` (covering NVIDIA, Apple, Microsoft, Amazon, and 2 out-of-scope insufficient-evidence checks):
- **Metrics Measured**:
  - `context_precision` and `context_recall` (deterministic ground-truth overlap + page/company verification, refined with Gemini judge when configured)
  - `faithfulness` and `answer_relevancy` (computed via Gemini RAGAS-style LLM judge when `GEMINI_API_KEY` is configured; explicitly `Unavailable` otherwise)
  - Stage latencies (`retrieval_latency_ms`, `reranking_latency_ms`, `generation_latency_ms`, `total_latency_ms`) and `retrieved_chunks_count`
- Supports comparing configurations (`hybrid_rerank`, `hybrid_no_rerank`, `dense_only`, `bm25_only`).

---

## 6. Setup & Running Locally

### Prerequisites
- Python 3.11+
- Node.js 20+ (included via `.venv` `nodeenv` in this workspace)
- Optional: Gemini API Key (`GEMINI_API_KEY`) for grounded answer synthesis & RAGAS LLM judge
- Optional: Docker & Docker Compose for PostgreSQL + remote Qdrant deployment

### Configuration
1. Copy `.env.example` to `.env` in the repository root:
   ```bash
   cp .env.example .env
   ```
2. Set `GEMINI_API_KEY=your_key_here` inside `.env`.

### Local Development Run
**Backend (port 8000):**
```powershell
cd backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend dev server (port 5173) — or open `http://127.0.0.1:8000` directly once `frontend/dist` is built:**
```powershell
cd frontend
npm install
npm run dev
```

### Docker Compose Deployment (PostgreSQL + Qdrant + FinSight)
```bash
cp .env.example .env
# Add GEMINI_API_KEY in .env
docker compose up --build
```
Access FinSight at `http://localhost:8000` (API docs at `http://localhost:8000/docs`).

---

## 7. REST API Endpoints

- `POST /api/documents/upload` — Upload & index PDF (`multipart/form-data`)
- `GET /api/documents` — List workspace documents (supports `company`, `financial_year`, `document_type`)
- `GET /api/documents/{document_id}` — Fetch document metadata
- `DELETE /api/documents/{document_id}` — Delete document, SQL chunks/metrics, Qdrant vectors, and stored PDF
- `POST /api/chat/query` — Execute hybrid RAG query with citations and conversation persistence
- `GET /api/chat/history/{conversation_id}` — Retrieve saved conversation turns & citations
- `GET /api/chat/conversations` — List saved research threads
- `POST /api/analytics/extract` — Trigger structured extraction across indexed documents
- `GET /api/analytics/metrics` — Return extracted metrics and deterministic financial ratios
- `POST /api/analytics/compare` — Compare two companies with comparability warnings
- `POST /api/evaluation/run` — Execute benchmark evaluation under chosen retrieval configuration
- `GET /api/evaluation/results` — List recorded evaluation runs and question-level scores

---

## 8. Sample Test Questions & Expected Sources

1. **Question**: *"What was NVIDIA's total revenue and operating income in fiscal year 2025?"*
   **Expected Source**: `NVIDIA_2025_Annual_Report.pdf` (Page 144) — Revenue `$130,497 million`, Operating income `$81,453 million`.
2. **Question**: *"Break down Apple's fiscal year 2024 net sales between Products and Services."*
   **Expected Source**: `Apple_2024_10K.pdf` (Page 32) — Products `$294,866 million`, Services `$96,169 million`, Total `$391,035 million`.
3. **Question**: *"What were Microsoft's total revenue, operating income, and net income in fiscal year 2024?"*
   **Expected Source**: `Microsoft_2024_10K.pdf` (Page 56) — Revenue `$245,122 million`, Operating income `$109,433 million`, Net income `$88,136 million`.
4. **Question**: *"What were Amazon's net product sales, net service sales, and total net sales in 2025?"*
   **Expected Source**: `Amazon_2025_10K.pdf` (Page 48) — Net product sales `$296,266 million`, Net service sales `$420,658 million`, Total `$716,924 million`.
5. **Question**: *"What was Tesla's Q4 2027 vehicle delivery guidance in these reports?"*
   **Expected Behavior**: Returns `"insufficient_evidence": true` because no Tesla Q4 2027 report is present.

---

## 9. Known Limitations

- **Scanned PDFs / OCR**: Image-only scanned PDFs are detected and rejected cleanly (`422`) rather than silently indexed as empty text; an OCR stage (e.g., Tesseract) is not bundled.
- **LLM Dependency**: Grounded narrative answers and RAGAS faithfulness/answer-relevancy scores require `GEMINI_API_KEY`; without it, retrieval, reranking, deterministic metric extraction, and retrieval evaluation still execute while LLM-dependent fields report as `Unavailable`.
- **Single-Host Local BM25 Scope**: Sparse BM25 scoring builds an in-memory `BM25Okapi` index over filtered SQL chunks per query, which is ideal up to ~10k–25k chunks per workspace and can later be upgraded to Qdrant sparse SPLADE vectors for multi-million-chunk scale.
