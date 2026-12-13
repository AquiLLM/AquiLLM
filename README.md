# AquiLLM


![AquiLLM Logo](aquillm/aquillm/static/images/aquila.svg)

[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-5.1-green.svg)](https://www.djangoproject.com/)
[![React](https://img.shields.io/badge/React-Frontend-61DAFB.svg)](https://reactjs.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)](https://www.docker.com/)
[![License: GPL v2](https://img.shields.io/badge/License-GPL_v2-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)


**AquiLLM is an open-source open-weight RAG (Retrieval-Augmented Generation) application designed specifically for researchers and research groups.**  It helps users manage, search, and interact with research documents through a natural-language interface to their data, supporting literature review, onboarding, collaboration, and knowledge discovery workflows. Users can upload and organize documents into collections across a variety of file formats. AquiLLM is designed for local or pseudo-local deployment, giving research groups greater control over their data, models, and infrastructure.

More info can be found at [https://aquillm.org](https://aquillm.org). For a brief video tutorial using MRI data, visit [youtube](https://www.youtube.com/watch?v=7B3V2a0Xzaw).
See also our paper ["AquiLLM: a RAG Tool for Capturing Tacit Knowledge in Research Groups"](https://arxiv.org/abs/2508.05648) by Chandler Campbell, Bernie Boscoe, and Tuan Do. If you use AquiLLM, please see [Citing AquiLLM](#citing-aquillm).

<!-- ![AquiLLM Screenshot](path/to/screenshot.gif) -->

## Key Features

*   **Versatile Document Ingestion**: Upload PDFs, fetch arXiv papers by ID, import VTT transcripts, scrape webpages, process handwritten notes (with OCR), and ingest mixed-format file batches through one unified upload flow.
*   **Intelligent Organization**: Group documents into logical `Collections` for focused research projects.
*   **AI-Powered Chat**: Engage in context-aware conversations with your documents, ask follow-up questions, and get answers with source references.

### Unified Upload Format Support

The unified upload endpoint supports:

* Documents: `pdf`, `doc`, `docx`, `odt`, `rtf`, `txt`, `md`, `html`, `htm`, `epub`
* Spreadsheets/tabular: `csv`, `tsv`, `xls`, `xlsx`, `ods`
* Presentations: `ppt`, `pptx`, `odp`
* Structured: `json`, `jsonl`, `xml`, `yaml`, `yml`
* Captions/transcripts: `vtt`, `srt`
* Images (OCR): `png`, `jpg`, `jpeg`, `tif`, `tiff`, `bmp`, `webp`, `heic`, `heif`
* Audio/video transcription: `mp3`, `wav`, `m4a`, `aac`, `flac`, `ogg`, `opus`, `mp4`, `mov`, `m4v`, `webm`, `mkv`, `avi`, `mpeg`, `mpg`
* Archives: `zip` (supported files inside are expanded and ingested)

## Using AquiLLM

### Uploading Documents

1. **Add a Collection First**
   - Click on "Collections" in the navigation menu
   - Click the "New Collection" button
   - Enter a name for your collection

2. **Upload Documents**
   - Go to the collection you created
   - Choose the document type you want to upload using the buttons, the buttons are as follows, in order from left to right:
     - PDF: Upload PDF files
     - ArXiv Paper: Enter an arXiv ID to import
     - VTT File: Upload VTT transcript files
     - Webpage: Enter the URL of a site
     - Handwritten Notes: Upload images of handwritten notes, select the Convert to LaTeX box if they contain formulas
     - All documents will appear in your collection, if they don't show up automatically, refresh the page
   - The documents will be ingested in the background. The ingestion monitor will show its progress. Images that are part of the document will be ingested into a subcollection. Support for image search is very experimental.

3. **View Your Documents**
   - If you leave your collection page, do the following
   - Select Collections button from the sidebar and choose which collection you want to view
   - Click on any document to view its contents

### Chatting With Your Documents

1. **Start a New Conversation**
   - From the sidebar, click "New Conversation"
   - Select which collections to include in your search context

2. **Using the Chat**
   - Type your questions about the documents in natural language
   - The AI will search your documents and provide answers with references
   - You can follow up with additional questions
   - The AI may quote specific parts of your documents as references

3. **Managing Conversations**
   - All conversations are saved automatically
   - Access past conversations from the "Your Conversations" menu in the sidebar
   - Each conversation maintains its collection context

## Tech Stack

*   **Backend**: Python, Django
*   **Frontend**: React
*   **Database**: PostgreSQL
*   **Vector Store**: pgvector (PostgreSQL extension)
*   **LLM Integration**: Local LLMs, Claude, OpenAI, Gemini as desired
*   **Asynchronous Tasks**: Celery, Redis, Django Channels

*   **Optional RAG / cost controls**: Django cacheâ€“backed retrieval TTL caches (`RAG_CACHE_*`), cross-provider prompt preflight trimming (`TOKEN_EFFICIENCY_*`), optional LM-Lingua2 compression (`LM_LINGUA2_*`), and optional vLLM LMCache wiring (`LMCACHE_*`). See `.env.example` and `docs/roadmap/plans/active/2026-03-23-caching-rag-token-efficiency-rollout-notes.md` for rollout and rollback.

### Direct RAG (backend-driven retrieval)

When `RAG_DIRECT_ENABLED=1`, AquiLLM bypasses the LLM tool-selection round trip for obvious document questions. The pipeline runs retrieval deterministically before the model sees the turn, packages evidence with per-doc caps and token budgets, and hands a post-tool conversation to the synthesis step. Failures fail open: any exception falls back to the normal agentic tool loop.

Key env vars:

| Variable | Default | Description |
|---|---|---|
| `RAG_DIRECT_ENABLED` | `1` in Compose | Enable bounded backend-driven retrieval; set `0` explicitly to opt out. Standalone Python defaults to `0`. |
| `RAG_DIRECT_TOP_K` | `10` | Chunks retrieved per turn |
| `RAG_EVIDENCE_TOKEN_BUDGET` | `3500` | Max tokens of evidence passed to synthesis |
| `RAG_ATTACH_TOOLS_WHEN_COLLECTIONS_SELECTED` | `1` | Auto-attach document tools when collections are selected and intent requires RAG |
| `RAG_TOOL_DEFAULT_TOP_K` | `10` | Default `top_k` injected into `vector_search` calls when the LLM omits it |

Offline eval cases live in `aquillm/apps/chat/evals/rag_cases.yaml`; run `python -m apps.chat.evals.run_rag_eval` from the `aquillm/` directory to execute them without a live LLM or database.

### RAG retrieval defaults and benchmarking

Default `VECTOR_TOP_K`, `TRIGRAM_TOP_K`, `CHUNK_SIZE`, and `CHUNK_OVERLAP` target a balance of latency and recall for typical research corpora. Tune `RAG_CANDIDATE_MULTIPLIER`, `RAG_*_MIN_LIMIT`, and `RAG_TRIGRAM_SIMILARITY_MIN` when you need more aggressive candidate fan-out or stricter trigram filtering. To compare old versus new defaults without code changes, snapshot your current `.env`, restore prior values (for example higher `VECTOR_TOP_K` / `TRIGRAM_TOP_K`), run the same fixed set of chat queries, and compare p95 end-to-end chat latency plus qualitative answer quality. Enable `RAG_CACHE_ENABLED=1` only after you have a shared cache backend so measurements are not dominated by cold embed calls.

*   **Authentication**: django-allauth
*   **Containerization**: Docker, Docker Compose

## Module layout and boundaries

* **`aquillm/apps/*`**: Domain Django apps (models, views, consumers, and Celery tasks owned per app). Prefer importing concrete models and services from `apps.<domain>` rather than the `aquillm.models` compatibility module in new application code.
* **`aquillm/lib/*`**: Shared, provider-style helpers (for example LLM adapters and tool types). Keep this tree free of direct `apps.*` imports; pass Django or ORM behavior in from `apps` callers.
* **`aquillm/lib/tools/*`**: Reusable tool logic without Django (`search` chunk formatting, `documents` ID parsing and payloads, `astronomy` FITS/array operations, `debug` test tools). Chat-specific binding (collections, `TextChunk`, `ConversationFile`, user permissions) lives in **`aquillm/apps/chat/services/tool_wiring/`** (package: `documents.py`, `astronomy.py`, `__init__.py`). New tool code should stay import-clean under `lib/tools/` and wire through that package.
* **React `src/features/*`**: Domain UI lives under `react/src/features/<area>/` (for example `features/chat` for the WebSocket chat shell and composer, `features/collections` for collection view, `features/documents` for the filesystem table, `features/platform_admin` for user management, `features/ingestion` for ingest rows). `react/src/components/*.tsx` may re-export shims for Django template mount points; prefer importing from `features/` in new code.
* **`aquillm/aquillm/models.py`**: Legacy barrel that re-exports models and a few helpers for older call sites. Integration tests under `aquillm/tests/integration/test_architecture_import_boundaries.py` and `scripts/check_import_boundaries.py` discourage new `from aquillm.models import` usage under `apps/` and `lib/`.
* **WebSockets**: `aquillm/asgi.py` wires `apps.chat.routing` and `apps.ingestion.routing` into the Channels URL router (legacy `chat.routing` / `ingest.routing` remain thin re-exports).
* **Structure checks** (also run in CI): `python scripts/check_file_lengths.py` and `python scripts/check_import_boundaries.py`.

## Quick start (development and local use):

This assumes you have Docker and Docker Compose installed.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/AquiLLM/AquiLLM.git
    cd AquiLLM
    ```
2.  **Copy the environment template:**
    ```bash
    cp .env.example .env
    ```
3.  **Edit the .env file with your specific configuration:**
    - Database settings: POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_NAME, POSTGRES_HOST
    - At least one LLM API key (ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY)
    - Set LLM_CHOICE to your preferred provider (`CLAUDE`, `OPENAI`, `GEMINI`, `GEMMA3`, `LLAMA3.2`, `GPT-OSS`, or `QWEN3_30B`). To switch models after initial setup, update LLM_CHOICE in `.env` and do a full restart: `docker compose down && docker compose up` â€” a simple restart may not pick up the change.
    - If using local vLLM-backed choices (`GEMMA3`, `LLAMA3.2`, `GPT-OSS`, `QWEN3_30B`), use `--profile vllm` when starting compose. This profile launches `vllm` (chat/native OCR), `vllm_transcribe` (audio/video transcription), `vllm_embed` (embeddings), and `vllm_rerank` (reranker). The legacy `vllm_ocr` sidecar is available only with `--profile ocr-sidecar`.
    - For image OCR through local vLLM, set `APP_OCR_PROVIDER=qwen` and point `APP_OCR_QWEN_BASE_URL` to `http://vllm:8000/v1`.
    - For audio/video transcription through local vLLM, set `INGEST_TRANSCRIBE_PROVIDER=openai` and `INGEST_TRANSCRIBE_OPENAI_BASE_URL=http://vllm_transcribe:8000/v1`.
    - GGUF note: set model as `repo:filename.gguf` or `repo:selector` (for example `repo:i1-Q4_K_M`). Startup resolves the best matching GGUF file in the repo, downloads it, and launches vLLM with the local file path.
    - For embedding/reranker models like `Qwen/Qwen3-Embedding-4B` and `Qwen/Qwen3-Reranker-4B`, set `MEM0_EMBED_VLLM_TRUST_REMOTE_CODE=1` and `APP_RERANK_VLLM_TRUST_REMOTE_CODE=1`.
    - Optional memory backend:
      - `MEMORY_BACKEND=local` (default): AquiLLM pgvector memory tables
      - `MEMORY_BACKEND=mem0`: Mem0 episodic memory retrieval/write with local fallback
      - OSS setup:
        - `MEM0_QDRANT_HOST=qdrant`
        - `MEM0_LLM_BASE_URL=http://host.docker.internal:8000/v1`
        - `MEM0_EMBED_BASE_URL=http://host.docker.internal:8002/v1`
        - Leave `MEM0_EMBED_DIMS` blank unless you need to force a known dimension

4.  **Build and run using Docker Compose (development):**
    ```bash
    # Default: use hosted LLMs configured in .env (e.g., OpenAI, Claude, Gemini)
    docker compose up -d

    # Local vLLM-backed startup (serial health-gated launch:
    # vllm -> vllm_transcribe -> vllm_embed -> vllm_rerank -> web/worker)
    bash deploy/scripts/start_dev.sh

    # Optional edge/TLS dev startup with nginx:
    # - first cert issue/renewal run: USE_EDGE=1 RUN_CERTBOT=1 bash deploy/scripts/start_dev.sh
    # - normal restarts after cert exists: USE_EDGE=1 bash deploy/scripts/start_dev.sh
    ```

5. **Add a superuser:**
   ```bash
   docker compose exec web ./manage.py addsuperuser
   ```

6.  **Access the application (development):**

    Open your browser to `http://localhost:8080`, then sign in with the superuser account you just created.

7.  **Common dev commands:**

    ```bash
    # View logs for all services
    docker compose logs -f

    # View status of services
    docker compose ps
    ```

8.  **Stop the application (development):**
    ```bash
    docker compose down
    ```

## Local GPU ASR (Nemotron 3.5)

The local GPU/vLLM transcription default is
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/blob/f3d333391852ba876df169dcc9ba902d25b6ab0b/README.md),
pinned at revision `f3d333391852ba876df169dcc9ba902d25b6ab0b` and served as
`nemotron-3.5-asr-streaming-0.6b`. The `no_gpu_dev` Compose configuration is
unchanged: it uses the hosted `whisper-1` service instead of this local model.

AquiLLM keeps the existing OpenAI-compatible contract: uploads go to
`POST /v1/audio/transcriptions`, and the OpenAI SDK result is read through its
`.text` property. This integration is **batch/offline only**, despite
"streaming" in the upstream checkpoint name. It accepts clips of at most 390
seconds and is deliberately restricted to one active sequence with
`--max-num-seqs 1`; it makes no concurrency promise. The checkpoint runs in
FP32 via explicit `dtype float32`, with the vLLM V1 runner
(`VLLM_USE_V2_MODEL_RUNNER=0`) and eager execution (`--enforce-eager`).
Translations, diarization, word timestamps, verbose responses, and realtime
WebSockets are outside this release.

Leave `INGEST_TRANSCRIBE_LANGUAGE` blank or unset for automatic language
detection. An explicit locale such as `INGEST_TRANSCRIBE_LANGUAGE=en-US` is an
opt-in hint. Language coverage and quality vary by locale and acoustic domain;
review the pinned model card before relying on a locale in production.
Adaptation-ready locales are disabled unless the operator explicitly sets
`NEMOTRON_ASR_ALLOW_ADAPTATION_LANGUAGES=1`.

The downloaded model weights use
[OpenMDW 1.1](https://openmdw.ai/license/1-1/), which is distinct from the
AquiLLM source license. AquiLLM downloads the pinned weights at deployment time
and does not redistribute them.

Build, start, and inspect only the transcription service from the repository
root:

```bash
docker compose --env-file .env -f deploy/compose/base.yml --profile vllm build vllm_transcribe
docker compose --env-file .env -f deploy/compose/base.yml --profile vllm up -d --no-deps --wait --wait-timeout 900 vllm_transcribe

# Health from inside the container, where vLLM listens on port 8000.
docker compose --env-file .env -f deploy/compose/base.yml --profile vllm exec -T vllm_transcribe curl -fsS http://localhost:8000/health

# Model discovery and a host-side fixture transcription.
curl -fsS http://127.0.0.1:8005/v1/models
curl -fsS http://127.0.0.1:8005/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming-0.6b \
  -F file=@tests/fixtures/audio/librispeech_1272-128104-0000.flac
```

The base Compose file publishes host port 8005. The development overlay does
not publish host port 8005; use the in-container health check or the Compose
network from another service there.

`TRANSCRIBE_VLLM_GPU_MEMORY_UTILIZATION=0.20` is an initial vLLM allocation,
not a whole-service memory measurement. Actual GPU memory also includes
features, activations, and runtime overhead. Size the complete inference
profile on the target GPU before production use.

### Whisper rollback

The rollback configuration reuses the same transcription image and endpoint;
verify it on the target GPU after recreating the service. Replace the active
Nemotron values in `.env` with this complete block; do not merely uncomment a
second set of duplicate keys:

```dotenv
TRANSCRIBE_VLLM_MODEL=openai/whisper-large-v3-turbo
TRANSCRIBE_VLLM_REVISION=
TRANSCRIBE_VLLM_SERVED_MODEL_NAME=whisper-large-v3-turbo
TRANSCRIBE_VLLM_TOKENIZER=openai/whisper-large-v3-turbo
TRANSCRIBE_VLLM_TENSOR_PARALLEL_SIZE=1
TRANSCRIBE_VLLM_GPU_MEMORY_UTILIZATION=0.08
TRANSCRIBE_VLLM_MAX_MODEL_LEN=448
TRANSCRIBE_VLLM_DTYPE=float16
TRANSCRIBE_VLLM_ALLOW_LONG_MAX_MODEL_LEN=0
TRANSCRIBE_VLLM_TRUST_REMOTE_CODE=1
TRANSCRIBE_VLLM_EXTRA_ARGS="--max-num-seqs 1 --max-num-batched-tokens 1500 --limit-mm-per-prompt '{\"audio\":{\"count\":1,\"length\":30}}'"
INGEST_TRANSCRIBE_MODEL=whisper-large-v3-turbo
```

Keep the decoder model length at 448, but do not lower the batch-token limit
below 1,500: vLLM 0.21 accounts a 30-second Whisper audio item as 1,500 encoder
tokens. This rollback deliberately uses plain FP16 weights. vLLM 0.21 routes
this unquantized checkpoint through its incompatible 4-bit fused-QKV path even
when bitsandbytes loader extras request 8-bit.

Apply the environment change by recreating the transcription process without
rebuilding, then recreate the application processes so they receive the new
served model name:

```bash
docker compose --env-file .env -f deploy/compose/base.yml --profile vllm up -d --no-deps --force-recreate vllm_transcribe
docker compose --env-file .env -f deploy/compose/base.yml --profile vllm up -d --no-deps --force-recreate web worker
```

This is an operational rollback, not automatic fallback and not a second
resident model. Only one ASR configuration is intended to be active at a time.

## Updating (development)

Pull the latest changes and rebuild. Migrations run automatically on startup.

```bash
git pull origin main
docker compose down
docker compose up --build -d

# Or, if you are using local vLLM-backed models:
bash deploy/scripts/start_dev.sh
```

## Updating (production)

```bash
git pull origin main
docker compose -f deploy/compose/production.yml down
docker compose -f deploy/compose/production.yml up --build -d

# Or, if you are using local vLLM-backed models in production:
docker compose -f deploy/compose/production.yml --profile vllm up --build -d
```

If vLLM is running but individual services need to be force-recreated (for example, after changing model configuration):

```bash
docker compose -f deploy/compose/production.yml --profile vllm up -d --force-recreate vllm vllm_transcribe vllm_embed vllm_rerank

# Recreate only the main chat/native-OCR service:
docker compose -f deploy/compose/production.yml --profile vllm up -d --force-recreate vllm
```

## Small-scale deployment:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/AquiLLM/AquiLLM.git
    cd AquiLLM
    ```
2.  **Copy the environment template:**
    ```bash
    cp .env.example .env
    ```
3.  **Edit the .env file with your specific configuration:**
    - Database settings: POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_NAME, POSTGRES_HOST
    - At least one LLM API key (ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY)
    - Set LLM_CHOICE to your preferred provider (`CLAUDE`, `OPENAI`, `GEMINI`, `GEMMA3`, `LLAMA3.2`, `GPT-OSS`, or `QWEN3_30B`). To switch models after initial setup, update LLM_CHOICE in `.env` and do a full restart: `docker compose down && docker compose -f deploy/compose/production.yml up` â€” a simple restart may not pick up the change.
    - If using local vLLM-backed choices (`GEMMA3`, `LLAMA3.2`, `GPT-OSS`, `QWEN3_30B`), use `--profile vllm` when starting compose. This profile launches `vllm` (chat/native OCR), `vllm_transcribe` (audio/video transcription), `vllm_embed` (embeddings), and `vllm_rerank` (reranker). The legacy `vllm_ocr` sidecar is available only with `--profile ocr-sidecar`.
    - GGUF note: set model as `repo:filename.gguf` or `repo:selector` (for example `repo:i1-Q4_K_M`). Startup resolves the best matching GGUF file in the repo, downloads it, and launches vLLM with the local file path.
    - For embedding/reranker models like `Qwen/Qwen3-Embedding-4B` and `Qwen/Qwen3-Reranker-4B`, set `MEM0_EMBED_VLLM_TRUST_REMOTE_CODE=1` and `APP_RERANK_VLLM_TRUST_REMOTE_CODE=1`.
    - Optional memory backend:
      - `MEMORY_BACKEND=local` (default): AquiLLM pgvector memory tables
      - `MEMORY_BACKEND=mem0`: Mem0 episodic memory retrieval/write with local fallback
      - OSS setup:
        - `MEM0_QDRANT_HOST=qdrant`
        - `MEM0_LLM_BASE_URL=http://host.docker.internal:8000/v1`
        - `MEM0_EMBED_BASE_URL=http://host.docker.internal:8002/v1`
        - Leave `MEM0_EMBED_DIMS` blank unless you need to force a known dimension
    - Optional: Google OAuth credentials (GOOGLE_OAUTH2_CLIENT_ID, GOOGLE_OAUTH2_CLIENT_SECRET)
    - Optional: Email access permissions (ALLOWED_EMAIL_DOMAINS, ALLOWED_EMAIL_ADDRESSES). Required if OAuth is to be used.
    - Set HOST_NAME for your domain or use 'localhost' for development

4.  **Build and run using Docker Compose (HTTPS deployment):**
    ```bash
    # First-time cert issue/renewal (must have port 80 free):
    docker compose -f deploy/compose/production.yml stop nginx
    docker compose -f deploy/compose/production.yml --profile certbot up --build get_certs

    # Default: hosted LLMs (OpenAI, Claude, Gemini, etc.)
    docker compose -f deploy/compose/production.yml up -d

    # Optional: with local vLLM-backed models
    docker compose -f deploy/compose/production.yml --profile vllm up -d
    ```
    `get_certs` now runs only on the explicit `certbot` profile so regular stack restarts do not collide on port 80.

4. **Add a superuser for administration:**
   ```bash
   docker compose -f deploy/compose/production.yml exec web ./manage.py addsuperuser
   ```

## Configuring and deploying Mem0 with vLLM

AquiLLM can use [Mem0](https://github.com/mem0ai/mem0) for **episodic memory**: storing and retrieving past conversation turns so the assistant can refer to them in new chats. You can run Mem0 entirely locally by backing it with vLLM for the LLM and embedding models, and Qdrant (included in the stack) for the vector store.

AquiLLM integrates Mem0 in OSS SDK mode.

This uses AquiLLM's built-in Mem0 SDK integration: no extra Mem0 server, and no `MEM0_API_KEY` required.

**1. Enable Mem0 and use the SDK**

In `.env`:

```bash
MEMORY_BACKEND=mem0
MEM0_QDRANT_HOST=qdrant
MEM0_QDRANT_PORT=6333
MEM0_COLLECTION_NAME=mem0_1024_v1
```

Leave `MEM0_EMBED_DIMS` blank unless you need to force a specific embedding dimension.

**2. Point Mem0 at vLLM for LLM and embeddings**

Use OpenAI-compatible endpoints (vLLM exposes these):

```bash
MEM0_LLM_PROVIDER=openai
MEM0_EMBED_PROVIDER=openai
MEM0_LLM_API_KEY=EMPTY
MEM0_EMBED_API_KEY=EMPTY
```

- **When vLLM runs in the same Docker Compose** (e.g. `docker compose --profile vllm up`):
  - `MEM0_LLM_BASE_URL=http://vllm:8000/v1`
  - `MEM0_EMBED_BASE_URL=http://vllm_embed:8000/v1`
- **When vLLM runs on the host** (e.g. bare metal or another compose):
  - `MEM0_LLM_BASE_URL=http://host.docker.internal:8000/v1`
  - `MEM0_EMBED_BASE_URL=http://host.docker.internal:8002/v1`

Set the model names to match what your vLLM instances serve:

```bash
MEM0_LLM_MODEL=your-chat-model-name
MEM0_EMBED_MODEL=Qwen/Qwen3-Embedding-4B
```

For embedding models that need it (e.g. Qwen3-Embedding-4B), set:

```bash
MEM0_EMBED_VLLM_TRUST_REMOTE_CODE=1
```

**3. Start the stack with vLLM**

Development:

```bash
docker compose --profile vllm up -d
```

Production:

```bash
docker compose -f deploy/compose/production.yml --profile vllm up -d
```

The `vllm` profile starts dedicated model services: chat/native OCR (`vllm` on 8000), transcription (`vllm_transcribe` on 8005), embeddings (`vllm_embed` on 8002), and reranker (`vllm_rerank` on 8003). Mem0 uses chat + embed services; Qdrant is already part of the stack.

**4. Optional: dual-write to local DB**

To keep a copy of episodic memories in AquiLLM's local pgvector tables as well:

```bash
MEM0_DUAL_WRITE_LOCAL=1
```

**5. Balanced graph quality defaults**

When optional Mem0 graph mode is enabled, AquiLLM now applies balanced quality gates before facts and graph edges are persisted:

- explicit remember directives are normalized into substantive facts instead of `"User asked to remember ..."` wrapper text
- durable project, tooling, preference, and background facts are kept
- vague remember noise and assistant paraphrase echoes are filtered before Mem0 add
- low-value graph edges such as self loops and generic identity edges are dropped before Memgraph persist

Useful graph relations should still survive, for example `user -> WORKS_ON -> aquillm` or `jack -> USES -> memgraph`.

**6. Relaunch Mem0 (OSS mode)**

In OSS mode, relaunching Mem0 means recreating AquiLLM services that host/use it (`qdrant`, `web`, `worker`).

```bash
./deploy/scripts/relaunch_mem0_oss.sh
```

Optional env vars:

- `AQUILLM_COMPOSE_FILE` - e.g. `deploy/compose/development.yml` or `deploy/compose/production.yml`
- `RELAUNCH_MEM0_MODELS=1` - also recreate `vllm`, `vllm_transcribe`, `vllm_embed`, and `vllm_rerank`

`./deploy/scripts/start_mem0_local.sh` now forwards to this OSS relaunch flow for backward compatibility.

For standard development launches with local vLLM services in serial order, use:

```bash
bash deploy/scripts/start_dev.sh
```

**7. Verify balanced graph-memory behavior**

Run the focused memory suite:

```bash
python -m pytest aquillm/lib/memory/tests -q
```

Then do a simple smoke test with a durable fact such as:

```text
Please remember that AquiLLM uses Qdrant and Memgraph for memory.
```

Inspect Memgraph to confirm useful edges are present and reflexive junk is absent:

```bash
docker compose exec memgraph mgconsole
MATCH (n:Entity)-[r]->(m:Entity)
RETURN n.name, type(r), m.name
LIMIT 20;
```

Healthy runs should also avoid repeated `falling back` or `retrying vector-only` warnings in `web` and `worker` logs.

### Summary: key env vars for Mem0 + vLLM

| Variable | Purpose |
|----------|--------|
| `MEMORY_BACKEND=mem0` | Use Mem0 for episodic memory. |
| `MEMORY_RETRIEVAL_TIMEOUT_SECONDS` | Chat-turn episodic memory lookup budget before generation starts; defaults to 2 seconds and falls back to profile memory only on timeout. |
| `MEM0_LLM_BASE_URL` | OpenAI-compatible URL for chat (e.g. `http://vllm:8000/v1` or `http://host.docker.internal:8000/v1`). |
| `MEM0_EMBED_BASE_URL` | OpenAI-compatible URL for embeddings (e.g. `http://vllm_embed:8000/v1` or `http://host.docker.internal:8002/v1`). |
| `MEM0_LLM_MODEL` / `MEM0_EMBED_MODEL` | Model names as served by vLLM. |
| `MEM0_QDRANT_HOST=qdrant` | Qdrant service name (same stack). |
| `MEM0_EMBED_VLLM_TRUST_REMOTE_CODE=1` | Required for some embedding models (e.g. Qwen3-Embedding-4B). |


### Exporting chat feedback (superusers)

Ratings and free-text feedback on assistant messages are stored on the chat `Message` rows. Superusers can download them as CSV for analysis.

- **UI:** While viewing the Email Whitelist page (`/aquillm/email_whitelist/`), superusers see **Download Feedback CSV** in the **top navigation bar** (next to the account control), aligned with the rest of the header.
- **API:** `GET /api/feedback/ratings.csv` (same permission: Django superuser only; otherwise HTTP 403). If the request sends **`Accept-Encoding: gzip`** (browsers and `curl --compressed` do), the body is **gzip-compressed** with `Content-Encoding: gzip` to keep large exports light on the wire; the payload is still UTF-8 CSV after decompression.
- **Columns (in order):** `date` (ISO 8601 UTC), `user_number` (conversation owner user id), `rating` (1â€“5, or empty if only comments were submitted), `question_number` (1-based count of user prompts in that conversation up to and including the assistant turn), `comments`.
- **Optional query parameters:** `start_date`, `end_date` (inclusive; `YYYY-MM-DD` or parseable datetime), `min_rating` (integer; rows without a numeric rating are excluded when set), `user_number` (filter by conversation owner id).

Example (after saving session cookies to `cookies.txt`):

```bash
curl --compressed -L -b cookies.txt "http://localhost:8000/api/feedback/ratings.csv?start_date=2026-03-01&end_date=2026-03-31" -o feedback_ratings.csv
```

## Tests and hygiene

Backend tests use pytest from the `aquillm/` directory (where `manage.py` lives), with `DJANGO_SETTINGS_MODULE=aquillm.settings`. Set the same environment variables as runtime (at minimum `SECRET_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, and Google OAuth variables if `DJANGO_DEBUG` is off). PostgreSQL must be reachable for tests that use `@pytest.mark.django_db`.

```bash
cd aquillm
python -m pytest aquillm/tests aquillm/apps/chat/tests aquillm/apps/ingestion/tests -q
```

To ensure generated paths such as `node_modules/` are not committed, run `pwsh -ExecutionPolicy Bypass -File scripts/check_hygiene.ps1` from the repository root.

## Citing AquiLLM

If you use AquiLLM in your research, please cite our architecture paper:

```bibtex
@inproceedings{stark2026aquillm,
  title     = {AquiLLM: An Architecture for Supporting Tacit Knowledge Capture in Research Groups},
  author    = {Stark, Jack and Saikrishnan, Srinath and Seenivasan, Vikram and Boscoe, Bernie and Lizarraga, Andrew and Do, Tuan},
  booktitle = {NGEN-AI 2026},
  publisher = {Springer},
  year      = {2026},
  eprint    = {2608.08883},
  archivePrefix = {arXiv}
}
```

Related papers:

```bibtex
@inproceedings{campbell2025aquillm,
  title     = {AquiLLM: a RAG Tool for Capturing Tacit Knowledge in Research Groups},
  author    = {Campbell, Chandler and Boscoe, Bernie and Do, Tuan},
  booktitle = {Proceedings of the US Research Software Engineer Association Conference (US-RSE 2025)},
  year      = {2025},
  eprint    = {2508.05648},
  archivePrefix = {arXiv}
}

@inproceedings{boscoe2026faithfulness,
  title     = {AquiLLM: Evaluating Faithfulness in Open-Weight RAG-LLM Systems for Scientific Research},
  author    = {Boscoe, Bernie and Saikrishnan, Srinath and Seenivasan, Vikram and Stark, Jack and Lizarraga, Andrew and Himes, Morgan and Soriano, Jonathan and Allen, PJ and Do, Tuan},
  booktitle = {Proceedings of the US Research Software Engineer Association Conference (US-RSE 2026)},
  year      = {2026},
  eprint    = {2609.16519},
  archivePrefix = {arXiv}
}
```

GitHub's "Cite this repository" button (from [CITATION.cff](CITATION.cff)) also provides APA and BibTeX formats.

## Contributors

### Project Leads

* Bernie Boscoe (Southern Oregon University)
* Tuan Do (UCLA)

### Current Contributors

* Chandler Campbell (Southern Oregon University)
* Jack Stark (UCLA)
* Jackson Godsey (Southern Oregon University)
* Tee Grant (Southern Oregon University)
* Morgan Himes (UCLA)
* Andrew Lizarraga (UCLA)
* Jacob Nowack (Southern Oregon University)
* Srinath Saikrishnan (UCLA)
* Jonathan Soriano (UCLA)


### Other Contributors
* Skyler Acosta (Southern Oregon University)
* Zhuo Chen (University of Washington)
* Kevin Donlon (Southern Oregon University)
* Elyjah Kiehne (Southern Oregon University)


## Contributing

We welcome contributions! AquiLLM is an open-source project, and we appreciate help from the community.
*   **Using AquiLLM**: Please use AquiLLM to help you with your research. This will help us identify bugs and areas for improvement.
*   **Reporting Bugs**: Please open an issue on GitHub detailing the problem, expected behavior, and steps to reproduce.
*   **Feature Requests**: Open an issue describing the feature and its potential benefits.
*   **Pull Requests**: Send a pull request!
*   **Code style and structure**: Follow [docs/code-style-guide.md](docs/code-style-guide.md) for repository standards and quality gates.



## Conversation history, citations, and optional ASR

Completed conversations are indexed by the existing Celery worker for authorized
history search. `CONVERSATION_INDEX_IDLE_SECONDS` defaults to 60; existing history
can be populated with `python manage.py index_conversations`. Document questions
use the bounded retrieval route enabled by Compose, while explicit history recall
keeps its conversation-search tool route.

Citation previews stream PDFs, render a bounded page window, and expose source
links and extracted figures. Run database migrations before updating the app and
workers together; document chunk tasks retain compatibility with old queued calls.

The standard GPU profile retains Whisper and the production Genesis, embedding,
and reranker memory allocations. [Nemotron ASR](deploy/NEMOTRON_ASR.md) is an
explicit optional Compose override with a separate image and GPU budget. Its CPU
contract tests do not replace validation on the deployment GPU.

The [user documentation source](user-docs/readme.md) covers collections, ingestion,
chat, and citations. See the [nongraph parity audit](docs/backports/2026-09-22-non-graph-parity.md)
for the source revision, retained production fixes, exclusions, and rollout checks.
