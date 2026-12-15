# Running AquiLLM

Use the [quick start](../../README.md#quick-start) for a local trial with hosted APIs. The commands below assume Bash, the repository root and a private `.env` based on [.env.example](../../.env.example). Use separate storage and Compose project names for independent installations. Never attach a trial stack to a live database.

## Local inference with vLLM

The [development stack](../../deploy/compose/development.yml) uses separate services for chat and native OCR, transcription, embeddings and reranking. You need a Docker host with NVIDIA GPU support, access to the model weights, and enough GPU memory and disk for all four services. Review the [GPU capacity notes](production-reliability-rollout.md#shared-gpu-capacity) first.

1. Set a private `SECRET_KEY`, database and storage credentials, allowed hosts and trusted origins. Set `KG_TOPOLOGY_GATEWAY_URL=http://knowledge_graph_query_gateway:8092` and generate a separate `KG_TOPOLOGY_GATEWAY_BEARER_TOKEN` as in the quick start. Set `MEM0_QDRANT_DATA_HOST_PATH` to a persistent directory on **your** host. The example path belongs to a specific installation.
2. Set `LLM_CHOICE` to match your chat provider. Match each client’s model name to the name served by its endpoint. Review fallback providers before using sensitive material. A local chat model alone does not keep OCR, transcription, reranking or memory on the same host.
3. Check model revisions, embedding dimensions, tokenizer settings and GPU allocations. Changing embedding models can require a new index even when the dimensions match. Read the [embedding policy](../runbooks/development-embedding-policy.md) and [provenance guide](../runbooks/embedding-provenance.md) before reusing an existing collection.

| Service | Client settings for the Compose network |
| --- | --- |
| Chat and native OCR | `VLLM_BASE_URL=http://vllm:8000/v1`, `APP_OCR_PROVIDER=qwen`, `APP_OCR_QWEN_BASE_URL=http://vllm:8000/v1` |
| Transcription | `INGEST_TRANSCRIBE_PROVIDER=openai`, `INGEST_TRANSCRIBE_OPENAI_BASE_URL=http://vllm_transcribe:8000/v1` |
| Document embeddings | `APP_EMBED_BASE_URL=http://vllm_embed:8000/v1` |
| Reranking | `APP_RERANK_PROVIDER=local`, `APP_RERANK_BASE_URL=http://vllm_rerank:8000/v1` |

The standard GPU profile uses Whisper. [Nemotron ASR](../../deploy/NEMOTRON_ASR.md) has its own image, memory requirements and rollback steps. The legacy OCR service requires the `ocr-sidecar` profile.

For a **new development database** with the example database and user names, provision the roles before the first migration. If you changed the database or user name, adjust the `psql` arguments. The [role script](../../deploy/scripts/dev/provision_projection_roles.sql) creates missing roles without login access. It leaves existing roles unchanged.

```bash
dev() {
  docker compose --env-file .env -f deploy/compose/development.yml "$@"
}

dev up -d --wait db
dev exec -T db psql -U aquillm -d aquillm < deploy/scripts/dev/provision_projection_roles.sql
BUILD=1 bash deploy/scripts/start_dev.sh
dev ps
dev logs -f web worker
```

The [startup script](../../deploy/scripts/start_dev.sh) waits for each model service before starting the application. Check web readiness with `dev exec web curl -fsS http://localhost:8080/ready/` if using the default port. Create an administrator with `dev exec web python manage.py createsuperuser`. For the development HTTPS proxy, configure your domain and certificates and start with `USE_EDGE=1`. Add `RUN_CERTBOT=1` for certificate issuance or renewal. A change to `.env` requires recreating affected services.

## Document retrieval

The web service can run a bounded search before asking the main model to synthesize a response. The settings below describe the example configuration. Check the effective web and worker environments when comparing runs.

| Setting | Purpose |
| --- | --- |
| `RAG_DIRECT_ENABLED=1` | Route eligible document questions through server-managed retrieval. |
| `RAG_DIRECT_TOP_K=10` | Limit selected passages for the direct route. |
| `RAG_EVIDENCE_TOKEN_BUDGET=3500` | Bound the evidence supplied for synthesis. Large passages can reduce the number that fit. |
| `KG_BUILD_ENABLED=0`, `KG_OVERLAY_ENABLED=0` | Control background graph preparation and use during search independently. |
| `RAG_ITERATIVE_RETRIEVAL_ENABLED=0` | Allow bounded follow-up searches when enabled. |
| `RAG_COMPARISON_SYNTHESIS_ENABLED=0` | Opt into the experimental comparison path. |

For graph retrieval, follow the [graph readiness checks](knowledge-graph-development-readiness.md). Verify the background jobs, query services, permissions and current collection artifacts before interpreting an empty graph result.

When comparing changes, hold the corpus, permissions, model, passage limit and token budget fixed. Use [retrieval replay](retrieval-replay.md) to distinguish a missing candidate from a passage lost during selection. Inspect the final cited answer separately. Record latency and any fallback alongside quality results. The [rollout guide](../runbooks/rag-remediation-rollout.md) covers staged activation and rollback.

## Conversation history and memory

The worker indexes completed conversations for authorized history search. `CONVERSATION_INDEX_IDLE_SECONDS` controls the idle interval. To backfill existing conversations, run `dev exec web python manage.py index_conversations`. Explicit history questions use the conversation search tool.

Episodic memory is separate from both history search and the document graph. `MEMORY_BACKEND=local` uses the application’s PostgreSQL store. `MEMORY_BACKEND=mem0` runs the Mem0 SDK in the application and uses Qdrant for vectors. You do not need a separate Mem0 server or hosted Mem0 account.

For Mem0 with the local vLLM stack, set these values in `.env` and set `MEM0_LLM_MODEL` and `MEM0_EMBED_MODEL` to the deployed names.

```dotenv
MEMORY_BACKEND=mem0
MEM0_QDRANT_HOST=qdrant
MEM0_QDRANT_PORT=6333
MEM0_LLM_PROVIDER=openai
MEM0_LLM_BASE_URL=http://vllm:8000/v1
MEM0_EMBED_PROVIDER=openai
MEM0_EMBED_BASE_URL=http://vllm_embed:8000/v1
```

- Set `MEM0_LLM_API_KEY` and `MEM0_EMBED_API_KEY` to match each endpoint. Use `EMPTY` only when the server accepts unauthenticated requests.
- Choose `MEM0_COLLECTION_NAME` and `MEM0_EMBED_DIMS` to match the vector store. For models served outside Compose, use addresses reachable from the web and worker containers.
- `MEM0_DUAL_WRITE_LOCAL=1` keeps a local copy. `MEMORY_RETRIEVAL_TIMEOUT_SECONDS` bounds the time spent retrieving memories during chat.
- The optional `MEM0_GRAPH_ENABLED` setting controls memory relations. For example, a user’s preferred tool may be worth retaining across conversations. Check for duplicate or self-referential relations and inspect worker logs for retries.

After backing up the store, use the [Mem0 relaunch script](../../deploy/scripts/relaunch_mem0_oss.sh) to recreate Qdrant, web and worker services. Set `AQUILLM_COMPOSE_FILE` to the intended stack and `RELAUNCH_MEM0_MODELS=1` only when model services also need to be recreated. Verify that a new memory can be written and recalled.

## Production upgrades and HTTPS

Use [production Compose](../../deploy/compose/production.yml) with the [reliability checklist](production-reliability-rollout.md). Record the running revision, take verified backups and review the [migration and rollback order](../runbooks/rag-remediation-rollout.md) before deploying. Coordinate web, workers and the topology gateway. Verify the deployment’s restricted projection roles before migrations.

- Set `HOST_NAME`, a certificate contact in `WM_EMAIL`, allowed hosts, trusted origins, private credentials and persistent storage. Configure Google OAuth and access lists for your institution.
- **Production requires `MEM0_QDRANT_API_KEY`.** The server and all clients must receive the same secret. Follow the [Qdrant authentication and retention runbook](../runbooks/production-memory-hardening.md) before updating an existing instance.
- The `certbot` profile is explicit. For first issuance or renewal, arrange a maintenance window and free port 80. Restore the proxy after the certificate job, including if the job fails.

```bash
prod() {
  docker compose --env-file .env -f deploy/compose/production.yml "$@"
}

prod config --quiet
prod stop nginx
prod --profile certbot run --build --rm --service-ports get_certs
prod up -d --no-deps nginx
```

For a planned model-only change, `prod --profile vllm up -d --no-deps --force-recreate vllm` recreates the chat and native OCR service. Wait for readiness and verify a cited answer before restoring traffic. Recreate other model services individually to stay within the GPU memory budget.

## Exporting feedback

Superusers can choose **Download Feedback CSV** from the navigation bar on the Email Whitelist page or request `GET /api/feedback/ratings.csv` with an authenticated session. The endpoint sends UTF-8 CSV and supports gzip. Treat exports as sensitive research data.

Columns in order are `date` (UTC), `user_number`, `rating` (1–5 or empty), `question_number` (one-based) and `comments`. Filter with inclusive `start_date` and `end_date`, `min_rating` or `user_number`. A minimum rating excludes unrated comments.

## Development checks

Django domain logic lives in [apps](../../aquillm/apps). Keep [shared libraries](../../aquillm/lib) independent of Django applications. Import domain models directly in new code. React features live under [react](../../react). See the [code style guide](../documents/standards/code-style-guide.md) for module boundaries.

Use an isolated PostgreSQL and Redis environment for backend tests. Follow the [disposable test guide](../runbooks/rag-remediation-testing.md) for retrieval work. From the repository root, with test settings and dependencies configured, run the checks relevant to your change.

```bash
python scripts/check_file_lengths.py
python scripts/check_import_boundaries.py
python -m pytest aquillm/apps/chat/tests/test_message_adapters.py aquillm/apps/chat/tests/test_chat_context_selection.py
```

The [CI workflow](../../.github/workflows/test-backend-frontend.yml) lists the full test groups. To check for generated or banned paths, run `pwsh -File scripts/check_hygiene.ps1`. See the [user documentation sources](../../user-docs/readme.md) to update the published guide.
