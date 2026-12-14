<p align="center">
  <img src="user-docs/docs/source/_static/AquiLLMLogo.png" width="76" alt="">
</p>

<h1 align="center">AquiLLM</h1>

<p align="center"><strong>A research assistant for your group’s papers, notes and conversations.</strong></p>
<p align="center">
  <a href="https://aquillm.org/AquiLLM/user-docs/">User guide</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://www.youtube.com/watch?v=7B3V2a0Xzaw">Video walkthrough</a> ·
  <a href="#citing-aquillm">Cite AquiLLM</a> ·
  <a href="https://aquillm.org/">Project website</a>
</p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL_v2-blue.svg" alt="GNU GPL v2 license"></a>
</p>

AquiLLM is an open-source application that lets a research group ask questions across shared collections and open the sources behind an answer. Run the models on your own hardware with vLLM or connect to hosted providers.

> **Try asking** “Which method had the lowest prediction error? Did the authors use the same test set and metric? Cite the results and the methods sections.”

![AquiLLM chat showing a research question about photometric redshift models alongside the collection controls](user-docs/docs/source/_static/images/usingCollections/ask_about_collection_document.png)

## From a collection to a cited answer

1. **Gather your sources.** [Create a collection](https://aquillm.org/AquiLLM/user-docs/collections/creating.html), add papers, notes or meeting recordings, and [track processing](https://aquillm.org/AquiLLM/user-docs/collections/tracking.html). You can also [import from Zotero](https://aquillm.org/AquiLLM/user-docs/integrations/zotero.html).
2. **Set the scope.** Open **New Conversation** and choose **Collections and skills** beside the message box. Select your sources and apply the changes. Collections determine which documents to search. [Skills](https://aquillm.org/AquiLLM/user-docs/skills/overview.html) supply reusable instructions for the model.
3. **Check the answer.** Open a citation to inspect the passage in context. For a comparison, check that each result has its own source and that the methods, units and experimental conditions match.
4. **Bring in a collaborator.** Open **Collection Settings** and [invite a colleague by email](https://aquillm.org/AquiLLM/user-docs/collections/sharing.html) so they can ask their own questions of the same sources.

<details>
<summary>Supported uploads</summary>

| Material | File extensions |
| --- | --- |
| Documents | pdf, doc, docx, odt, rtf, txt, md, html, htm, epub |
| Tables and slides | csv, tsv, xls, xlsx, ods, ppt, pptx, odp |
| Structured data | json, jsonl, xml, yaml, yml |
| Transcripts | vtt, srt |
| Images for OCR | png, jpg, jpeg, tif, tiff, bmp, webp, heic, heif |
| Audio and video | mp3, wav, m4a, aac, flac, ogg, opus, mp4, mov, m4v, webm, mkv, avi, mpeg, mpg |
| Archives | zip containing supported files |

You can also add an arXiv paper by ID or import a web page. Image and media processing depend on your deployment’s OCR and transcription services.

</details>

## How retrieval works

AquiLLM uses retrieval-augmented generation (RAG). For a document question, the server searches accessible sources, ranks passages and fits the selected evidence into a token budget. The main language model writes the answer from that evidence. A citation lets you check whether a passage supports a claim. If the evidence is incomplete, the answer may include a limitation.

Two optional features can broaden the search. **Graph retrieval** follows links in a collection graph prepared by background workers. **Iterative retrieval** can run a follow-up search when evidence is missing. Both are off in the [example configuration](.env.example). Enabling graph retrieval on an existing collection also requires [preparing and verifying its index](docs/operations/knowledge-graph-development-readiness.md).

## Quick start

For a local trial without a GPU, use Bash and Docker with Compose v2. The [no-GPU configuration](deploy/compose/no_gpu_dev.yml) sends content to **OpenAI** for language and embedding services and **Cohere** for reranking. These services may incur charges. Use public test documents and a trusted development machine. The stack publishes development ports and uses sample database and storage credentials.

For self-hosted inference, follow the [vLLM setup](docs/operations/running-aquillm.md#local-inference-with-vllm).

```bash
git clone https://github.com/AquiLLM/AquiLLM.git
cd AquiLLM
cp .env.example .env
```

Edit `.env` before starting Docker.

- Set `OPENAI_API_KEY` and `COHERE_KEY` to your provider keys.
- Generate two separate random values (for example, run `openssl rand -hex 32` twice). Use one for `SECRET_KEY` and the other for `KG_TOPOLOGY_GATEWAY_BEARER_TOKEN`.
- Update the following entries. Compose supplies a gateway address to the web service, so the web service and worker need matching gateway settings even with graph search off. The other two entries let OCR and transcription use your OpenAI key.

```dotenv
KG_TOPOLOGY_GATEWAY_URL=http://knowledge_graph_query_gateway:8092
APP_OCR_QWEN_API_KEY=${OPENAI_API_KEY}
INGEST_TRANSCRIBE_OPENAI_API_KEY=${OPENAI_API_KEY}
```

Run these commands in the same shell from the repository root. The database needs two roles before the web service can run its migrations, even when graph search is off.

```bash
aq() {
  docker compose -p aquillm-local --env-file .env -f deploy/compose/no_gpu_dev.yml "$@"
}

aq up -d --wait db
aq exec -T db psql -U aquillm -d aquillm < deploy/scripts/dev/provision_projection_roles.sql
aq up -d --build --wait web worker
aq exec web python manage.py createsuperuser
```

Open [localhost:8080](http://localhost:8080) and sign in. Check `aq ps` and `aq logs -f web worker` if startup stalls. Run `aq down` to stop the stack and retain its named volumes.

## Run and extend AquiLLM

| I want to… | Start here |
| --- | --- |
| Run local models or configure memory | [Operator guide](docs/operations/running-aquillm.md) · [Optional GPU transcription](deploy/NEMOTRON_ASR.md) |
| Evaluate an answer or trace a missing citation | [Retrieval replay](docs/operations/retrieval-replay.md) · [Evidence preservation](docs/runbooks/evidence-preservation.md) |
| Upgrade a deployment | [Rollout and rollback](docs/runbooks/rag-remediation-rollout.md) · [Production memory and Qdrant](docs/runbooks/production-memory-hardening.md) |
| Contribute a change | [Developer guide](docs/operations/running-aquillm.md#development-checks) · [Code style](docs/documents/standards/code-style-guide.md) · [Report an issue](https://github.com/AquiLLM/AquiLLM/issues) |

## Citing AquiLLM

If you use AquiLLM in your research, please cite the [architecture paper](https://arxiv.org/abs/2608.08883). GitHub’s **Cite this repository** menu uses [CITATION.cff](CITATION.cff). See also the [original system paper](https://arxiv.org/abs/2508.05648) and [faithfulness study](https://arxiv.org/abs/2609.16519).

<details>
<summary>BibTeX for all three papers</summary>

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

</details>

## Contributors

### Project Leads

* Bernie Boscoe (Southern Oregon University)
* Tuan Do (UCLA)

### Current Contributors

* Jack Stark (UCLA)
* Morgan Himes (UCLA)
* Andrew Lizarraga (UCLA)
* Jacob Nowack (Southern Oregon University)
* Srinath Saikrishnan (UCLA)
* Jonathan Soriano (UCLA)

### Past Contributors

* Chandler Campbell (Southern Oregon University)
* Jackson Godsey (Southern Oregon University)
* Tee Grant (Southern Oregon University)
* Skyler Acosta (Southern Oregon University)
* Zhuo Chen (University of Washington)
* Kevin Donlon (Southern Oregon University)
* Elyjah Kiehne (Southern Oregon University)

## License

See [LICENSE](LICENSE) for the project’s GPL v2 license. Third-party components retain their own licenses.
