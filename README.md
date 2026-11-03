# Learn LlamaIndex 🦙

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![LlamaIndex Version](https://img.shields.io/badge/LlamaIndex-0.14+-702963.svg?logo=python&logoColor=white)](https://www.llamaindex.ai/)
[![CI](https://github.com/TheLearningHubOrg/learn-llamaindex/actions/workflows/ci.yml/badge.svg)](https://github.com/TheLearningHubOrg/learn-llamaindex/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/TheLearningHubOrg/learn-llamaindex)](https://github.com/TheLearningHubOrg/learn-llamaindex/releases)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![RAG](https://img.shields.io/badge/Topic-RAG%20%26%20Agents-purple.svg)](https://developers.llamaindex.ai/python/framework/)

**From your first index to staff-level retrieval-augmented generation with LlamaIndex.**  
Documents and nodes, ingestion pipelines, vector stores, retrievers, query and chat engines, hybrid search, reranking, agents, Workflows, evaluation and production deployment.

[Getting Started](#1-stage-1-setup-mental-model--your-first-rag-app) • [Ingestion](#2-stage-2-loading-parsing--ingestion-pipelines) • [Retrieval](#3-stage-3-indexes-storage-retrieval--query-engines) • [Advanced Retrieval](#4-stage-4-advanced-retrieval-routing-hybrid-search--reranking) • [Agents](#5-stage-5-agents-tools--workflows) • [Production](#6-stage-6-evaluation-observability--production-deployment) • [Interview Prep](#7-stage-7-staff-llamaindex-rag-engineer-interview-handbook--cheatsheet)

<br/>

<a href="https://www.buymeacoffee.com/manthanank">
  <img src="public/bmc-button.svg" alt="Buy Me A Coffee" width="180">
</a>

</div>

---

## 🗺️ 7-Stage Pedagogical Roadmap

```mermaid
flowchart LR
    S1["Stage 1: Setup & First RAG App"] --> S2["Stage 2: Loading & Ingestion"]
    S2 --> S3["Stage 3: Indexes & Query Engines"]
    S3 --> S4["Stage 4: Advanced Retrieval"]
    S4 --> S5["Stage 5: Agents & Workflows"]
    S5 --> S6["Stage 6: Evaluation & Production"]
    S6 --> M["Masterclasses M1-M5"]
    M --> S7["Stage 7: Staff Interview Handbook"]
```

| Stage | Focus Domain | Core Concepts & Engineering Outcomes |
| :--- | :--- | :--- |
| **Stage 1** | **Setup, Mental Model & First RAG App** | `pip install llama-index-core`, the core/integration package split, `Settings.llm` / `Settings.embed_model`, `VectorStoreIndex.from_documents`, `as_query_engine().query()`, `MockLLM`, custom `BaseEmbedding`. Outcome: the starter FastAPI service answering questions over Markdown files, fully offline. |
| **Stage 2** | **Loading, Parsing & Ingestion Pipelines** | `Document` / `TextNode`, `NodeRelationship`, `MetadataMode`, `SimpleDirectoryReader(file_metadata=...)`, `SentenceSplitter`, `MarkdownNodeParser`, `SentenceWindowNodeParser`, `HierarchicalNodeParser`, metadata extractors, `IngestionPipeline` with cache and `DocstoreStrategy`, custom `TransformComponent`. Outcome: repeatable, deduplicated ingestion. |
| **Stage 3** | **Indexes, Storage, Retrieval & Query Engines** | `StorageContext`, `persist` / `load_index_from_storage`, Chroma / Qdrant / pgvector stores, `refresh_ref_docs`, `MetadataFilters`, node postprocessors, `response_mode` (`compact`, `refine`, `tree_summarize`), `update_prompts`, chat engines, streaming and async. Outcome: a persisted, filterable, streaming Q&A engine. |
| **Stage 4** | **Advanced Retrieval: Routing, Hybrid Search & Reranking** | `RouterQueryEngine`, `SubQuestionQueryEngine`, BM25 plus vector fusion with `QueryFusionRetriever`, cross-encoder and LLM rerankers, `AutoMergingRetriever`, HyDE and query rewriting. Outcome: measurable recall gains on hard queries. |
| **Stage 5** | **Agents, Tools & Workflows** | `FunctionTool`, `QueryEngineTool`, `FunctionAgent`, `ReActAgent`, `AgentWorkflow`, memory, event-driven `Workflow` with `@step`, `Context` state, human-in-the-loop. Outcome: an agent that plans across several indexes. |
| **Stage 6** | **Evaluation, Observability & Production Deployment** | `FaithfulnessEvaluator`, `RelevancyEvaluator`, retrieval hit rate and MRR, the instrumentation module and OpenTelemetry, token and latency budgets, document-level ACLs, PII redaction, async batch ingestion, container deployment. Outcome: a monitored service with a regression test set. |
| **Masterclasses** | **Workflows internals, GraphRAG, hybrid retrieval at scale, eval-driven development, flagship blueprint** | Event loop and checkpointing of Workflows, `PropertyGraphIndex`, fusion and rerank tuning, synthetic test sets, a multi-tenant document Q&A platform built end to end. |
| **Stage 7** | **Staff Interview Handbook** | 40+ interview Q&As covering internals, failure modes, design trade-offs and debugging scenarios, plus a one-page cheatsheet. |

**Language used in this guide.** Every example, the starter project and its tests are in **Python**. LlamaIndex started as a Python library, the Python package (`llama-index-core`) is the reference implementation, and almost every integration ships for Python first. A TypeScript port (LlamaIndex.TS) exists and follows the same concepts, but its API surface and integration catalogue are smaller.

---

## 🆕 LlamaIndex Versions, What's New & Migration

LlamaIndex has not reached 1.0. Minor releases (`0.10`, `0.11`, …) carry the breaking changes, and patch releases (`0.14.1`, `0.14.2`, …) ship weekly or faster. Pin the minor version (`llama-index-core>=0.14,<0.15`) and read the changelog before you move to the next one.

### V.1 Release Timeline

```mermaid
timeline
    title llama-index-core releases that changed how you write code
    section 0.10 (Feb 2024)
      Package split : llama-index-core plus one pip package per integration
      Settings : global Settings object replaces ServiceContext (deprecated)
    section 0.11 (Aug 2024)
      ServiceContext removed : passing service_context now raises
      Pydantic v2 only : custom components use Pydantic v2 models
      Workflows : event-driven orchestration replaces QueryPipeline
    section 0.12 (Nov 2024)
      Python 3.9 minimum : Python 3.8 support dropped
      AgentWorkflow : FunctionAgent, ReActAgent built on Workflows
    section 0.13 (Jul 2025)
      Legacy agents removed : AgentRunner-style agents gone from core
      Workflows package : engine moves to llama-index-workflows 1.x
    section 0.14 (Sep 2025, current stable line)
      Workflows 2.x : llama-index-workflows 2 under llama_index.core.workflow
      Python 3.10 minimum : later 0.14.x releases require Python 3.10+
```

### V.2 Compatibility Matrix

| llama-index-core | First release | Python | Pydantic | Workflows engine | Notes |
| --- | --- | --- | --- | --- | --- |
| 0.10.x | Feb 2024 | 3.8.1+ | v1 and v2 | not available | First release with the `llama_index.core` namespace. |
| 0.11.x | Aug 2024 | 3.8.1+ | v2 only | in core | `ServiceContext` removed. |
| 0.12.x | Nov 2024 | 3.9+ | v2 (2.7+) | in core | `AgentWorkflow` arrives during this line. |
| 0.13.x | Jul 2025 | 3.9+ | v2 (2.8+) | `llama-index-workflows` 1.x | Legacy agent classes removed. |
| 0.14.x | Sep 2025 | 3.10+ in current patches | v2 (2.8+) | `llama-index-workflows` 2.x | Current stable line; this guide targets it. |

Integration packages version independently (for example `llama-index-llms-openai` 0.8.x and `llama-index-embeddings-openai` 0.7.x at the time of writing). Each integration declares the core range it supports, so `pip install -U llama-index-core` can be blocked by an old integration. Upgrade them together.

### V.3 What's New in 0.14

#### Workflows 2.x is the orchestration layer

Workflows are an event-driven state machine: steps are async functions decorated with `@step` that receive one event type and emit another. Since 0.13 the engine lives in its own package, `llama-index-workflows`, and core re-exports it, so existing imports keep working. Version 2 is the line that 0.14 depends on.

Before (0.10, `QueryPipeline`, now removed):

```python
from llama_index.core.query_pipeline import QueryPipeline  # ModuleNotFoundError on 0.14

pipeline = QueryPipeline(chain=[prompt_tmpl, llm])
output = pipeline.run(topic="vector databases")
```

After (0.14):

```python
import asyncio

from llama_index.core.llms import MockLLM
from llama_index.core.workflow import StartEvent, StopEvent, Workflow, step


class Explain(Workflow):
    @step
    async def answer(self, ev: StartEvent) -> StopEvent:
        llm = MockLLM(max_tokens=5)
        reply = await llm.acomplete(f"Explain {ev.topic} in one sentence.")
        return StopEvent(result=reply.text)


async def main() -> None:
    # run() schedules tasks on the running loop, so call it from async code.
    print(await Explain(timeout=30).run(topic="vector databases"))


asyncio.run(main())
```

#### Agents are Workflows

`FunctionAgent`, `ReActAgent`, `CodeActAgent` and the multi-agent `AgentWorkflow` live in `llama_index.core.agent.workflow`. They stream events, keep state in a `Context`, and can be paused and resumed. The pre-0.12 `AgentRunner` / `OpenAIAgent` classes no longer exist in core. Stage 5 covers them in depth.

Before (0.10):

```python
from llama_index.agent.openai import OpenAIAgent  # legacy package

agent = OpenAIAgent.from_tools([search_tool], verbose=True)
print(agent.chat("Who is on call?"))
```

After (0.14):

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

agent = FunctionAgent(tools=[search_tool], llm=OpenAI(model="gpt-4o-mini"))
response = await agent.run("Who is on call?")  # inside an async function
print(response)
```

#### Upsert-aware ingestion warns instead of silently degrading

`IngestionPipeline` defaults to `DocstoreStrategy.UPSERTS`, which needs a vector store to delete stale nodes. When a pipeline has a docstore but no vector store, current releases emit a `UserWarning` and fall back to duplicate detection for that run. Set the strategy explicitly to silence it and to document intent:

Before:

```python
pipeline = IngestionPipeline(transformations=[splitter, embed_model], docstore=SimpleDocumentStore())
```

After:

```python
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline

pipeline = IngestionPipeline(
    transformations=[splitter, embed_model],
    docstore=SimpleDocumentStore(),
    docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
)
```

### V.4 Migration Guide (0.10 / 0.11 → 0.14)

```bash
# 1. Start from a clean virtual environment and Python 3.10 or newer.
python3.13 -m venv .venv && source .venv/bin/activate

# 2. Remove the legacy monolithic package if it is still installed.
pip uninstall -y llama-index llama-index-legacy

# 3. Install core plus only the integrations you use, pinned to the minor line.
pip install "llama-index-core>=0.14,<0.15" llama-index-llms-openai llama-index-embeddings-openai

# 4. Find code that still uses removed APIs.
grep -rnE "ServiceContext|service_context=|query_pipeline|AgentRunner|OpenAIAgent|from llama_index import" --include='*.py' .

# 5. Run your tests and an evaluation set before and after (Stage 6).
pytest -q
```

Code changes, in the order you will hit them:

| Old code | New code |
| --- | --- |
| `from llama_index import VectorStoreIndex` | `from llama_index.core import VectorStoreIndex` |
| `from llama_index.llms import OpenAI` | `from llama_index.llms.openai import OpenAI` (package `llama-index-llms-openai`) |
| `ServiceContext.from_defaults(llm=llm, chunk_size=512)` | `Settings.llm = llm`, `Settings.chunk_size = 512`, or pass `llm=` / `transformations=` locally |
| `VectorStoreIndex.from_documents(docs, service_context=sc)` | `VectorStoreIndex.from_documents(docs, embed_model=embed_model, transformations=[...])` |
| `QueryPipeline(chain=[...])` | a `Workflow` subclass with `@step` methods |
| `OpenAIAgent.from_tools(tools)` / `ReActAgent.from_tools(tools)` | `FunctionAgent(tools=tools, llm=llm)` / `ReActAgent(tools=tools, llm=llm)` from `llama_index.core.agent.workflow` |
| `agent.chat("...")` (sync) | `await agent.run("...")` (async; use `asyncio.run` in scripts) |

### V.5 Deprecations & Breaking Changes

| Version | Deprecated / removed | Replacement | What breaks and how to fix it |
| --- | --- | --- | --- |
| 0.10 | `from llama_index import ...` top-level imports | `llama_index.core` and `llama_index.<kind>.<provider>` | `ImportError`. Rewrite imports and install the matching integration package. |
| 0.10 | `ServiceContext` (deprecated) | `Settings` or local arguments | Works with a warning on 0.10; see 0.11. |
| 0.11 | `ServiceContext` (removed) | `Settings` | `ValueError: ServiceContext is deprecated. Use llama_index.settings.Settings instead...` |
| 0.11 | Pydantic v1 models in custom components | Pydantic v2 (`Field`, `PrivateAttr`, `model_config`) | Validation errors on subclassed components. Port to v2 syntax. |
| 0.12 | Python 3.8 | Python 3.9+ (3.10+ on current 0.14 patches) | `pip` refuses to install. Upgrade the interpreter. |
| 0.13 | `AgentRunner`, `OpenAIAgent`, step-wise legacy agents | `FunctionAgent`, `ReActAgent`, `AgentWorkflow` | `ImportError`. Port to workflow agents; `chat()` becomes async `run()`. |
| 0.14 | `QueryPipeline` (absent from current stable) | `Workflow` | `ModuleNotFoundError: No module named 'llama_index.core.query_pipeline'`. |
| 0.14 | Implicit docstore upserts without a vector store | Explicit `docstore_strategy` | `UserWarning` and a fallback to `duplicates_only`. Attach a vector store or set the strategy. |

---

## 📋 Table of Contents

- [🆕 LlamaIndex Versions, What's New & Migration](#-llamaindex-versions-whats-new--migration)
- [1. Stage 1: Setup, Mental Model & Your First RAG App](#1-stage-1-setup-mental-model--your-first-rag-app)
  - [1.1 What LlamaIndex Is and the Problem It Solves](#11-what-llamaindex-is-and-the-problem-it-solves)
  - [1.2 Package Layout: Core, Integrations and Namespaces](#12-package-layout-core-integrations-and-namespaces)
  - [1.3 Installation & First Run](#13-installation--first-run)
  - [1.4 The Five-Line RAG App and What Each Line Hides](#14-the-five-line-rag-app-and-what-each-line-hides)
  - [1.5 Global Configuration with Settings](#15-global-configuration-with-settings)
  - [1.6 Line-by-Line Breakdown of the Starter Project](#16-line-by-line-breakdown-of-the-starter-project)
  - [1.7 Running Offline: MockLLM and a Custom Embedding Model](#17-running-offline-mockllm-and-a-custom-embedding-model)
  - [1.8 Choosing an LLM and an Embedding Model](#18-choosing-an-llm-and-an-embedding-model)
  - [1.9 Pitfalls](#19-pitfalls)
  - [1.10 Best Practices](#110-best-practices)
  - [1.11 Hands-on Exercise](#111-hands-on-exercise)
- [2. Stage 2: Loading, Parsing & Ingestion Pipelines](#2-stage-2-loading-parsing--ingestion-pipelines)
  - [2.1 Documents and Nodes: the Data Model](#21-documents-and-nodes-the-data-model)
  - [2.2 Metadata and MetadataMode](#22-metadata-and-metadatamode)
  - [2.3 Loading Data with SimpleDirectoryReader and LlamaHub](#23-loading-data-with-simpledirectoryreader-and-llamahub)
  - [2.4 Node Parsers and Text Splitters](#24-node-parsers-and-text-splitters)
  - [2.5 Choosing Chunk Size and Overlap](#25-choosing-chunk-size-and-overlap)
  - [2.6 Sentence-Window and Hierarchical Parsing](#26-sentence-window-and-hierarchical-parsing)
  - [2.7 Metadata Extractors](#27-metadata-extractors)
  - [2.8 The IngestionPipeline: Caching and Deduplication](#28-the-ingestionpipeline-caching-and-deduplication)
  - [2.9 Custom Transformations](#29-custom-transformations)
  - [2.10 Pitfalls](#210-pitfalls)
  - [2.11 Best Practices](#211-best-practices)
  - [2.12 Hands-on Exercise](#212-hands-on-exercise)
- [3. Stage 3: Indexes, Storage, Retrieval & Query Engines](#3-stage-3-indexes-storage-retrieval--query-engines)
  - [3.1 VectorStoreIndex Internals](#31-vectorstoreindex-internals)
  - [3.2 StorageContext, Persistence and Reloading](#32-storagecontext-persistence-and-reloading)
  - [3.3 External Vector Stores](#33-external-vector-stores)
  - [3.4 Keeping an Index in Sync with Its Sources](#34-keeping-an-index-in-sync-with-its-sources)
  - [3.5 Retrievers and Metadata Filters](#35-retrievers-and-metadata-filters)
  - [3.6 Node Postprocessors](#36-node-postprocessors)
  - [3.7 Response Synthesizers and Response Modes](#37-response-synthesizers-and-response-modes)
  - [3.8 Inspecting and Customizing Prompts](#38-inspecting-and-customizing-prompts)
  - [3.9 Other Index Types](#39-other-index-types)
  - [3.10 Chat Engines and Memory](#310-chat-engines-and-memory)
  - [3.11 Streaming and Async](#311-streaming-and-async)
  - [3.12 Pitfalls](#312-pitfalls)
  - [3.13 Best Practices](#313-best-practices)
  - [3.14 Hands-on Exercise](#314-hands-on-exercise)
- [4. Stage 4: Advanced Retrieval: Routing, Hybrid Search & Reranking](#4-stage-4-advanced-retrieval-routing-hybrid-search--reranking)
- [5. Stage 5: Agents, Tools & Workflows](#5-stage-5-agents-tools--workflows)
- [6. Stage 6: Evaluation, Observability & Production Deployment](#6-stage-6-evaluation-observability--production-deployment)
- [M1. Masterclass: Workflows Internals and Event-Driven Orchestration](#m1-masterclass-workflows-internals-and-event-driven-orchestration)
- [M2. Masterclass: Property Graphs and GraphRAG](#m2-masterclass-property-graphs-and-graphrag)
- [M3. Masterclass: Hybrid Retrieval and Reranking at Scale](#m3-masterclass-hybrid-retrieval-and-reranking-at-scale)
- [M4. Masterclass: Evaluation-Driven RAG Development](#m4-masterclass-evaluation-driven-rag-development)
- [M5. Masterclass: Flagship Blueprint: A Multi-Tenant Document Q&A Platform](#m5-masterclass-flagship-blueprint-a-multi-tenant-document-qa-platform)
- [7. Stage 7: Staff LlamaIndex RAG Engineer Interview Handbook & Cheatsheet](#7-stage-7-staff-llamaindex-rag-engineer-interview-handbook--cheatsheet)
- [🧪 Example Projects](#-example-projects)
- [📝 Cheat Sheets](#-cheat-sheets)
- [📚 Resources](#-resources)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)
- [🌐 Connect with me](#-connect-with-me)
- [☕ Support](#-support)

---

## 1. Stage 1: Setup, Mental Model & Your First RAG App

This stage installs LlamaIndex, explains the retrieval-augmented generation (RAG) loop it automates, and walks through the starter project in this repository line by line. You need Python 3.12 or newer and basic familiarity with `pip` and virtual environments. Afterwards you can build, run and test a small question-answering service over your own files, with or without an API key.

```mermaid
flowchart LR
    subgraph Indexing["Indexing time (once per change)"]
        A["Files, APIs, databases"] --> B["Reader: Documents"]
        B --> C["Node parser: Nodes (chunks)"]
        C --> D["Embedding model: vectors"]
        D --> E[("Vector store + docstore")]
    end
    subgraph Querying["Query time (every request)"]
        Q["User question"] --> R["Retriever: top-k Nodes"]
        E --> R
        R --> P["Postprocessors: filter, rerank"]
        P --> S["Response synthesizer: prompt + LLM"]
        S --> O["Answer + source nodes"]
    end
```

### 1.1 What LlamaIndex Is and the Problem It Solves

A large language model only knows what was in its training data and what you put in the prompt. Retrieval-augmented generation closes that gap: at question time you find the few passages of your own data that are relevant, paste them into the prompt, and ask the model to answer from them. The answer is grounded in your documents, it can cite its sources, and updating knowledge means re-indexing a file rather than fine-tuning a model.

Doing that well involves many small decisions. Files must be parsed (PDF, HTML, Markdown, Slack exports), split into chunks that fit a prompt, embedded with a model, stored somewhere searchable, retrieved with the right similarity measure and filters, and packed into a prompt that does not overflow the context window. LlamaIndex is a Python framework that gives each of those steps a named abstraction with a sensible default, and lets you swap any one of them without touching the others.

The core abstractions you meet in this guide:

| Abstraction | Responsibility | Default implementation |
| --- | --- | --- |
| Reader | Turn a source into `Document` objects | `SimpleDirectoryReader` |
| Node parser | Split documents into `TextNode` chunks | `SentenceSplitter(chunk_size=1024, chunk_overlap=200)` |
| Embedding model | Map text to a vector | `OpenAIEmbedding` if the package is installed |
| Vector store | Store vectors and run similarity search | `SimpleVectorStore` (in memory, JSON on disk) |
| Index | Own the nodes and expose retrievers and engines | `VectorStoreIndex` |
| Retriever | Return the top-k `NodeWithScore` for a query | `VectorIndexRetriever` |
| Postprocessor | Filter or reorder retrieved nodes | none |
| Response synthesizer | Build prompts from nodes and call the LLM | `compact` mode |
| Query / chat engine | Wire retriever, postprocessors and synthesizer together | `RetrieverQueryEngine` |
| Agent / Workflow | Multi-step reasoning, tool use, orchestration | `FunctionAgent`, `Workflow` |

How it compares with the alternatives you will be asked about:

| Option | Strength | Weakness | Pick it when |
| --- | --- | --- | --- |
| LlamaIndex | Deep data layer: readers, parsers, index types, retrievers, evaluation | Large API surface; frequent minor releases | The hard part of your app is getting the right context out of your data |
| LangChain / LangGraph | Broad integration catalogue, graph-based agent runtime | Retrieval abstractions are thinner; more glue code for indexing | The hard part is orchestration across many tools and models |
| Haystack | Explicit, typed pipelines; strong in search-engine style deployments | Smaller community catalogue | You want declarative pipelines and Elasticsearch / OpenSearch heritage |
| Raw SDK + vector DB client | Full control, minimal dependencies | You rebuild chunking, prompt packing, citations and evaluation yourself | The pipeline is small and fixed, or you need maximum performance |

### 1.2 Package Layout: Core, Integrations and Namespaces

Since 0.10, LlamaIndex is a family of pip packages that share one Python namespace. `llama-index-core` contains every abstraction and the in-memory defaults. Each provider (an LLM, an embedding model, a vector database, a reader) is a separate package that you install only if you use it.

```mermaid
flowchart TD
    Core["llama-index-core<br/>import llama_index.core"]
    LLM["llama-index-llms-openai<br/>llama_index.llms.openai"]
    EMB["llama-index-embeddings-huggingface<br/>llama_index.embeddings.huggingface"]
    VS["llama-index-vector-stores-qdrant<br/>llama_index.vector_stores.qdrant"]
    RD["llama-index-readers-web<br/>llama_index.readers.web"]
    WF["llama-index-workflows<br/>re-exported as llama_index.core.workflow"]
    Bundle["llama-index (convenience bundle)"]
    Core --> WF
    LLM --> Core
    EMB --> Core
    VS --> Core
    RD --> Core
    Bundle --> Core
    Bundle --> LLM
```

| You want | pip package | Import |
| --- | --- | --- |
| Core abstractions | `llama-index-core` | `from llama_index.core import VectorStoreIndex, Settings` |
| OpenAI chat models | `llama-index-llms-openai` | `from llama_index.llms.openai import OpenAI` |
| Anthropic Claude models | `llama-index-llms-anthropic` | `from llama_index.llms.anthropic import Anthropic` |
| Local models through Ollama | `llama-index-llms-ollama` | `from llama_index.llms.ollama import Ollama` |
| OpenAI embeddings | `llama-index-embeddings-openai` | `from llama_index.embeddings.openai import OpenAIEmbedding` |
| Local sentence-transformers embeddings | `llama-index-embeddings-huggingface` | `from llama_index.embeddings.huggingface import HuggingFaceEmbedding` |
| Qdrant / Chroma / pgvector | `llama-index-vector-stores-qdrant` / `-chroma` / `-postgres` | `from llama_index.vector_stores.qdrant import QdrantVectorStore` |
| Everything for the classic OpenAI quickstart | `llama-index` | same imports as above |

The `llama-index` bundle installs core plus the OpenAI LLM and embedding packages and a few readers. It is convenient for notebooks; in services, depend on `llama-index-core` and the exact integrations you need, so the image stays small and upgrades are deliberate. The starter project depends on `llama-index-core` only.

### 1.3 Installation & First Run

```bash
git clone https://github.com/TheLearningHubOrg/learn-llamaindex.git
cd learn-llamaindex

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell): python -m venv .venv ; .venv\Scripts\Activate.ps1

pip install -r requirements.txt -r requirements-dev.txt

pytest -q                 # 16 tests, no network, no API key
ruff check .              # lint

python -m app.cli "How many sick days do I get?" --top-k 2
uvicorn app.main:app --port 8000
```

In a second terminal:

```bash
curl -s localhost:8000/health
# {"status":"ok","nodes":8}

curl -s -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"question": "When are deploys frozen?", "top_k": 2, "category": "engineering"}'
```

The repository layout:

```text
app/
  config.py       Settings: LLM, embedding model, chunk size
  embeddings.py   HashingEmbedding, a custom offline BaseEmbedding
  ingest.py       SimpleDirectoryReader + IngestionPipeline
  index.py        VectorStoreIndex, persistence, filters, query engine
  service.py      RagService: one object shared by API and CLI
  main.py         FastAPI app: /health and /query
  cli.py          python -m app.cli "question"
data/             Markdown knowledge base, one folder per category
tests/            pytest suite for every module
Dockerfile        multi-stage image served by uvicorn on port 8000
```

The first run takes a few seconds longer than later ones: LlamaIndex loads its bundled NLTK sentence tokenizer and the tiktoken encoding used to count tokens.

### 1.4 The Five-Line RAG App and What Each Line Hides

This is the canonical first program. It needs `pip install llama-index` and an `OPENAI_API_KEY` in the environment, because the defaults use OpenAI for both the LLM and the embeddings.

```python
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

documents = SimpleDirectoryReader("data", recursive=True).load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()
print(query_engine.query("How long is parental leave?"))
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `SimpleDirectoryReader("data", recursive=True)` | Reader | Walks `data/`, picks a file extractor by extension, and builds one `Document` per file (per page for PDFs) with `file_name`, `file_path` and date metadata. |
| `.load_data()` | Load | Reads every file now. Use `iter_data()` to stream file by file for large folders. |
| `VectorStoreIndex.from_documents(documents)` | Index build | Runs `Settings.transformations` (a `SentenceSplitter`) to produce nodes, embeds them in batches with `Settings.embed_model`, writes vectors to a `SimpleVectorStore` and nodes to a `SimpleDocumentStore`. |
| `index.as_query_engine()` | Engine factory | Creates a `VectorIndexRetriever` with `similarity_top_k=2` and a `compact` response synthesizer that uses `Settings.llm`. |
| `query_engine.query(...)` | Query | Embeds the question, finds the two closest nodes by cosine similarity, fills the `text_qa_template` prompt with them, calls the LLM, and returns a `Response` holding the text and `source_nodes`. |

```mermaid
sequenceDiagram
    participant U as Caller
    participant QE as RetrieverQueryEngine
    participant R as VectorIndexRetriever
    participant E as Embed model
    participant VS as SimpleVectorStore
    participant S as Synthesizer (compact)
    participant L as LLM
    U->>QE: query("How long is parental leave?")
    QE->>R: retrieve(query_bundle)
    R->>E: get_query_embedding(question)
    E-->>R: vector
    R->>VS: query(vector, top_k=2)
    VS-->>R: node ids + similarities
    R-->>QE: list of NodeWithScore
    QE->>S: synthesize(question, nodes)
    S->>L: text_qa_template(context_str, query_str)
    L-->>S: completion
    S-->>U: Response(response, source_nodes)
```

Two consequences matter from day one. First, the index build calls the embedding API once per batch of nodes, so indexing cost scales with corpus size, while query cost is one embedding call plus one or more LLM calls. Second, the answer depends on what the retriever found; when an answer is wrong, inspect `response.source_nodes` before you blame the LLM.

```python
response = query_engine.query("How long is parental leave?")
for hit in response.source_nodes:
    print(f"{hit.score:.3f}", hit.node.metadata["file_name"], hit.node.get_content()[:60])
```

### 1.5 Global Configuration with Settings

`Settings` is a process-wide singleton that holds the defaults every component falls back to when you do not pass an argument. It replaced the per-call `ServiceContext` in 0.10.

```python
from llama_index.core import Settings
from llama_index.core.llms import MockLLM

from app.embeddings import HashingEmbedding

Settings.llm = MockLLM()
Settings.embed_model = HashingEmbedding()
Settings.chunk_size = 128
Settings.chunk_overlap = 16
```

| Attribute | Used by | Default | Notes |
| --- | --- | --- | --- |
| `llm` | Synthesizers, chat engines, agents, LLM-based extractors | OpenAI model if `llama-index-llms-openai` is installed | Accessing it with no OpenAI package and nothing set raises an error that names the missing package. |
| `embed_model` | Index build, retrievers, semantic splitter | `OpenAIEmbedding` if installed | Must be the same model at index time and query time. |
| `chunk_size` / `chunk_overlap` | `Settings.node_parser` | 1024 / 200 tokens | Setting them rebuilds the default `SentenceSplitter`; they do not affect splitters you construct yourself. |
| `node_parser` | `from_documents` when no `transformations` are given | `SentenceSplitter` | Set a different parser here to change the default globally. |
| `transformations` | `from_documents` | `[node_parser]` | A list, so you can add extractors that run on every build. |
| `tokenizer` | Token counting for chunking and prompt packing | tiktoken `cl100k_base` | Set it to your model's tokenizer when you use a non-OpenAI model with a very different vocabulary. |
| `context_window` / `num_output` | `PromptHelper` (prompt packing) | taken from the LLM's metadata | Override only for custom LLMs that report wrong metadata. |
| `callback_manager` | Legacy callback-based tracing | empty | New tracing uses the instrumentation module (Stage 6). |

Global state is convenient in scripts and dangerous in libraries and tests. Every component also accepts the same objects as arguments, and a local argument always wins:

```python
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

index = VectorStoreIndex.from_documents(
    documents,
    embed_model=HashingEmbedding(dim=1024),
    transformations=[SentenceSplitter(chunk_size=256, chunk_overlap=32)],
)
engine = index.as_query_engine(llm=MockLLM(max_tokens=64))
```

`ServiceContext` still exists as a name so that old code fails loudly. Calling `ServiceContext.from_defaults()` on 0.14 raises:

```text
ValueError: ServiceContext is deprecated. Use llama_index.settings.Settings instead, or pass in modules to local functions/methods/interfaces.
```

### 1.6 Line-by-Line Breakdown of the Starter Project

The starter is a five-file RAG service. `app/config.py` sets the global defaults:

```python
import os

from llama_index.core import Settings
from llama_index.core.llms import LLM, MockLLM

from app.embeddings import HashingEmbedding

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "128"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "16"))


def build_llm() -> LLM:
    backend = os.getenv("LLM_BACKEND", "mock").lower()
    if backend == "openai":
        from llama_index.llms.openai import OpenAI  # optional dependency

        return OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return MockLLM()


def configure() -> None:
    Settings.llm = build_llm()
    Settings.embed_model = HashingEmbedding()
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `CHUNK_SIZE = int(os.getenv(...))` | Twelve-factor config | Chunking is tunable per deployment without a code change. 128 tokens suits the short policy files in `data/`. |
| `LLM_BACKEND` switch | Provider selection | `mock` needs nothing; `openai` imports the integration lazily so the package stays optional. |
| `temperature=0` | Determinism | RAG answers should be reproducible; creativity is a liability when the answer must match a document. |
| `Settings.llm = build_llm()` | Global default | Every query engine built afterwards uses this LLM unless given another. |
| `Settings.embed_model = HashingEmbedding()` | Global default | Index build and retrieval embed with the same model, which is the one rule you must never break. |

`app/service.py` joins loading, ingestion and indexing into one object that the API and the CLI share:

```python
class RagService:
    def __init__(self, vector_index: VectorStoreIndex) -> None:
        self.index = vector_index

    @classmethod
    def from_directory(cls, data_dir: Path = ingest.DATA_DIR) -> RagService:
        config.configure()
        documents = ingest.load_documents(data_dir)
        nodes = ingest.ingest(documents, ingest.build_pipeline())
        return cls(index.build_index(nodes))

    def ask(self, question: str, top_k: int = 3, category: str | None = None) -> Answer:
        engine = index.make_query_engine(self.index, top_k=top_k, category=category)
        response = engine.query(question)
        sources = [
            Source(
                node_id=hit.node.node_id,
                score=round(hit.score or 0.0, 4),
                file_name=hit.node.metadata.get("file_name", ""),
                category=hit.node.metadata.get("category", ""),
                text=hit.node.get_content(),
            )
            for hit in response.source_nodes
        ]
        return Answer(answer=str(response), sources=sources)
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `from_directory` | Composition root | Configures `Settings`, loads Markdown files, runs the ingestion pipeline, builds the index. Runs once per process. |
| `ingest.ingest(documents, ingest.build_pipeline())` | Ingestion | Splits and embeds in one pass; the resulting nodes already carry vectors. |
| `make_query_engine(...)` per call | Cheap factory | Engines are light objects over the shared index, so building one per request with different `top_k` or filters costs nothing measurable. |
| `response.source_nodes` | Provenance | Each `NodeWithScore` has the similarity score and the node with its metadata. The API returns them so a UI can show citations. |
| `str(response)` | Answer text | `Response.__str__` returns `response.response`. |

`app/main.py` exposes the service over HTTP:

```python
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.rag = RagService.from_directory()
    yield


app = FastAPI(title="learn-llamaindex starter", version=__version__, lifespan=lifespan)


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    category: str | None = None


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    rag: RagService = request.app.state.rag
    return {"status": "ok", "nodes": rag.node_count}


@app.post("/query")
def query(body: QueryIn, request: Request) -> dict[str, object]:
    rag: RagService = request.app.state.rag
    return asdict(rag.ask(body.question, top_k=body.top_k, category=body.category))
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `lifespan` | Startup hook | Builds the index before the server accepts traffic, so `/health` only answers once the index is ready. |
| `app.state.rag` | Shared state | One index per worker process. Each uvicorn worker builds its own; Stage 3 shows how to load a persisted index instead. |
| `QueryIn` limits | Input validation | Caps question length and `top_k`, which bounds prompt size and therefore cost per request. Invalid input returns HTTP 422 before any LlamaIndex code runs. |
| `def query` (sync) | Threadpool | FastAPI runs sync handlers in a worker thread, so a blocking `engine.query` does not stall the event loop. Stage 3 shows the async variant. |

### 1.7 Running Offline: MockLLM and a Custom Embedding Model

Tests that call a paid API are slow, flaky and cost money. LlamaIndex ships two test doubles in core, and you can write your own embedding model in a few lines.

| Component | Behaviour | Good for | Not good for |
| --- | --- | --- | --- |
| `MockLLM()` | Returns the prompt it received | Asserting what context reached the LLM | Asserting answer quality |
| `MockLLM(max_tokens=3)` | Returns `"text text text"` | Exercising code paths that need a short completion | Anything that parses the output |
| `MockEmbedding(embed_dim=4)` | Returns `[0.5, 0.5, 0.5, 0.5]` for every input | Testing plumbing, storage, serialization | Retrieval: every node ties on similarity |
| `HashingEmbedding` (this repo) | Hashes words into buckets, normalises | Deterministic retrieval tests that check ranking | Semantic similarity (synonyms score zero) |

`MockEmbedding` gives every text the same vector, so a test that asserts "the leave policy ranks first" would pass or fail by insertion order. The starter therefore implements `BaseEmbedding` itself:

```python
import hashlib
import math

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field


class HashingEmbedding(BaseEmbedding):
    dim: int = Field(default=512, gt=0, description="Number of hash buckets.")

    @classmethod
    def class_name(cls) -> str:
        return "HashingEmbedding"

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokens(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `class HashingEmbedding(BaseEmbedding)` | Integration contract | `BaseEmbedding` is a Pydantic model that provides batching (`embed_batch_size`, default 10), async wrappers, callbacks and instrumentation. You implement three methods. |
| `dim: int = Field(...)` | Pydantic field | Configuration must be declared as fields; assigning an undeclared attribute in `__init__` raises a validation error. |
| `class_name` | Serialization key | Used when a component is serialized to JSON or shown in traces. |
| `hashlib.md5(...)` | Stable hashing | Python's built-in `hash()` is randomised per process (`PYTHONHASHSEED`), so vectors stored by one process would not match queries from another. md5 here is a bucketing function, not security. |
| `sign` | Collision damping | Two words that collide in a bucket cancel half the time instead of always adding up. |
| `/ norm` | Unit length | `SimpleVectorStore` ranks by cosine similarity; normalised vectors make the dot product equal the cosine. |
| `_get_query_embedding` vs `_get_text_embedding` | Asymmetric models | Some real models (E5, BGE, Cohere, Voyage) embed queries and passages differently, which is why the interface keeps them apart. |

The tests in `tests/test_embeddings.py` pin the behaviour: vectors have unit length, are identical across instances, and related text scores higher than unrelated text. `tests/test_index.py` then asserts real rankings, for example that "How many paid sick days per year?" retrieves `leave-policy.md` first.

### 1.8 Choosing an LLM and an Embedding Model

The LLM and the embedding model are independent choices. The embedding model decides what gets retrieved; the LLM decides how well the retrieved text is turned into an answer.

```python
# pip install llama-index-llms-openai llama-index-embeddings-openai
from llama_index.core import Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
```

```python
# Fully local: pip install llama-index-llms-ollama llama-index-embeddings-huggingface
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

Settings.llm = Ollama(model="llama3.1", request_timeout=120.0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
```

```python
# pip install llama-index-llms-anthropic
from llama_index.core import Settings
from llama_index.llms.anthropic import Anthropic

Settings.llm = Anthropic(model="claude-sonnet-4-5", temperature=0)
```

Model names change faster than this guide; treat the strings above as examples and check the provider's current model list.

| Decision | Hosted API (OpenAI, Anthropic, Cohere, Voyage) | Local (Ollama, HuggingFace) |
| --- | --- | --- |
| Setup | API key | Model download, CPU or GPU capacity |
| Data residency | Text leaves your network | Stays on your machines |
| Cost model | Per token | Per hour of hardware |
| Quality ceiling | Highest for answer generation | Embeddings are competitive; small local LLMs follow long prompts less reliably |
| Latency | Network round trip, provider rate limits | Depends on hardware; no rate limits |

Rules that hold whichever provider you pick:

- The embedding model used to build an index must be the one used to query it. Changing it, or even changing its output dimension, means re-embedding everything.
- Record the embedding model name and dimension next to the index (in metadata, a config file, or the collection name) so a mismatch is detectable.
- Use `temperature=0` for question answering.
- Check the LLM's context window. `PromptHelper` reads it from the LLM's metadata to decide how many chunks fit in one call.

### 1.9 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Installing `llama-index-core` only and relying on defaults | Error on first query saying the OpenAI LLM or embedding package is missing and suggesting `pip install llama-index-llms-openai` | Set `Settings.llm` and `Settings.embed_model` explicitly, or install the integration packages. |
| Old tutorials with top-level imports | `ImportError: cannot import name 'VectorStoreIndex' from 'llama_index'` | Import from `llama_index.core`. |
| Using `ServiceContext` | `ValueError: ServiceContext is deprecated. Use llama_index.settings.Settings instead...` | Move each argument to `Settings` or pass it locally. |
| Mixing an old integration with new core | `pip` reports a resolver conflict, or `ImportError` inside the integration | Upgrade core and integrations together; pin the minor line. |
| Different embedding model at query time | No error; retrieval returns unrelated chunks, or a vector store rejects the query for dimension mismatch | Store the model name with the index and assert it at load time. |
| Using `MockEmbedding` in retrieval tests | Ranking assertions pass or fail depending on insertion order | Use a deterministic content-based embedding such as `HashingEmbedding`. |
| Building the index inside the request handler | Every request re-embeds the corpus; latency and cost grow with corpus size | Build once at startup (`lifespan`) or load a persisted index. |
| A query made only of stop words with `HashingEmbedding` | `RuntimeWarning: invalid value encountered in scalar divide`; every score is `nan` and the cutoff drops all nodes | Validate question length (the API requires 3+ characters) and treat an all-zero query vector as "no results". |
| Python's `hash()` in a custom embedding | Retrieval works in one process and returns noise after a restart | Use a stable hash (`hashlib`). |
| Mutating `Settings` inside tests without resetting | Tests pass alone and fail in a suite | Configure in an autouse fixture, as `tests/conftest.py` does. |

### 1.10 Best Practices

- Depend on `llama-index-core` plus explicit integrations: the image is smaller and every dependency is intentional.
- Pin the minor version (`>=0.14,<0.15`): breaking changes land in minor releases.
- Set `Settings` once at the composition root (`app/config.py`): every other module stays free of provider choices.
- Pass components explicitly in library code: libraries should not depend on process-wide state.
- Keep an offline mode (`MockLLM`, deterministic embeddings): CI runs in seconds without secrets.
- Always return `source_nodes` to the caller: citations make answers checkable and debugging possible.
- Validate and bound user input (`top_k`, question length): prompt size is your cost per request.

### 1.11 Hands-on Exercise

Add a new category to the knowledge base and prove it is searchable.

1. Create `data/benefits/gym.md` with two short paragraphs, one of which states a monthly gym allowance of 40 EUR.
2. Run `python -m app.cli "What is the gym allowance?" --category benefits --top-k 1`.
3. Add a test to `tests/test_index.py` asserting that the top source's `file_name` is `gym.md` and that `"40 EUR"` appears in `result.answer` (the mock LLM echoes the context).

Expected output of step 2 starts with a line like:

```text
0.4xx  benefits/gym.md  '# Gym Allowance\n\n...'
```

The existing tests `test_top_hit_comes_from_the_right_file` and `test_category_filter_restricts_sources` in `tests/test_index.py` show the pattern. Remember to update `test_loader_reads_every_markdown_file_with_metadata` in `tests/test_ingest.py`, which lists every file.

[Back to top ⤴️](#-table-of-contents)

---

## 2. Stage 2: Loading, Parsing & Ingestion Pipelines

Retrieval quality is decided before the first query: by what text ends up in each node, which metadata travels with it, and whether stale copies linger in the index. This stage covers the data model, loaders, every common node parser, metadata extraction and the `IngestionPipeline` that ties them together with caching and deduplication. It builds on Stage 1's starter; afterwards you can design an ingestion process that is repeatable, cheap to re-run and produces chunks your retriever can actually use.

```mermaid
flowchart LR
    SRC["Source files / APIs"] --> RD["Reader"]
    RD --> DOC["Document<br/>text + metadata + doc_id"]
    DOC --> T1["Node parser<br/>(SentenceSplitter, Markdown...)"]
    T1 --> T2["Extractors<br/>(title, keywords, questions)"]
    T2 --> T3["Custom transforms<br/>(cleaning, PII)"]
    T3 --> T4["Embedding model"]
    T4 --> N["TextNode<br/>text + metadata + embedding + relationships"]
    N --> VS[("Vector store")]
    N --> DS[("Docstore")]
    C[("IngestionCache")] -.->|"skip unchanged steps"| T1
    C -.-> T4
```

### 2.1 Documents and Nodes: the Data Model

Everything LlamaIndex indexes is a node. A `Document` is a node that represents a whole source (a file, a page, a database row). A `TextNode` is a chunk derived from a document. Both carry text, a metadata dictionary, an id, an optional embedding, and typed relationships to other nodes.

```mermaid
classDiagram
    class BaseNode {
        +str id_
        +dict metadata
        +list~float~ embedding
        +dict relationships
        +list excluded_llm_metadata_keys
        +list excluded_embed_metadata_keys
        +get_content(metadata_mode)
        +hash
    }
    class TextNode {
        +str text
        +str text_template
        +int start_char_idx
        +int end_char_idx
    }
    class Document {
        +str doc_id
    }
    class ImageNode {
        +str image
        +str image_url
    }
    class NodeWithScore {
        +BaseNode node
        +float score
    }
    BaseNode <|-- TextNode
    TextNode <|-- Document
    TextNode <|-- ImageNode
    NodeWithScore o-- BaseNode
```

Relationships are what let advanced retrievers expand context later (neighbouring chunks, parent chunks, the source document):

| `NodeRelationship` | Points to | Set by | Used by |
| --- | --- | --- | --- |
| `SOURCE` | The `Document` the node came from (`node.ref_doc_id`) | Every node parser | `delete_ref_doc`, `refresh_ref_docs`, citations |
| `PREVIOUS` / `NEXT` | Neighbouring chunk in the same document | Splitters with `include_prev_next_rel=True` (default) | `PrevNextNodePostprocessor` |
| `PARENT` / `CHILD` | Larger / smaller chunk containing this one | `HierarchicalNodeParser` | `AutoMergingRetriever` |

```python
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

doc = Document(
    text=(
        "Refunds take 5 days for bank transfers. Card refunds take longer because "
        "the card network settles in batches. Store credit is instant."
    ),
    metadata={"team": "billing"},
    doc_id="faq-1",
)
nodes = SentenceSplitter(chunk_size=24, chunk_overlap=0).get_nodes_from_documents([doc])

print(len(nodes))                              # 2
print(nodes[0].text)                           # Refunds take 5 days for bank transfers.
print(nodes[0].ref_doc_id)                     # faq-1
print(list(nodes[0].relationships))            # [SOURCE, NEXT]
print(nodes[1].prev_node.node_id == nodes[0].node_id)  # True
print(nodes[0].metadata)                       # {'team': 'billing'}  (inherited)
```

Two properties are easy to miss. Nodes inherit the document's metadata, so a filter on `team` works on chunks without extra code. And `doc_id` is the identity LlamaIndex uses for updates: if you let it default to a random UUID, every re-ingestion looks like a brand-new document. The starter passes `filename_as_id=True` to the reader so ids are stable file paths.

### 2.2 Metadata and MetadataMode

Metadata does two jobs: it is searchable structure (filters, citations), and it can be injected into the text that is embedded and the text that is sent to the LLM. Each node decides per key which of those happens.

```python
from llama_index.core import Document
from llama_index.core.schema import MetadataMode

doc = Document(
    text="Refunds take 5 days. Card refunds take longer.",
    metadata={"team": "billing", "secret_id": "x1"},
    excluded_llm_metadata_keys=["secret_id"],
    excluded_embed_metadata_keys=["secret_id", "team"],
)

print(repr(doc.get_content(MetadataMode.LLM)))
# 'team: billing\n\nRefunds take 5 days. Card refunds take longer.'
print(repr(doc.get_content(MetadataMode.EMBED)))
# 'Refunds take 5 days. Card refunds take longer.'
print(repr(doc.get_content(MetadataMode.ALL)))
# 'team: billing\nsecret_id: x1\n\nRefunds take 5 days. Card refunds take longer.'
```

| Mode | Used when | Includes |
| --- | --- | --- |
| `MetadataMode.EMBED` | Computing the node's embedding | Keys not in `excluded_embed_metadata_keys` |
| `MetadataMode.LLM` | Building the synthesis prompt | Keys not in `excluded_llm_metadata_keys` |
| `MetadataMode.ALL` | Debugging, export | Every key |
| `MetadataMode.NONE` | Raw text only | No metadata |

The rendering is controlled by `metadata_template` (default `"{key}: {value}"`), `metadata_separator` (default newline) and `text_template` (default `"{metadata_str}\n\n{content}"`).

How to decide per key:

| Metadata kind | Embed it? | Show the LLM? | Why |
| --- | --- | --- | --- |
| Title, section heading | Yes | Yes | Adds topical signal to short chunks and helps the LLM cite. |
| Category, product, team | Usually no | Yes | Better as a filter; embedding it pulls every chunk of a category together. |
| File path, internal ids, ACL groups | No | No | Noise for similarity, and possibly sensitive. Keep for filtering. |
| Dates | No | Yes, when answers depend on recency | The LLM can prefer newer statements if it sees the date. |

`SimpleDirectoryReader` already excludes `file_name`, `file_type`, `file_size`, `creation_date`, `last_modified_date` and `last_accessed_date` from both modes. That is why the starter's prompt shows `category: handbook` above each chunk but not the file name, even though `file_name` is in `metadata` and returned as a citation.

Metadata also counts against the chunk size. A splitter subtracts the rendered metadata length from `chunk_size` before splitting the text; very long metadata produces tiny chunks and the warning `Metadata length (...) is close to chunk size (...). Resulting chunks are less than 50 tokens.`

### 2.3 Loading Data with SimpleDirectoryReader and LlamaHub

`SimpleDirectoryReader` covers local files. It chooses a file extractor per extension (Markdown, plain text, PDF, DOCX, CSV, images, audio and more; some need extra packages such as `pypdf` or `docx2txt`) and returns `Document` objects.

The starter's loader:

```python
from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def category_metadata(file_path: str) -> dict[str, str]:
    path = Path(file_path)
    return {"file_name": path.name, "category": path.parent.name}


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        recursive=True,
        required_exts=[".md"],
        file_metadata=category_metadata,
        filename_as_id=True,
    )
    return reader.load_data()
```

| Argument | Effect | Notes |
| --- | --- | --- |
| `input_dir` / `input_files` | Folder to walk, or an explicit list of files | Use one or the other. |
| `recursive=True` | Descend into sub-folders | Off by default. |
| `required_exts=[".md"]` | Only these extensions | Prevents a stray `.csv` from turning into thousands of row documents. |
| `exclude=["drafts/*"]` | Glob patterns to skip | Hidden files are skipped unless `exclude_hidden=False`. |
| `file_metadata=callable` | Your metadata per file | Replaces the default metadata function, so add `file_name` yourself if you need it, as the starter does. |
| `filename_as_id=True` | `doc_id` becomes the file path (plus a part suffix for multi-document files) | Required for updates and deletes to work across runs. |
| `file_extractor={".pdf": reader}` | Override the parser for an extension | Plug in LlamaParse or a custom reader here. |
| `num_files_limit` | Stop after N files | Handy in development. |
| `load_data(num_workers=4)` | Parallel loading with processes | Helps for many PDFs; overhead dominates for small text files. |
| `iter_data()` | Yields documents per file | Keeps memory flat on large folders. |

For anything that is not a local file there are reader packages on LlamaHub, installed one by one:

```bash
pip install llama-index-readers-web        # web pages, sitemaps
pip install llama-index-readers-database   # SQL rows via SQLAlchemy
pip install llama-index-readers-github     # repository files and issues
```

```python
from llama_index.readers.web import SimpleWebPageReader

docs = SimpleWebPageReader(html_to_text=True).load_data(["https://example.com/handbook"])
```

For complex PDFs (tables, multi-column layouts, scanned pages) a plain text extractor loses structure. Options are a layout-aware parser such as LlamaParse (a hosted LlamaIndex service, package `llama-cloud-services`), Unstructured, or Docling, each available as a reader. Evaluate them on your own worst documents; the differences are large and document-specific.

Writing your own reader is just producing `Document` objects. A reader for rows of a ticketing export:

```python
import csv
from pathlib import Path

from llama_index.core import Document


def load_tickets(path: Path) -> list[Document]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            Document(
                text=f"{row['subject']}\n\n{row['body']}",
                doc_id=f"ticket-{row['id']}",
                metadata={"status": row["status"], "product": row["product"]},
                excluded_embed_metadata_keys=["status"],
            )
            for row in csv.DictReader(fh)
        ]
```

### 2.4 Node Parsers and Text Splitters

A node parser turns documents into nodes. Text splitters (`SentenceSplitter`, `TokenTextSplitter`) only look at characters and tokens; structure-aware parsers (`MarkdownNodeParser`, `HTMLNodeParser`, `JSONNodeParser`, `CodeSplitter`) split along the document's own structure; semantic splitters use embeddings to find topic boundaries.

| Parser | Splits on | Best for | Cost |
| --- | --- | --- | --- |
| `SentenceSplitter` | Paragraphs, then sentences, then words, to fit `chunk_size` tokens | Prose; the default | Cheap |
| `TokenTextSplitter` | Token count with a separator preference | Text with no sentence structure (logs, transcripts) | Cheap |
| `MarkdownNodeParser` | Markdown headings; adds `header_path` metadata | Docs, READMEs, wikis | Cheap; chunks can be large, so chain a splitter after it |
| `HTMLNodeParser` | Chosen HTML tags (`p`, `h1`…`h6`, `li`, …) | Scraped pages | Cheap |
| `JSONNodeParser` | JSON structure | API payloads | Cheap |
| `CodeSplitter` | Syntax tree via tree-sitter | Source code | Needs `tree-sitter` language packages |
| `SemanticSplitterNodeParser` | Embedding distance between adjacent sentences | Long documents that drift between topics | One embedding per sentence at ingestion time |
| `SentenceWindowNodeParser` | One sentence per node plus a stored window | Precise retrieval with wider context | Many nodes |
| `HierarchicalNodeParser` | Several chunk sizes at once, linked parent to child | Auto-merging retrieval | Several times more nodes |

Markdown parsing keeps the heading path, which makes a good citation and a good filter:

```python
from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser

md = Document(text="# A\nintro\n## B\nbody b\n## C\nbody c")
for node in MarkdownNodeParser().get_nodes_from_documents([md]):
    print(node.metadata, repr(node.text))
# {'header_path': '/'} '# A\nintro'
# {'header_path': '/A/'} '## B\nbody b'
# {'header_path': '/A/'} '## C\nbody c'
```

Parsers compose. Markdown sections can be longer than your chunk size, so split structurally first and then by size:

```python
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

pipeline = IngestionPipeline(
    transformations=[
        MarkdownNodeParser(),
        SentenceSplitter(chunk_size=256, chunk_overlap=32),
    ]
)
nodes = pipeline.run(documents=documents)
```

Semantic splitting needs an embedding model at ingestion time:

```python
from llama_index.core.node_parser import SemanticSplitterNodeParser

splitter = SemanticSplitterNodeParser.from_defaults(
    embed_model=embed_model,
    buffer_size=1,                         # sentences grouped before comparing
    breakpoint_percentile_threshold=95,    # split at the largest 5% of distance jumps
)
```

### 2.5 Choosing Chunk Size and Overlap

Chunk size is the most influential single number in a RAG system. Small chunks give precise embeddings and let you fit more distinct passages in the prompt, but each one may lack the context needed to answer. Large chunks keep context together but dilute the embedding, so a chunk about five topics matches none of them strongly.

```mermaid
flowchart LR
    Small["Small chunks<br/>128-256 tokens"] -->|"+"| P1["Sharp embeddings"]
    Small -->|"+"| P2["More distinct sources per prompt"]
    Small -->|"-"| N1["Answers split across chunks"]
    Large["Large chunks<br/>1024+ tokens"] -->|"+"| P3["Context stays together"]
    Large -->|"-"| N2["Diluted embeddings"]
    Large -->|"-"| N3["Fewer sources fit; higher cost"]
```

| Content | Starting `chunk_size` | `chunk_overlap` | Reason |
| --- | --- | --- | --- |
| FAQ, policy snippets, tickets | 128-256 | 10-15% | One fact per chunk; the starter uses 128 / 16. |
| Technical documentation | 384-512 | 10-15% | A procedure or concept per chunk. |
| Long-form reports, legal text | 512-1024 | 15-20% | Clauses refer back to definitions nearby. |
| Code | split by syntax (`CodeSplitter`) | n/a | Function and class boundaries matter more than tokens. |

Overlap repeats the end of one chunk at the start of the next so a sentence that straddles a boundary is complete in at least one of them. More than about 20% mostly duplicates content and inflates the index.

The defaults are `chunk_size=1024` and `chunk_overlap=200`, set on the class. That default overlap causes a common error when you only lower the size:

```python
from llama_index.core.node_parser import SentenceSplitter

SentenceSplitter(chunk_size=64)
# ValueError: Got a larger chunk overlap (200) than chunk size (64), should be smaller.

SentenceSplitter(chunk_size=64, chunk_overlap=8)  # fine
```

Treat these numbers as hypotheses. The only reliable way to choose is to build two or three variants and compare retrieval hit rate on a fixed set of questions, which Stage 6 and M4 automate.

### 2.6 Sentence-Window and Hierarchical Parsing

Both techniques separate *what you match on* from *what you send to the LLM*: match on something small and precise, then hand the LLM something larger.

**Sentence window.** Each node is one sentence, and the surrounding sentences are stored in metadata. The window is excluded from the embedding, so matching is precise; a postprocessor swaps the window in before synthesis.

```python
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor

parser = SentenceWindowNodeParser.from_defaults(window_size=1)
nodes = parser.get_nodes_from_documents(
    [Document(text="One is first. Two is second. Three is third.")]
)
print(repr(nodes[1].text))                # 'Two is second. '
print(repr(nodes[1].metadata["window"]))  # 'One is first.  Two is second.  Three is third.'
print(nodes[1].excluded_embed_metadata_keys)  # ['window', 'original_text']

index = VectorStoreIndex(nodes)
engine = index.as_query_engine(
    similarity_top_k=3,
    node_postprocessors=[MetadataReplacementPostProcessor(target_metadata_key="window")],
)
```

**Hierarchical chunks.** `HierarchicalNodeParser` splits the same text at several sizes and links each small chunk to the larger chunk that contains it. Only the leaves are embedded and indexed; the full hierarchy goes into the docstore so the `AutoMergingRetriever` (Stage 4) can replace a group of sibling leaves with their parent when most of them are retrieved.

```python
from llama_index.core import Document
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes, get_root_nodes

text = " ".join(f"Sentence number {i} is here." for i in range(40))
nodes = HierarchicalNodeParser.from_defaults(chunk_sizes=[128, 64, 32]).get_nodes_from_documents(
    [Document(text=text)]
)
print(len(nodes), len(get_leaf_nodes(nodes)), len(get_root_nodes(nodes)))  # 30 19 3
```

```mermaid
flowchart TD
    R["Root chunk (128 tokens)"] --> M1["Mid chunk (64)"]
    R --> M2["Mid chunk (64)"]
    M1 --> L1["Leaf (32)"]
    M1 --> L2["Leaf (32)"]
    M2 --> L3["Leaf (32)"]
    M2 --> L4["Leaf (32)"]
    L1 -.->|"retrieved"| Q["Query"]
    L2 -.->|"retrieved"| Q
    Q -->|"most children of M1 hit: merge"| M1
```

| Technique | Index size | Retrieval precision | Context given to LLM | Extra moving parts |
| --- | --- | --- | --- | --- |
| Plain `SentenceSplitter` | 1x | Medium | The chunk | None |
| Sentence window | One node per sentence | High | Sentence plus neighbours | `MetadataReplacementPostProcessor` |
| Hierarchical + auto-merging | Leaves indexed, all levels stored | High | Leaf or merged parent | Docstore with all levels, `AutoMergingRetriever` |

### 2.7 Metadata Extractors

Extractors are transformations that call the LLM to add metadata to each node. They help when chunks lack context on their own: a chunk that says "the limit is 4 hours" retrieves better and reads better with `document_title: Access Control Standard` attached.

```python
from llama_index.core.extractors import (
    KeywordExtractor,
    QuestionsAnsweredExtractor,
    SummaryExtractor,
    TitleExtractor,
)
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter

pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=256, chunk_overlap=32),
        TitleExtractor(nodes=5),                  # title from the first 5 nodes of each doc
        KeywordExtractor(keywords=5),
        QuestionsAnsweredExtractor(questions=2),
        SummaryExtractor(summaries=["self"]),
        embed_model,                              # embed last, so metadata is included
    ]
)
nodes = pipeline.run(documents=documents)
print(sorted(nodes[0].metadata))
# ['document_title', 'excerpt_keywords', 'questions_this_excerpt_can_answer', 'section_summary', ...]
```

| Extractor | Metadata key | LLM calls | Use when |
| --- | --- | --- | --- |
| `TitleExtractor` | `document_title` | About one per document plus one combine call | Files have no reliable title |
| `KeywordExtractor` | `excerpt_keywords` | One per node | Users search with exact terms the text paraphrases |
| `QuestionsAnsweredExtractor` | `questions_this_excerpt_can_answer` | One per node | Users ask questions; matching question to question beats question to statement |
| `SummaryExtractor` | `section_summary` (and `prev_section_summary`, `next_section_summary`) | One per node | Chunks depend on neighbouring sections |
| `DocumentContextExtractor` | context string per node | One per node, with the whole document in the prompt | Contextual retrieval: each chunk gets a sentence situating it in its document |

Cost is the catch: per-node extractors multiply ingestion LLM calls by the node count. Run them with a small, cheap model (`TitleExtractor(llm=small_llm)`), cache the pipeline (2.8), and measure the retrieval gain before you pay for it on the whole corpus.

### 2.8 The IngestionPipeline: Caching and Deduplication

`IngestionPipeline` runs a list of transformations over documents and returns nodes. It adds three things a plain loop does not: a cache per transformation step, document-level deduplication through a docstore, and optional direct writes to a vector store.

The starter's pipeline:

```python
from llama_index.core import Settings
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore


def build_pipeline(docstore: SimpleDocumentStore | None = None) -> IngestionPipeline:
    return IngestionPipeline(
        transformations=[
            SentenceSplitter(
                chunk_size=Settings.chunk_size,
                chunk_overlap=Settings.chunk_overlap,
            ),
            Settings.embed_model,
        ],
        docstore=docstore if docstore is not None else SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `transformations=[splitter, embed_model]` | Ordered steps | Each step receives the previous step's nodes. An embedding model is a valid transformation: it fills `node.embedding`. |
| `chunk_size=Settings.chunk_size` | Explicit wiring | A splitter you construct does not read `Settings.chunk_size`; passing it here keeps one source of truth. |
| `docstore=SimpleDocumentStore()` | Dedup ledger | Stores each input document's id and content hash. |
| `DocstoreStrategy.DUPLICATES_ONLY` | Dedup policy | A document whose hash is already known is skipped; a new or changed hash is processed. |

Deduplication in action (`tests/test_ingest.py`):

```python
docstore = SimpleDocumentStore()
pipeline = ingest.build_pipeline(docstore)
doc = Document(text="Version one of the text.", doc_id="policy.md")

first = ingest.ingest([doc], pipeline)      # 1 node
again = ingest.ingest([doc], pipeline)      # [] - same id, same hash
changed = ingest.ingest(
    [Document(text="Version two, edited.", doc_id="policy.md")], pipeline
)                                           # 1 node - hash changed
```

| Strategy | Needs a vector store | New doc | Changed doc | Doc missing from this run |
| --- | --- | --- | --- | --- |
| `DUPLICATES_ONLY` | No | Processed | Processed (old nodes stay in any store you wrote them to) | Ignored |
| `UPSERTS` (default) | Yes | Processed | Old nodes deleted from the vector store, new ones inserted | Ignored |
| `UPSERTS_AND_DELETE` | Yes | Processed | Replaced | Its nodes are deleted: the run is treated as the full corpus |

The cache works one level down. For each transformation, the key is a hash of the input nodes plus the transformation's configuration; on a hit the step's output is read from the cache instead of computed. Re-running the same pipeline costs no embedding calls, and changing the splitter only re-embeds the nodes whose text actually changed.

```python
from llama_index.core.ingestion import IngestionCache, IngestionPipeline

pipeline = IngestionPipeline(
    transformations=[SentenceSplitter(chunk_size=64, chunk_overlap=0), embed_model],
    cache=IngestionCache(),
)
pipeline.run(documents=docs)   # embeds
pipeline.run(documents=docs)   # cache hit, zero embedding calls

pipeline.persist("./pipeline_storage")       # writes llama_cache (and docstore if set)

fresh = IngestionPipeline(transformations=[SentenceSplitter(chunk_size=64, chunk_overlap=0), embed_model])
fresh.load("./pipeline_storage")
fresh.run(documents=docs)      # still a cache hit, in a new process
```

```mermaid
sequenceDiagram
    participant Job as Ingestion job
    participant P as IngestionPipeline
    participant DS as Docstore
    participant C as IngestionCache
    participant T as Transformations
    participant VS as Vector store
    Job->>P: run(documents)
    P->>DS: compare doc_id + hash
    DS-->>P: only new or changed documents
    loop each transformation
        P->>C: get(hash(nodes) + hash(transform))
        alt cache hit
            C-->>P: cached nodes
        else miss
            P->>T: transform(nodes)
            T-->>P: nodes
            P->>C: put(key, nodes)
        end
    end
    P->>VS: delete old nodes of changed docs, add new (UPSERTS)
    P-->>Job: nodes processed in this run
```

In production the cache and docstore move to shared storage (Redis, MongoDB, Postgres and others have `KVStore` / `DocumentStore` integrations), and the vector store is attached to the pipeline so upserts happen in one place:

```python
pipeline = IngestionPipeline(
    transformations=[splitter, embed_model],
    docstore=docstore,          # e.g. a RedisDocumentStore
    vector_store=vector_store,  # e.g. a QdrantVectorStore
    cache=IngestionCache(cache=redis_cache, collection="ingest_cache"),
)
pipeline.run(documents=load_documents())
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
```

For large corpora, `pipeline.run(documents=docs, num_workers=4)` spreads transformations across processes, and `await pipeline.arun(documents=docs)` runs the async path, which lets embedding requests overlap.

### 2.9 Custom Transformations

Any callable that takes nodes and returns nodes can be a pipeline step if it subclasses `TransformComponent`. Typical uses are cleaning boilerplate, normalising whitespace, redacting secrets before they are embedded, or dropping chunks that are too short to be useful.

```python
import re
from collections.abc import Sequence

from llama_index.core.schema import BaseNode, TransformComponent

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


class RedactEmails(TransformComponent):
    """Replace e-mail addresses before text is embedded or shown to an LLM."""

    def __call__(self, nodes: Sequence[BaseNode], **kwargs) -> Sequence[BaseNode]:
        for node in nodes:
            node.set_content(_EMAIL.sub("[email]", node.get_content()))
        return nodes


class DropShortNodes(TransformComponent):
    min_chars: int = 40

    def __call__(self, nodes: Sequence[BaseNode], **kwargs) -> Sequence[BaseNode]:
        return [n for n in nodes if len(n.get_content()) >= self.min_chars]


pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=256, chunk_overlap=32),
        RedactEmails(),
        DropShortNodes(min_chars=40),
        embed_model,
    ]
)
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `class RedactEmails(TransformComponent)` | Pipeline contract | `TransformComponent` is a Pydantic model, so configuration is declared as fields (`min_chars: int = 40`) and becomes part of the cache key. |
| `__call__(self, nodes, **kwargs)` | The transform | Receives every node of the run; may modify, add or drop nodes. |
| `node.set_content(...)` | Mutate text | Changes the node's text; the hash changes, so downstream cache entries are recomputed. |
| `DropShortNodes` before `embed_model` | Order | Filtering before embedding saves the embedding calls for dropped nodes. |
| `async def acall(...)` (optional) | Async variant | Implement it when the transform does I/O, so `arun` does not block. |

### 2.10 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Random `doc_id`s | Every run adds a second copy of every chunk; answers cite duplicates | `filename_as_id=True`, or set `doc_id` from a stable key. |
| Lowering only `chunk_size` | `ValueError: Got a larger chunk overlap (200) than chunk size (64), should be smaller.` | Always pass `chunk_overlap` with `chunk_size`. |
| Long metadata injected into chunks | Warning `Metadata length (...) is close to chunk size (...)`; tiny chunks | Exclude bulky keys from embed and LLM modes, or raise `chunk_size`. |
| `file_metadata` callable drops defaults | `file_name` missing from citations | Return every key you need from the callable. |
| Embedding before extractors | Extracted titles and keywords never influence retrieval | Put the embedding model last in `transformations`. |
| Docstore without a vector store, default strategy | `UserWarning: docstore_strategy='upserts' requires a vector store...` | Attach the vector store or set `DUPLICATES_ONLY`. |
| `UPSERTS_AND_DELETE` with a partial batch | Documents not in this run disappear from the index | Use it only for full-corpus runs; use `UPSERTS` for incremental batches. |
| Cache key includes mutable component state | Cache never hits (a counter or timestamp field changes per run) | Keep runtime state out of Pydantic fields; use private attributes. |
| CSV loaded with the default reader | One giant document, or one document per row with no useful text | Write a small reader that builds the text you want to embed. |
| Scanned PDFs | Empty or garbage text in nodes | Use an OCR-capable parser; check `len(doc.text)` per page after loading. |

### 2.11 Best Practices

- Make document ids stable and meaningful: updates, deletes and citations depend on them.
- Decide embed and LLM visibility for every metadata key: metadata is either signal or noise for similarity, never neutral.
- Split by structure first, then by size: headings are better boundaries than token counts.
- Start with `chunk_size` 256-512 and 10-15% overlap, then measure: the right value depends on your questions, not on a blog post.
- Put the embedding model last: everything before it can influence the vector.
- Always run ingestion through a cached `IngestionPipeline`: re-runs become cheap and deterministic.
- Persist or externalise the cache and docstore: a cache that dies with the process saves nothing in CI or batch jobs.
- Run expensive LLM extractors on a sample first: prove the retrieval gain before paying for the full corpus.

### 2.12 Hands-on Exercise

Add a redaction step to the starter's pipeline.

1. Add a `RedactEmails` transformation (2.9) to `app/ingest.py` and insert it between the splitter and the embedding model in `build_pipeline`.
2. Add a line containing `Contact hr-team@example.com for exceptions.` to `data/handbook/leave-policy.md`.
3. Write `tests/test_redaction.py` asserting that no node text produced by `ingest.ingest(ingest.load_documents(), ingest.build_pipeline())` contains `@example.com`, and that at least one contains `[email]`.

Expected: `pytest -q` reports one more passing test file and the existing 16 tests still pass. The dedup test in `tests/test_ingest.py` shows how to build a pipeline and inspect its output nodes.

[Back to top ⤴️](#-table-of-contents)

---

## 3. Stage 3: Indexes, Storage, Retrieval & Query Engines

With nodes in hand, this stage covers where they live and how they come back out: the vector index and its four stores, persistence, external vector databases, keeping an index in sync with changing sources, retrievers with metadata filters, postprocessors, response synthesis, prompts, chat engines, streaming and async. It builds on Stages 1 and 2; afterwards you can run a persisted, filterable, streaming question-answering engine and explain what each component contributes to the final answer.

```mermaid
flowchart LR
    Q["QueryBundle<br/>query_str + embedding"] --> RET["Retriever<br/>top_k + filters"]
    RET --> PP1["Postprocessor 1<br/>similarity cutoff"]
    PP1 --> PP2["Postprocessor 2<br/>rerank / window swap"]
    PP2 --> SYN["Response synthesizer<br/>response_mode"]
    SYN --> PH["PromptHelper<br/>packs chunks into context window"]
    PH --> LLM["LLM"]
    LLM --> RESP["Response<br/>text + source_nodes + metadata"]
```

### 3.1 VectorStoreIndex Internals

A `VectorStoreIndex` is a thin coordinator. It does not hold vectors itself; it owns a `StorageContext` and an index struct (`IndexDict`) that maps node ids to vector-store ids.

```mermaid
flowchart TD
    VSI["VectorStoreIndex"] --> IS["index_struct: IndexDict<br/>node ids in this index"]
    VSI --> SC["StorageContext"]
    SC --> DS[("docstore<br/>node text + metadata")]
    SC --> ISS[("index_store<br/>index structs")]
    SC --> VS[("vector_store<br/>embeddings (+ text if stores_text)")]
    SC --> GS[("graph_store / property_graph_store")]
```

Building from documents and building from nodes are different calls:

```python
from llama_index.core import VectorStoreIndex

# Runs Settings.transformations (or transformations=...), then embeds.
index = VectorStoreIndex.from_documents(documents, show_progress=True)

# Nodes you already parsed: only embeds nodes whose .embedding is None.
index = VectorStoreIndex(nodes=nodes, insert_batch_size=2048)
```

The starter uses the second form because its ingestion pipeline already embedded the nodes, so building the index costs no embedding calls:

```python
def build_index(nodes: list[BaseNode]) -> VectorStoreIndex:
    return VectorStoreIndex(nodes=nodes)
```

| Parameter | Effect | When to change it |
| --- | --- | --- |
| `embed_model` | Overrides `Settings.embed_model` for this index | Several indexes with different models in one process |
| `insert_batch_size` (default 2048) | Nodes per write to the vector store | Lower it for stores with small request limits |
| `show_progress` | Progress bars for parsing and embedding | Interactive runs |
| `use_async` | Embeds with concurrent async requests | Large builds against a hosted embedding API |
| `store_nodes_override` | Also write nodes to the docstore when the vector store keeps text | You need docstore-based features (auto-merging, BM25 over the docstore) with an external store |

With the default `SimpleVectorStore`, `stores_text` is `False`: vectors go to the vector store and node text to the docstore. Most external vector stores set `stores_text=True` and keep text and metadata alongside the vector, so the docstore stays empty unless you ask for it.

### 3.2 StorageContext, Persistence and Reloading

The in-memory stores serialise to JSON. Persisting writes one file per store:

```python
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage


def persist(vector_index: VectorStoreIndex, persist_dir: Path) -> None:
    vector_index.storage_context.persist(persist_dir=str(persist_dir))


def load(persist_dir: Path) -> VectorStoreIndex:
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    loaded = load_index_from_storage(storage_context)
    if not isinstance(loaded, VectorStoreIndex):
        raise TypeError(f"expected a VectorStoreIndex, got {type(loaded).__name__}")
    return loaded
```

```text
storage/
  default__vector_store.json   embeddings
  docstore.json                nodes (text, metadata, relationships) and ref-doc info
  index_store.json             index structs (which node ids belong to which index)
  graph_store.json             empty unless you use a graph index
  image__vector_store.json     empty unless you index images
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `storage_context.persist(persist_dir=...)` | Save | Writes each store's JSON file. Overwrites existing files. |
| `StorageContext.from_defaults(persist_dir=...)` | Open | Reads all stores from the folder. |
| `load_index_from_storage(storage_context)` | Rebuild | Reads the index struct and returns an index of the right class. Pass `index_id=` when one folder holds several indexes. |
| `isinstance` check | Safety | The function returns `BaseIndex`; checking the type catches a folder that holds a different index kind. |
| No embed model argument | Implicit | Querying the loaded index still needs `Settings.embed_model` (or `embed_model=`) to be the model that built it. Nothing stored enforces that. |

`tests/test_index.py::test_persist_and_reload_round_trip` persists to a temp directory, reloads, and asserts that the same question returns the same top node.

When JSON persistence is enough and when it is not:

| Approach | Good for | Limits |
| --- | --- | --- |
| `SimpleVectorStore` in memory | Tests, demos, a few thousand nodes | Rebuilt on every start |
| `SimpleVectorStore` persisted to disk | Single-process tools, CLIs, small read-only services | Whole store loaded into RAM; brute-force search; one writer |
| External vector store (3.3) | Anything multi-process, large, or frequently updated | An extra service to run |

A common deployment for small read-only corpora is to build and persist the index in CI, copy `storage/` into the image, and call `load()` in the FastAPI lifespan, so start-up costs no embedding calls.

### 3.3 External Vector Stores

Every vector database integration implements the same `BasePydanticVectorStore` interface. You create the store, wrap it in a `StorageContext`, and build the index as usual.

Chroma, embedded in the process:

```python
# pip install llama-index-vector-stores-chroma chromadb
import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

client = chromadb.PersistentClient(path="./chroma")
collection = client.get_or_create_collection("handbook")
vector_store = ChromaVectorStore(chroma_collection=collection)

storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)

# Later, in another process: reconnect without re-ingesting.
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
```

Qdrant, as a server:

```python
# pip install llama-index-vector-stores-qdrant qdrant-client
from qdrant_client import AsyncQdrantClient, QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

vector_store = QdrantVectorStore(
    collection_name="handbook",
    client=QdrantClient(url="http://localhost:6333"),
    aclient=AsyncQdrantClient(url="http://localhost:6333"),
)
```

PostgreSQL with pgvector:

```python
# pip install llama-index-vector-stores-postgres
from llama_index.vector_stores.postgres import PGVectorStore

vector_store = PGVectorStore.from_params(
    host="localhost",
    port=5432,
    database="rag",
    user="rag",
    password=os.environ["PGPASSWORD"],
    table_name="handbook_nodes",
    embed_dim=512,                     # must equal the embedding model's dimension
    hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40},
)
```

| Store | Runs as | Metadata filtering | Hybrid (sparse + dense) | Choose it when |
| --- | --- | --- | --- | --- |
| `SimpleVectorStore` | In process | Basic operators | No | Tests and small read-only corpora |
| Chroma | Embedded or server | Yes | Limited | Prototypes and single-node apps |
| Qdrant | Server or cloud | Rich, indexed payload filters | Yes (sparse vectors) | Filter-heavy multi-tenant search |
| pgvector (Postgres) | Your existing database | Full SQL power via metadata JSONB | Yes, with full-text search | You already run Postgres and want one system of record |
| Elasticsearch / OpenSearch | Cluster | Yes | Yes (BM25 native) | You already run a search cluster |
| Pinecone, Weaviate, Milvus and others | Managed or self-hosted | Yes | Varies | Very large scale or a managed service is required |

The embedding dimension is fixed when a collection or table is created. Changing embedding models means a new collection and a full re-embed; plan names such as `handbook__bge-small__384` so old and new can coexist during a migration.

### 3.4 Keeping an Index in Sync with Its Sources

Sources change. An index offers three document-level operations, all keyed on `doc_id` (which is why Stage 2 insisted on stable ids):

```python
from llama_index.core import Document, VectorStoreIndex

index = VectorStoreIndex.from_documents([
    Document(text="Refunds take 5 days.", doc_id="faq-1"),
    Document(text="Shipping is free over 50 EUR.", doc_id="faq-2"),
])
print(list(index.ref_doc_info))                       # ['faq-1', 'faq-2']

index.delete_ref_doc("faq-2", delete_from_docstore=True)
print(list(index.ref_doc_info))                       # ['faq-1']

changed = index.refresh_ref_docs([
    Document(text="Refunds take 3 days now.", doc_id="faq-1"),   # changed text
    Document(text="New doc", doc_id="faq-3"),                    # new
])
print(changed)                                        # [True, True]
```

| Operation | What it does | Cost |
| --- | --- | --- |
| `index.insert(doc)` | Parses, embeds and adds a document | Embeds all its nodes |
| `index.insert_nodes(nodes)` | Adds already-parsed nodes | Embeds nodes without an embedding |
| `index.delete_ref_doc(doc_id, delete_from_docstore=True)` | Removes every node of a document from the vector store (and the docstore) | One delete per store |
| `index.refresh_ref_docs(docs)` | For each doc: skip if the hash is unchanged, otherwise delete and re-insert; returns a list of booleans | Embeds only changed documents |
| `index.update_ref_doc(doc)` | Delete plus insert, unconditionally | Embeds the document |

`refresh_ref_docs` does not delete documents that disappeared from the source. Detect deletions yourself by comparing `index.ref_doc_info.keys()` with the ids currently in the source, or run an `IngestionPipeline` with `UPSERTS_AND_DELETE` over the full corpus.

```mermaid
sequenceDiagram
    participant Job as Sync job
    participant Src as Source system
    participant Idx as VectorStoreIndex
    Job->>Src: list current documents
    Src-->>Job: docs (stable doc_id, text)
    Job->>Idx: refresh_ref_docs(docs)
    Idx-->>Job: [changed?] per doc
    Job->>Idx: ref_doc_info.keys()
    Job->>Job: stale = indexed ids - source ids
    loop each stale id
        Job->>Idx: delete_ref_doc(id, delete_from_docstore=True)
    end
```

### 3.5 Retrievers and Metadata Filters

A retriever turns a query into a ranked list of `NodeWithScore`. `index.as_retriever()` returns a `VectorIndexRetriever`; you can use it without any LLM, which is the fastest way to debug retrieval.

```python
retriever = index.as_retriever(similarity_top_k=3)
for hit in retriever.retrieve("canary error rate rollback"):
    print(f"{hit.score:.3f}", hit.node.metadata.get("file_name"), hit.node.get_content()[:50])
```

Metadata filters restrict the candidate set before ranking. The starter builds an equality filter on `category`:

```python
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters


def category_filter(category: str | None) -> MetadataFilters | None:
    if not category:
        return None
    return MetadataFilters(
        filters=[MetadataFilter(key="category", value=category, operator=FilterOperator.EQ)]
    )


retriever = index.as_retriever(similarity_top_k=5, filters=category_filter("engineering"))
```

Filters combine with `condition` and can nest:

```python
from llama_index.core.vector_stores import FilterCondition

filters = MetadataFilters(
    filters=[
        MetadataFilter(key="category", value=["handbook", "security"], operator=FilterOperator.IN),
        MetadataFilter(key="year", value=2025, operator=FilterOperator.GTE),
    ],
    condition=FilterCondition.AND,
)
```

| Operator | Meaning | Operator | Meaning |
| --- | --- | --- | --- |
| `EQ` (`==`) | equal | `IN` / `NIN` | value in / not in a list |
| `NE` (`!=`) | not equal | `ANY` / `ALL` | list field contains any / all of the values |
| `GT`, `GTE`, `LT`, `LTE` | comparisons | `CONTAINS` | list field contains the value |
| `TEXT_MATCH` / `TEXT_MATCH_INSENSITIVE` | substring match | `IS_EMPTY` | field missing or empty |

Not every vector store supports every operator; unsupported ones raise at query time. Filtering is also the foundation of security in multi-tenant RAG: a tenant or ACL filter applied on the server side, never chosen by the client, keeps users from retrieving each other's documents (Stage 6 and M5).

`similarity_top_k` is a recall knob. Too low and the answer's chunk is not retrieved; too high and the prompt fills with noise and cost rises. Retrieve generously (10-20) when a reranker follows, and narrowly (2-5) when chunks go straight to the LLM.

### 3.6 Node Postprocessors

Postprocessors run between retrieval and synthesis. Each receives the list of `NodeWithScore` and returns a new list, in the order you give them.

```python
from llama_index.core.postprocessor import SimilarityPostprocessor


def make_query_engine(vector_index, top_k=3, category=None, cutoff=0.05):
    return vector_index.as_query_engine(
        similarity_top_k=top_k,
        filters=category_filter(category),
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=cutoff)],
        response_mode="compact",
    )
```

| Postprocessor | Does | Note |
| --- | --- | --- |
| `SimilarityPostprocessor(similarity_cutoff=x)` | Drops nodes below a score | Score scales differ per embedding model; calibrate `x` per model. |
| `KeywordNodePostprocessor(required_keywords=..., exclude_keywords=...)` | Keeps or drops by keyword | Needs `spacy`. |
| `MetadataReplacementPostProcessor(target_metadata_key="window")` | Replaces node text with a metadata field | Pairs with `SentenceWindowNodeParser`. |
| `PrevNextNodePostprocessor(docstore=..., num_nodes=1)` | Adds neighbouring chunks | Uses `PREVIOUS` / `NEXT` relationships; needs the docstore. |
| `LongContextReorder()` | Puts the best nodes at the start and end of the list | Models attend less to the middle of long prompts. |
| `FixedRecencyPostprocessor` / `TimeWeightedPostprocessor` | Prefers newer nodes by a date field | For changelogs, news, tickets. |
| `PIINodePostprocessor` / `NERPIINodePostprocessor` | Masks personal data before the LLM sees it | The first uses an LLM, the second a NER model. |
| `SentenceTransformerRerank`, `LLMRerank` | Reorders with a cross-encoder or an LLM | Stage 4 covers reranking in depth. |

Order matters: filter cheaply first (similarity cutoff), then do expensive work (reranking) on fewer nodes, then reshape (window replacement, reordering) last.

```python
engine = index.as_query_engine(
    similarity_top_k=12,
    node_postprocessors=[
        SimilarityPostprocessor(similarity_cutoff=0.2),
        MetadataReplacementPostProcessor(target_metadata_key="window"),
        LongContextReorder(),
    ],
)
```

A custom postprocessor subclasses `BaseNodePostprocessor` and implements `_postprocess_nodes`:

```python
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle


class OnePerFile(BaseNodePostprocessor):
    """Keep only the best-scoring chunk from each source file."""

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        seen: set[str] = set()
        kept: list[NodeWithScore] = []
        for hit in sorted(nodes, key=lambda n: n.score or 0.0, reverse=True):
            key = hit.node.metadata.get("file_name", hit.node.node_id)
            if key not in seen:
                seen.add(key)
                kept.append(hit)
        return kept
```

### 3.7 Response Synthesizers and Response Modes

The synthesizer turns the final nodes into an answer. `response_mode` decides how many LLM calls that takes and how context is packed.

| `response_mode` | How it works | LLM calls | Use it for |
| --- | --- | --- | --- |
| `compact` (default) | Packs as many chunks as fit into each prompt, then refines across prompts | Usually 1 | General Q&A |
| `refine` | One call per chunk; each call refines the previous answer | One per chunk | Answers that must consider every chunk in order |
| `tree_summarize` | Summarises groups of chunks, then summarises the summaries | Logarithmic in chunk count | Summaries over many chunks |
| `simple_summarize` | Truncates all chunks into one prompt | 1 | Fast and lossy |
| `accumulate` / `compact_accumulate` | Answers per chunk and concatenates the answers | One per chunk (or per packed prompt) | "List every X across these sources" |
| `generation` | Ignores the context and asks the LLM directly | 1 | Baselines; checking how much retrieval helps |
| `no_text` | Retrieves, skips the LLM; `response.response` is empty | 0 | Retrieval debugging and evaluation |
| `context_only` | Returns the concatenated context as the response | 0 | Feeding context to your own prompt |

```mermaid
sequenceDiagram
    participant S as Synthesizer
    participant PH as PromptHelper
    participant L as LLM
    Note over S,L: compact: pack first, refine only on overflow
    S->>PH: repack([n1, n2, n3, n4], text_qa_template)
    PH-->>S: chunk A = n1+n2+n3, chunk B = n4
    S->>L: text_qa_template(chunk A, question)
    L-->>S: answer v1
    S->>L: refine_template(answer v1, chunk B, question)
    L-->>S: answer v2 (final)
```

To combine components explicitly instead of through `as_query_engine`:

```python
from llama_index.core import get_response_synthesizer
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever

engine = RetrieverQueryEngine(
    retriever=VectorIndexRetriever(index=index, similarity_top_k=4),
    response_synthesizer=get_response_synthesizer(response_mode="tree_summarize"),
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.1)],
)
```

`no_text` is the most useful mode in tests: it proves what was retrieved without any LLM. The starter's `MockLLM` gives a similar view, because it echoes the filled prompt; `tests/test_index.py::test_mock_llm_answer_contains_retrieved_context` asserts that `"30 days"` from `expenses.md` reached the prompt.

### 3.8 Inspecting and Customizing Prompts

Every prompt a query engine uses is reachable by name:

```python
engine = index.as_query_engine()
print(list(engine.get_prompts()))
# ['response_synthesizer:text_qa_template',
#  'response_synthesizer:refine_template',
#  'response_synthesizer:chat_content_qa_template',
#  'response_synthesizer:chat_content_refine_template']
```

The default question-answering prompt is visible in the starter's CLI output, because the mock LLM echoes it: a `Context information is below.` header, the chunks between dashed lines, an instruction to answer from the context and not prior knowledge, then `Query:` and `Answer:`.

Replace a prompt with `update_prompts`. The template must keep the variables the synthesizer fills (`{context_str}` and `{query_str}` for QA; `{existing_answer}` as well for refine):

```python
from llama_index.core import PromptTemplate

qa = PromptTemplate(
    "You answer questions about company policy.\n"
    "Use only the context below. If the answer is not there, say \"I don't know\".\n"
    "Cite the file name of each fact in brackets.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)
engine.update_prompts({"response_synthesizer:text_qa_template": qa})
```

That template asks for file names, which only works if the file name reaches the prompt. `SimpleDirectoryReader` excludes `file_name` from LLM metadata by default (2.2), so remove it from `excluded_llm_metadata_keys` on each document before ingestion when you want citations in the answer text.

Chat models receive prompts as messages. For them, `ChatPromptTemplate.from_messages([("system", ...), ("user", ...)])` gives you separate system and user parts, and the synthesizer uses the `chat_content_*` templates.

### 3.9 Other Index Types

`VectorStoreIndex` covers most needs. The others solve specific problems:

| Index | Retrieval | Build cost | Use it for |
| --- | --- | --- | --- |
| `VectorStoreIndex` | Embedding similarity, top-k | One embedding per node | Most Q&A |
| `SummaryIndex` | Returns every node (or filters by embedding / LLM) | None | Summarising a small set of documents completely |
| `DocumentSummaryIndex` | Picks documents by an LLM-written summary, then returns their nodes | One LLM call per document | Routing to the right document among many similar ones |
| `KeywordTableIndex` | Keyword lookup (LLM-extracted or regex/RAKE) | One LLM call per node (LLM variant) | Exact-term lookup without embeddings |
| `TreeIndex` | Walks a tree of summaries from the root | LLM calls to build summaries | Hierarchical summarisation; rarely the best choice today |
| `PropertyGraphIndex` | Graph traversal plus vector search over entities and relations | LLM calls to extract triples | Multi-hop questions over connected entities (M2) |

```python
from llama_index.core import SummaryIndex

summary_engine = SummaryIndex.from_documents(documents).as_query_engine(
    response_mode="tree_summarize"
)
print(summary_engine.query("Summarise our deployment rules."))
```

A `SummaryIndex` sends every node to the LLM, so it is accurate for "summarise all of this" and wasteful for a point question. Stage 4 shows how a router chooses between a summary engine and a vector engine per question.

### 3.10 Chat Engines and Memory

A query engine is stateless: every question stands alone. A chat engine keeps a conversation history and uses it to interpret follow-ups such as "and for contractors?".

```python
chat = index.as_chat_engine(chat_mode="condense_plus_context", similarity_top_k=3)

print(chat.chat("How many sick days do I get?"))
print(chat.chat("And when do I need a doctor's note?"))  # "I" and the topic come from history
print(len(chat.chat_history))                            # 4 messages
chat.reset()
```

| `chat_mode` | Per turn | Strength | Weakness |
| --- | --- | --- | --- |
| `simple` | LLM only, no retrieval | Cheapest | Not grounded |
| `context` | Retrieve with the raw user message, answer with history + context | Simple, one LLM call | Follow-ups like "and that one?" retrieve poorly |
| `condense_question` | Rewrite the message into a standalone question, then run the query engine | Good retrieval on follow-ups | Loses conversational nuance in the answer |
| `condense_plus_context` | Rewrite for retrieval, then answer with history + context | Best default for RAG chat | Two LLM calls per turn |
| `react`, `openai`, `best` | Build an agent around the query engine | Tool use | Superseded by the workflow agents of Stage 5 |

```mermaid
sequenceDiagram
    participant U as User
    participant CE as CondensePlusContextChatEngine
    participant L as LLM
    participant R as Retriever
    U->>CE: "And when do I need a doctor's note?"
    CE->>L: condense(history, message)
    L-->>CE: "When is a doctor's note required for sick leave?"
    CE->>R: retrieve(standalone question)
    R-->>CE: nodes
    CE->>L: system prompt + context + history + message
    L-->>CE: answer
    CE-->>U: answer (history updated)
```

History is held in a memory object, by default a token-limited buffer. For a web service, keep one chat engine (or one memory) per conversation id, store the messages in a database or Redis between requests, and cap the token budget so long conversations do not overflow the context window. Stage 5 covers the newer `Memory` class used by agents.

### 3.11 Streaming and Async

Streaming returns tokens as the LLM produces them, which cuts perceived latency from seconds to the time of the first token.

```python
engine = index.as_query_engine(streaming=True, similarity_top_k=3)
streaming_response = engine.query("When are deploys frozen?")
for token in streaming_response.response_gen:
    print(token, end="", flush=True)
print(streaming_response.source_nodes[0].node.metadata["file_name"])
```

Every engine has async methods (`aquery`, `achat`, `astream_chat`, `aretrieve`). In an async web framework use them, so one worker serves many requests while waiting on network I/O:

```python
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()


@app.post("/stream")
async def stream(body: QueryIn, request: Request) -> StreamingResponse:
    rag: RagService = request.app.state.rag
    engine = rag.index.as_query_engine(streaming=True, similarity_top_k=body.top_k)
    result = await engine.aquery(body.question)

    async def tokens():
        async for token in result.async_response_gen():
            yield token

    return StreamingResponse(tokens(), media_type="text/plain")
```

| Calling style | Where it fits | Watch out for |
| --- | --- | --- |
| `engine.query()` in a sync FastAPI handler | Simple services | Runs in FastAPI's threadpool (40 threads by default), which caps concurrency |
| `await engine.aquery()` in an async handler | I/O-bound services with many concurrent users | A sync integration inside (some vector store clients) still blocks the event loop |
| `streaming=True` + `response_gen` / `async_response_gen()` | Chat UIs | Sources are known before the first token; send them first if the UI shows citations |
| `asyncio.gather(*(engine.aquery(q) for q in questions))` | Batch evaluation | Provider rate limits; bound concurrency with a semaphore |

### 3.12 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Loading a persisted index with a different embed model | No error; irrelevant results, or a dimension error from the vector store | Store the model name with the index; set `Settings.embed_model` before `load_index_from_storage`. |
| Several indexes persisted into one folder | `ValueError` asking for an `index_id` when loading | Call `index.set_index_id("name")` before persisting; pass `index_id=` when loading. |
| Using `from_documents` on pre-embedded nodes' documents | Everything is parsed and embedded twice | Build with `VectorStoreIndex(nodes=nodes)`. |
| Expecting `refresh_ref_docs` to remove deleted files | Answers cite documents that no longer exist | Diff `ref_doc_info` against the source and call `delete_ref_doc`. |
| A filter operator the store does not support | `NotImplementedError` or a store-specific error at query time | Check the integration's supported operators; flatten complex filters. |
| A fixed `similarity_cutoff` copied from another model | Every node filtered out: `Empty Response` | Calibrate the cutoff on your embedding model's score distribution. |
| Custom prompt missing `{context_str}` or `{query_str}` | `KeyError` or answers that ignore the context | Keep every variable the template slot requires. |
| `refine` mode with `top_k=20` | Slow, expensive answers (20 sequential LLM calls) | Use `compact`, or rerank down to fewer nodes. |
| One shared chat engine for all users | Users see each other's conversation context | One memory per conversation id. |
| Sync `query()` inside `async def` handlers | Throughput collapses under load; event loop blocked | Use `aquery()` in async handlers, or keep handlers sync. |
| `SummaryIndex` for point questions | High cost and latency per question | Route point questions to a vector index (Stage 4). |

### 3.13 Best Practices

- Debug retrieval with `as_retriever()` or `response_mode="no_text"` before touching prompts: most bad answers are bad context.
- Build indexes from pre-embedded nodes when an ingestion pipeline already ran: it avoids paying for embeddings twice.
- Persist or externalise the index and load it at start-up: start-up time and cost stop depending on corpus size.
- Keep collection names versioned by embedding model: migrations become side-by-side instead of in-place.
- Apply tenant and ACL filters on the server: the client must never choose its own security filter.
- Retrieve wide, then narrow with postprocessors: recall is fixed at retrieval time, precision can be improved afterwards.
- Return `source_nodes` with every answer: users can verify, and you can debug.
- Use `compact` by default and switch modes deliberately: the mode decides the number of LLM calls.
- Use async engines in async servers: one worker can then overlap many network waits.

### 3.14 Hands-on Exercise

Persist the starter index at build time and load it at start-up.

1. Add a `python -m app.build_index` module that calls `RagService.from_directory()` and then `index.persist(service.index, Path("storage"))`.
2. Change the lifespan in `app/main.py` so it calls `index.load(Path("storage"))` when `storage/docstore.json` exists, and falls back to `RagService.from_directory()` otherwise. Call `config.configure()` before loading, because the loaded index needs the same embedding model.
3. Add a `/stream` endpoint (3.11) and a test with `TestClient` that reads the streamed body and checks it contains `"Friday 15:00"` for the question "When are deploys frozen?".

Expected: `/health` reports the same node count with and without `storage/`, and the existing persistence test (`tests/test_index.py::test_persist_and_reload_round_trip`) shows the load path. `storage/` is already in `.gitignore`.

[Back to top ⤴️](#-table-of-contents)

---

## 4. Stage 4: Advanced Retrieval: Routing, Hybrid Search & Reranking

This stage moves past single top-k vector search. It covers routing questions to the right engine, decomposing complex questions, combining keyword and vector retrieval, reranking, merging hierarchical chunks and rewriting queries. It assumes Stages 2 and 3.

Topics in this stage:

- `RouterQueryEngine` with LLM and embedding selectors: send "summarise" questions to a `SummaryIndex` engine and point questions to a vector engine.
- `SubQuestionQueryEngine`: split a comparison question into one sub-question per source and merge the answers.
- Hybrid retrieval: BM25 (`llama-index-retrievers-bm25`) plus vector search, merged by `QueryFusionRetriever` with reciprocal rank fusion.
- Reranking with `SentenceTransformerRerank` (cross-encoder) and `LLMRerank`, and how to size `similarity_top_k` before and `top_n` after.
- `AutoMergingRetriever` over `HierarchicalNodeParser` output (Stage 2.6).
- Query transformations: HyDE, multi-query generation, and step-back prompting.

[Back to top ⤴️](#-table-of-contents)

---

## 5. Stage 5: Agents, Tools & Workflows

This stage turns query engines into tools that an agent can call, and introduces Workflows, the event-driven runtime that agents are built on. It assumes Stage 3.

Topics in this stage:

- `FunctionTool.from_defaults` and `QueryEngineTool`: exposing Python functions and indexes as tools with typed signatures.
- `FunctionAgent` and `ReActAgent` from `llama_index.core.agent.workflow`; streaming agent events.
- `AgentWorkflow` for multi-agent hand-offs.
- Memory for agents: short-term chat history and long-term memory blocks.
- `Workflow`, `@step`, custom `Event` classes, `Context` state, branching, loops and parallel steps.
- Human-in-the-loop with input-required events, and resuming a paused run.

[Back to top ⤴️](#-table-of-contents)

---

## 6. Stage 6: Evaluation, Observability & Production Deployment

This stage makes a RAG service measurable and operable: evaluation datasets, tracing, cost control, security and deployment. It assumes Stages 3 to 5.

Topics in this stage:

- Response evaluation with `FaithfulnessEvaluator`, `RelevancyEvaluator` and `CorrectnessEvaluator`; retrieval evaluation with hit rate and MRR via `RetrieverEvaluator`.
- Generating question sets from your corpus, and running evaluations in CI.
- The instrumentation module (spans and events), OpenTelemetry export, and the older `CallbackManager`.
- Token counting, latency budgets and caching.
- Document-level access control with server-side metadata filters; tenant isolation; PII redaction before embedding.
- Resilient fallbacks when the LLM or the vector store fails.
- Async batch ingestion and container deployment of the starter (the `Dockerfile` in this repo).

[Back to top ⤴️](#-table-of-contents)

---

## M1. Masterclass: Workflows Internals and Event-Driven Orchestration

How the Workflows engine dispatches events to steps, runs steps concurrently, stores state in `Context`, streams events to callers, and serialises a run so it can be resumed. Includes a complete multi-step research workflow and a comparison with LangGraph and plain `asyncio`.

[Back to top ⤴️](#-table-of-contents)

---

## M2. Masterclass: Property Graphs and GraphRAG

`PropertyGraphIndex`, entity and relation extraction with schema-guided extractors, graph stores (in-memory and Neo4j), the vector-plus-graph retrievers, and when graph retrieval beats chunk retrieval on multi-hop questions.

[Back to top ⤴️](#-table-of-contents)

---

## M3. Masterclass: Hybrid Retrieval and Reranking at Scale

Score normalisation and reciprocal rank fusion, native hybrid search in Qdrant, pgvector and Elasticsearch, reranker latency budgets, and tuning `top_k` / `top_n` with measurements instead of guesses.

[Back to top ⤴️](#-table-of-contents)

---

## M4. Masterclass: Evaluation-Driven RAG Development

Building a golden question set, synthetic question generation, retrieval and answer metrics, LLM-as-judge pitfalls, and a CI gate that fails a pull request when retrieval hit rate drops.

[Back to top ⤴️](#-table-of-contents)

---

## M5. Masterclass: Flagship Blueprint: A Multi-Tenant Document Q&A Platform

An end-to-end build on top of the starter: per-tenant ingestion jobs with upserts, a Qdrant or pgvector store with tenant filters, hybrid retrieval and reranking, an agent for multi-step questions, streaming API, evaluation in CI, tracing and a container deployment.

[Back to top ⤴️](#-table-of-contents)

---

## 7. Stage 7: Staff LlamaIndex RAG Engineer Interview Handbook & Cheatsheet

Interview questions with full answers grouped into core concepts, internals and performance, architecture and design, and scenario-based debugging, followed by a one-page cheatsheet.

[Back to top ⤴️](#-table-of-contents)

---

## 🧪 Example Projects

| Project | Builds on | What you practise | Stretch goal |
| --- | --- | --- | --- |
| [Starter RAG service](./app) (in this repo) | [Stage 1](#1-stage-1-setup-mental-model--your-first-rag-app), [Stage 2](#2-stage-2-loading-parsing--ingestion-pipelines), [Stage 3](#3-stage-3-indexes-storage-retrieval--query-engines) | `Settings`, custom embedding, `IngestionPipeline`, filters, FastAPI | Persist the index at build time and add a `/stream` endpoint ([3.14](#314-hands-on-exercise)) |
| Docs-site assistant | [2.4](#24-node-parsers-and-text-splitters), [2.8](#28-the-ingestionpipeline-caching-and-deduplication), [3.8](#38-inspecting-and-customizing-prompts) | `MarkdownNodeParser` + `SentenceSplitter`, cached ingestion, citation prompts | Nightly sync that deletes pages removed from the site |
| Support-ticket search | [2.3](#23-loading-data-with-simpledirectoryreader-and-llamahub), [2.2](#22-metadata-and-metadatamode), [3.5](#35-retrievers-and-metadata-filters) | Custom CSV reader, metadata modes, `IN` / `GTE` filters | Show similar resolved tickets next to each answer |
| Policy chat bot | [3.10](#310-chat-engines-and-memory), [3.11](#311-streaming-and-async) | `condense_plus_context` chat, per-session memory, streaming | Store chat history in Redis keyed by session id |
| Codebase Q&A | [2.4](#24-node-parsers-and-text-splitters), [3.3](#33-external-vector-stores) | `CodeSplitter`, Chroma persistence, `from_vector_store` | Incremental re-index on each git commit |
| Research paper summariser | [2.6](#26-sentence-window-and-hierarchical-parsing), [3.7](#37-response-synthesizers-and-response-modes), [3.9](#39-other-index-types) | Sentence windows, `tree_summarize`, `SummaryIndex` | Route summary vs point questions automatically (Stage 4) |
| Multi-tenant knowledge base | [3.3](#33-external-vector-stores), [3.5](#35-retrievers-and-metadata-filters), [M5](#m5-masterclass-flagship-blueprint-a-multi-tenant-document-qa-platform) | pgvector or Qdrant, server-side tenant filters | Per-tenant evaluation dashboards |

## 📝 Cheat Sheets

### CLI / Commands

```bash
# Environment
python3 -m venv .venv && source .venv/bin/activate
pip install "llama-index-core>=0.14,<0.15"
pip install llama-index-llms-openai llama-index-embeddings-openai     # hosted models
pip install llama-index-llms-ollama llama-index-embeddings-huggingface # local models
pip install llama-index-vector-stores-qdrant                           # a vector store
pip show llama-index-core | grep Version
pip list | grep llama-index                                            # every integration and its version

# Starter project
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
pytest -q tests/test_index.py -k filter
ruff check . && ruff format --check .
python -m app.cli "When are deploys frozen?" --category engineering --top-k 2
uvicorn app.main:app --port 8000 --reload
curl -s localhost:8000/health
curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How long is parental leave?", "top_k": 2}'
LLM_BACKEND=openai OPENAI_API_KEY=sk-... python -m app.cli "Summarise the expense policy"
CHUNK_SIZE=256 CHUNK_OVERLAP=32 python -m app.cli "canary rollout"

# Docker
docker build -t learn-llamaindex .
docker run --rm -p 8000:8000 learn-llamaindex
docker run --rm -p 8000:8000 -e LLM_BACKEND=openai -e OPENAI_API_KEY learn-llamaindex
```

### LlamaIndex API Quick Reference

| Task | Code |
| --- | --- |
| Set global models | `Settings.llm = OpenAI(model=..., temperature=0)`; `Settings.embed_model = OpenAIEmbedding(...)` |
| Load a folder | `SimpleDirectoryReader("data", recursive=True, filename_as_id=True).load_data()` |
| Create a document | `Document(text=..., doc_id=..., metadata={...}, excluded_embed_metadata_keys=[...])` |
| Split text | `SentenceSplitter(chunk_size=512, chunk_overlap=64).get_nodes_from_documents(docs)` |
| Split Markdown by heading | `MarkdownNodeParser().get_nodes_from_documents(docs)` |
| Cached, deduplicated ingestion | `IngestionPipeline(transformations=[...], docstore=..., cache=IngestionCache()).run(documents=docs)` |
| Build an index | `VectorStoreIndex.from_documents(docs)` or `VectorStoreIndex(nodes=nodes)` |
| Use an external store | `StorageContext.from_defaults(vector_store=store)`; `VectorStoreIndex.from_vector_store(store)` |
| Persist / load | `index.storage_context.persist("storage")`; `load_index_from_storage(StorageContext.from_defaults(persist_dir="storage"))` |
| Update a document | `index.refresh_ref_docs([doc])`; `index.delete_ref_doc(doc_id, delete_from_docstore=True)` |
| Retrieve only | `index.as_retriever(similarity_top_k=5, filters=MetadataFilters(...)).retrieve(q)` |
| Query | `index.as_query_engine(similarity_top_k=3, response_mode="compact").query(q)` |
| Drop weak matches | `node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.2)]` |
| See sources | `[(n.score, n.node.metadata) for n in response.source_nodes]` |
| Replace the QA prompt | `engine.update_prompts({"response_synthesizer:text_qa_template": PromptTemplate(...)})` |
| Chat | `index.as_chat_engine(chat_mode="condense_plus_context").chat(msg)` |
| Stream | `index.as_query_engine(streaming=True).query(q).response_gen` |
| Async | `await engine.aquery(q)`; `await retriever.aretrieve(q)` |
| Offline tests | `Settings.llm = MockLLM()`; a deterministic `BaseEmbedding` subclass |

## 📚 Resources

- [LlamaIndex Python documentation](https://developers.llamaindex.ai/python/framework/)
- [LlamaIndex Python API reference](https://developers.llamaindex.ai/python/framework-api-reference/)
- [llama_index source repository](https://github.com/run-llama/llama_index)
- [llama_index changelog](https://github.com/run-llama/llama_index/blob/main/CHANGELOG.md)
- [llama-index-core on PyPI](https://pypi.org/project/llama-index-core/)
- [llama-index-workflows on PyPI](https://pypi.org/project/llama-index-workflows/)
- [LlamaIndex blog](https://www.llamaindex.ai/blog)
- [LlamaIndex.TS documentation](https://developers.llamaindex.ai/typescript/framework/)

## 🤝 Contributing

Contributions are welcome. Read the [contributing guide](https://github.com/TheLearningHubOrg/.github/blob/main/CONTRIBUTING.md) and the [code of conduct](https://github.com/TheLearningHubOrg/.github/blob/main/CODE_OF_CONDUCT.md) before you open a pull request. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), which drive the automated changelog.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LlamaIndex](https://www.llamaindex.ai/) and its maintainers
- [FastAPI](https://fastapi.tiangolo.com/) and [Uvicorn](https://www.uvicorn.org/) for the starter's HTTP layer
- [pytest](https://docs.pytest.org/) and [Ruff](https://docs.astral.sh/ruff/) for tests and linting

## 🌐 Connect with me

- [Twitter](https://twitter.com/manthan_ank)
- [LinkedIn](https://www.linkedin.com/in/manthanank)
- [Facebook](https://www.facebook.com/manthanank/)
- [Instagram](https://www.instagram.com/manthan_ank/)
- [YouTube](https://www.youtube.com/@manthanank)
- [GitHub](https://github.com/manthanank)

## ☕ Support

If you like this learning repository and find it useful, consider buying me a coffee or sponsoring me through GitHub Sponsors. Your support helps me keep these guides up to date. Thank you!

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-donate-FFDD00?logo=buymeacoffee&logoColor=000)](https://www.buymeacoffee.com/manthanank)

[![Sponsor Me](https://img.shields.io/badge/Sponsor-GitHub-green?logo=github)](https://github.com/sponsors/manthanank)

---

Show your support by 🌟 the repository.
