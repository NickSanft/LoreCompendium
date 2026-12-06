# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Lore Compendium is a Discord bot that lets users query local documents using RAG (Retrieval-Augmented Generation). Everything runs locally via Ollama — no cloud AI services.

## Running the Bot

```bash
# Activate virtual environment (Windows)
.venv\Scripts\activate

# Activate virtual environment (Mac/Linux)
source .venv/bin/activate

# Run the bot (runs Ollama pre-flight check before connecting)
python discord_main.py

# Run document engine in isolation (for testing RAG queries)
python document_engine.py
```

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run interactive config wizard (creates config.json)
python config_wizard.py

# Pull required Ollama models
cd modelfiles
ollama create -f gpt-oss-20b-modelfile.txt gpt-oss
ollama create -f llama3.2-modelfile.txt llama3.2
ollama pull mxbai-embed-large
```

Ollama must be running (`ollama serve`) before starting the bot. On startup, `discord_main.py` calls `check_ollama_health()` from `lore_utils.py` to verify Ollama is reachable and all configured models are installed; it exits with a clear error message if not.

## Configuration

`config.json` (not committed) controls all runtime settings:

```json
{
  "discord_bot_token": "...",
  "role_description": "Bot personality prompt",
  "thinking_ollama_model": "gpt-oss",
  "fast_ollama_model": "llama3.2",
  "embedding_model": "mxbai-embed-large"
}
```

Constants are loaded at module import time in `lore_utils.py`. `config.json` is resolved relative to `lore_utils.py`'s location, so the bot can be started from any working directory. Adding new config keys requires updating that file.

## Architecture

There are two separate LangGraph workflows:

### 1. RAG Pipeline (`document_engine.py`)
Triggered by the `/lore` slash command. Runs: `retrieve → grade_documents → [generate_rag | transform_query]`

- **retrieve**: Fetches top-k docs via MMR from ChromaDB
- **grade_documents**: Batches all retrieved docs through `fast_llm` to filter irrelevant ones
- **transform_query**: Rewrites the query with `fast_llm` if no relevant docs found (up to 3 retries)
- **generate_rag**: Formats context with source citations and streams answer from `thinking_llm`

### 2. Conversational Agent (`conversation.py`)
Triggered by DMs or @mentions. Uses a `create_react_agent` ReAct agent with `MemorySaver` checkpointer for per-user conversation history keyed by Discord username. The `search_documents` tool delegates to `document_engine.query_documents()`. Its description is set dynamically from `SYSTEM_DESCRIPTION` so the LLM knows when to invoke it.

### Discord Commands
- `/lore <query>` — RAG document search
- `/status` — List indexed documents
- `/reindex` — Force re-queue all input files through the ingestion worker
- `/help` — Show all commands
- DM or @mention — Conversational mode with per-user memory

### Document Ingestion
`initialize_vectorstore()` in `document_engine.py`:
1. Compares `chroma_store/indexed_files.txt` manifest (JSON with mtime/size) against `input/` folder
2. Parallel-loads new/changed files via `ProcessPoolExecutor`
3. Splits into 1000-char chunks (200 overlap) and embeds via `mxbai-embed-large`
4. Starts a `watchdog` observer + background daemon thread for live sync

Called automatically in background on bot startup via `asyncio.create_task()`. `trigger_reindex()` re-queues all existing input files through the same background worker.

### Key Files
- `discord_main.py` — Discord event handlers, slash commands, message chunking (2000-char Discord limit)
- `document_engine.py` — LangGraph RAG workflow + document ingestion/sync engine
- `conversation.py` — LangGraph ReAct conversational agent
- `lore_utils.py` — Config loader, `MessageSource` enum, global constants, `check_ollama_health()`
- `chroma_store.py` — Constants only (`CHROMA_DB_PATH`, `CHROMA_COLLECTION_NAME`)

### Data Storage
- `chroma_store/` — Persisted ChromaDB vector store (collection: `word_docs_rag`)
- `chroma_store/indexed_files.txt` — JSON manifest tracking indexed file paths with mtime/size signatures
- `input/` — Drop documents here; supported: `.docx`, `.pdf`, `.xlsx`, `.csv`, `.txt`, `.md`
