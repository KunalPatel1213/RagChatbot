# Local document RAG assistant

Ask questions about local PDF, Word, Excel, and CSV files through either a Rich command-line chat or a Streamlit web UI. The UI also supports persistent chat history, local Hindi/English speech recognition, and spoken answers using voices installed on the user's device.

## Features

- Reads PDF, DOCX, XLSX, XLSM, and CSV files with page, sheet, row, and source metadata.
- Splits text into 500-character chunks with 80-character overlap by default.
- Creates local multilingual embeddings and stores them in a persistent Chroma database.
- Re-indexes changed files incrementally; changing chunk settings triggers re-chunking.
- Answers with Groq `openai/gpt-oss-20b` by default, using retrieved passages and recent conversation turns.
- Replies in the language of the question and supports Hindi, English, and natural code-switching.
- Stores conversations in a local SQLite database so chats can be reopened after restarting the app.
- Records speech in the browser and transcribes it locally with Faster-Whisper. The recorded audio file is temporary and is not saved in chat history.
- Speaks answers through browser/device voices with per-answer voice selection and a stop control. Install Hindi and English voices on the device for the best voice coverage.
- Keeps the CLI available as a lightweight alternative with Rich-formatted output.

## Project layout

```text
rag_app/
  assistant.py    # Grounded prompts, retrieval, and chat-history context
  cli.py          # Rich interactive terminal interface
  config.py       # Environment-backed configuration
  documents.py    # PDF, Word, spreadsheet, and CSV readers plus chunking
  indexing.py     # Local embeddings, Chroma, and incremental indexing
  memory.py       # Persistent SQLite conversations
  voice.py        # Temporary-file local speech transcription
pipeline.py       # CLI entry point
streamlit_app.py # Chat, memory, microphone, and spoken-answer UI
data/
  chroma/         # Created automatically; persistent vector index
  chat_memory.sqlite3 # Created automatically; saved chat history
tests/            # Offline tests for readers, memory, voice, and RAG logic
```

## Setup

Use the project's virtual environment in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Add your Groq API key to `.env`; do not commit or share the file. The `.gitignore` excludes it, the vector index, and the chat database. The Groq model call sends the question, retrieved passages, and the configured recent chat history to Groq.

On first use, the local embedding model and the selected Whisper model are downloaded. The Whisper model runs on the CPU by default. Audio is transcribed locally; only the resulting question text is sent to Groq. Spoken answers use the browser/device voice engine, so available voices and their offline behavior depend on the operating system and browser.

## Run the Streamlit UI

```powershell
python -m streamlit run streamlit_app.py
```

The chat opens with the sidebar collapsed to leave more room on smaller screens; open it to create or switch chats, choose the spoken-answer language, rebuild the document index, or clear all saved memory. The UI adjusts spacing and controls for mobile screens and shows searchable file counts by PDF, Excel, Word, and CSV. Type in the chat box or tap the microphone beside its send button to record and submit a question. For mixed Hindi and English, leave the microphone language on **Auto-detect**.

Saved chats are local to this machine in `data/chat_memory.sqlite3`. The latest 10 turns from the selected chat are included as context on the next question; the full chat remains available in the UI. **Clear saved memory** removes all chats after a confirmation. Raw microphone audio is not retained. The browser requires a user to grant microphone permission; the app cannot approve that permission automatically. For better Hindi playback, install a Hindi speech voice in the operating system and select it under an answer.

## Run the command-line interface

```powershell
python pipeline.py
python pipeline.py --documents .\documents
python pipeline.py --once "Summarize the main topics in these documents"
python pipeline.py --rebuild
```

The default document directory is the project root, so the sample PDF, DOCX, and XLSX files in this workspace are included. `--rebuild` recreates the vector collection. The Streamlit UI and CLI share the same vector index and document readers; the SQLite chat history is used by the Streamlit UI.

## Configuration

Set values in `.env` or the process environment:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Required | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat model; choose an ID enabled for your Groq account |
| `RAG_DOCUMENTS_DIR` | Project root | Directory scanned for supported documents |
| `RAG_CHROMA_DIR` | `data/chroma` | Persistent vector-index directory |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Local text-embedding model |
| `RAG_EMBEDDING_DEVICE` | `cpu` | Embedding device, e.g. `cpu` or `cuda` |
| `RAG_CHUNK_SIZE` | `500` | Maximum chunk size in characters |
| `RAG_CHUNK_OVERLAP` | `80` | Overlap between chunks |
| `RAG_TOP_K` | `5` | Maximum retrieved chunks |
| `RAG_SCORE_THRESHOLD` | `0.15` | Minimum relevance score for using context |
| `RAG_MEMORY_DB` | `data/chat_memory.sqlite3` | Local chat-history database |
| `RAG_HISTORY_TURNS` | `10` | Recent conversation turns used as model context |
| `RAG_WHISPER_MODEL` | `small` | Local Faster-Whisper model; `base` is lighter, `medium` may transcribe more accurately but is slower |

Excel rows are converted to header-labelled text while retaining sheet and row details. PDF page numbers and source file paths are included with retrieved answers.

## Tests

```powershell
python -m unittest discover -s tests -v
```
