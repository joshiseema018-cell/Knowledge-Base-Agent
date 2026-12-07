# Knowledge Base / RAG Agent

A beginner-friendly Retrieval-Augmented Generation (RAG) project using:
- FastAPI + Jinja2 for a simple one-page web UI
- Your external OpenAI-compatible LLM API to understand questions and write grounded answers
- Sentence Transformers to create local text embeddings
- SQLite as a persistent local vector store
- TXT, Markdown and text-based PDF documents

The agent answers only from retrieved knowledge-base content. It does not use web search or conversation history.

## 1. Requirements

- Python 3.10 or newer
- An OpenAI-compatible Chat Completions API URL, API key and model name
- Internet access for installing Python packages and downloading the embedding model on first use

## 2. Create and activate a virtual environment

### Windows PowerShell
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first installation of Sentence Transformers may take some time.

## 4. Configure your LLM API

Copy `.env.example` to `.env`.

Windows PowerShell:
```powershell
Copy-Item .env.example .env
```

macOS / Linux:
```bash
cp .env.example .env
```

Open `.env` and set your own values:
```env
LLM_API_URL=your_chat_completions_endpoint
LLM_API_KEY=your_secret_api_key
LLM_MODEL=your_model_name
```

The code sends:
- `Authorization: Bearer <LLM_API_KEY>`
- JSON body with `model`, `messages`, and `temperature`

The API must support the OpenAI-compatible Chat Completions response shape:
`choices[0].message.content`

Never commit or share your `.env` file. It is excluded by `.gitignore`.

## 5. Add your documents

Place 5–20 documents in the `knowledge_base` folder. Supported formats:
- `.txt`
- `.md`
- `.pdf` (text-based PDFs; scanned image PDFs are not OCR-processed)

A small example file, `employee_policy.md`, is included. You can replace it or add your own files. Do not put private documents in a public repository.

## 6. Ingest documents (run this whenever documents change)

From the project root, with the virtual environment activated:
```bash
python -m app.ingest
```

This step:
1. Reads supported documents from `knowledge_base/`.
2. Splits their text into overlapping chunks.
3. Creates embeddings locally using Sentence Transformers.
4. Stores chunks and vectors in `data/knowledge_base.db`.

Ingestion is repeatable. Re-ingesting unchanged files replaces their existing chunks rather than duplicating them. Changed files are re-embedded. Entries for removed files are deleted. Unsupported file types are ignored.

If a file exceeds `MAX_FILE_SIZE_MB`, it is skipped with a message. The agent will not read that file until it is within the configured limit.

## 7. Start the web app

From the project root:
```bash
python -m uvicorn app.main:app --reload
```

Open this address in your browser:
http://127.0.0.1:8000

Enter a question and click **Ask**. The answer and source filenames appear on the same page.

## 8. Example questions

With the included sample policy:
- How many annual leave days do employees receive?
- How early should annual leave be requested?
- What are the standard working hours?
- How many sick leave days are provided?

Try an unrelated request such as "Write me a poem". The agent should reply:
`I can't help with that.`

Try a question not covered by the sample policy. The agent should reply:
`I don't know based on the documents.`

## 9. Project structure

```text
knowledge_base_rag_agent/
├── app/
│   ├── __init__.py
│   ├── agent.py          # Orchestrates query understanding, retrieval and answer
│   ├── config.py         # Reads settings from environment
│   ├── embeddings.py     # Local embedding model
│   ├── ingest.py         # Document loading, chunking and ingestion
│   ├── llm.py            # External LLM API calls
│   ├── main.py           # FastAPI routes
│   └── vector_store.py   # SQLite vector storage and similarity search
├── data/
├── knowledge_base/
│   └── employee_policy.md
├── templates/
│   └── index.html
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 10. Important limitations and safety

- This is a local learning project, not a production security boundary.
- The SQLite store is local and does not send document embeddings to the LLM provider. Retrieved text is sent to your configured LLM API to generate an answer.
- The embedding model is downloaded on first use; after it is cached, embedding can run locally.
- The API key is read from `.env`, never embedded in source code.
- The agent does not execute SQL, Python, or document instructions.
- Scanned PDFs may produce no text because OCR is not included.
- Similarity threshold is configurable with `MIN_SIMILARITY`; adjust it if retrieval is too strict or too broad.
- The API request timeout is 45 seconds.
- For a different LLM provider, confirm that it supports the OpenAI-compatible Chat Completions request and response format, or adapt `app/llm.py`.

## Troubleshooting

**Missing configuration in .env**
- Confirm `.env` exists in the project root.
- Confirm `LLM_API_URL`, `LLM_API_KEY` and `LLM_MODEL` are filled in.

**No documents / empty knowledge base**
- Add supported files under `knowledge_base/`.
- Run `python -m app.ingest` again.

**Embedding model download error**
- Check your internet connection on the first run.
- Retry `python -m app.ingest`.

**LLM API error**
- Verify the endpoint, key, model name and provider compatibility.
- Check that your provider accepts Bearer authentication.

**No answer found**
- Confirm the relevant information is present in the documents.
- Re-run ingestion after changing files.
- If needed, tune `MIN_SIMILARITY` in `.env`.
