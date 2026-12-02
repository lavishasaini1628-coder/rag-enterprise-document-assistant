# Enterprise Documentation & SLA Assistant (RAG)

A document-question-answering application built with Python, Streamlit, Google Gemini, and FAISS. Upload PDF or TXT policy documents, retrieve relevant passages using vector similarity search, and generate answers grounded in those passages.

## Features

- Upload one or more PDF and TXT documents.
- Extract text and split it into overlapping chunks.
- Generate document and query embeddings with Gemini.
- Store vectors in a local in-memory FAISS index.
- Retrieve the top-k most similar chunks for a question.
- Generate a grounded answer with filename and page citations.
- Inspect the retrieved passages and similarity scores.
- Tune chunk size, overlap, and top-k from the sidebar.

## Architecture

`PDF/TXT -> Text extraction -> Chunking -> Gemini embeddings -> FAISS search -> Gemini answer -> Sources`

## Tech stack

- Python
- Streamlit
- Google Gen AI SDK
- Gemini embedding model: `gemini-embedding-001`
- Gemini generation model: `gemini-3.8-flash`
- FAISS
- NumPy
- pypdf

## Requirements

- Python 3.10 or newer
- A Google Gemini API key with access to the selected models
- Internet connection for Gemini API requests

API availability, quotas, model names, and pricing can change. Check the current Google AI documentation before deployment.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/rag-enterprise-doc-assistant.git
cd rag-enterprise-doc-assistant
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

### 5. Use the app

1. Open the local Streamlit URL shown in the terminal.
2. Enter your Gemini API key in the sidebar.
3. Upload `sample_policy.txt` or your own searchable PDF/TXT files.
4. Select **Build knowledge base**.
5. Ask a question, for example: `What is the response SLA for a Severity 1 incident?`
6. Expand **View retrieved source chunks** to inspect the evidence.

## Deploy a public demo on Streamlit Community Cloud

1. Push this project to a GitHub repository that your Streamlit Community Cloud account can access. Keep API keys out of the repository; `.env` and `.streamlit/secrets.toml` are ignored by Git.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app**.
3. Choose the repository and branch, set the app file to `app.py`, and deploy. Community Cloud installs the packages listed in `requirements.txt`.
4. Open the deployed URL and test with a non-sensitive document and your own Gemini API key.

### Public-demo privacy and usage

- The app has no authentication or per-user access controls. Anyone with its public URL can open it.
- A key entered in the app is sent to the hosted app server, then used for Gemini API calls. Enter it only if you trust the deployment; do not put a visitor's key in the repository or deployment secrets.
- Uploaded document text and questions are sent to Google's Gemini API for embeddings and answer generation. Do not upload confidential or regulated data unless its use with both the hosting provider and Google is approved.
- Each visitor is responsible for their own Gemini API access and usage charges. The app does not provide abuse protection, rate limits, or production-grade tenant isolation.
- This setup is for a public demo, not a production enterprise deployment. For sensitive or business use, add authentication, quotas, monitoring, and an approved data-handling design before sharing it.

## Example questions

- What is the response SLA for a Severity 1 incident?
- What is the resolution SLA for Severity 2?
- How long are audit logs retained in hot storage?
- What must happen to PII before analytics ingestion?

## Important implementation notes

- FAISS uses an in-memory index in this demo. The index is rebuilt when the app session builds a knowledge base.
- PDF text extraction works for text-based PDFs. Scanned PDFs need OCR before upload.
- The app sends document text and questions to Google's Gemini API to create embeddings and answers. Do not upload confidential or regulated company documents unless your organization has approved that data processing.
- The model is instructed to answer from retrieved excerpts and say when the answer is not found. This reduces unsupported answers but does not guarantee that hallucinations never occur. Verify important answers against the source document.
- This is a learning/demo project, not a production-ready enterprise security system.

## Project structure

```text
rag-enterprise-doc-assistant/
├── app.py
├── requirements.txt
├── sample_policy.txt
├── .gitignore
└── README.md
```

## Future improvements

- Add OCR for scanned PDFs.
- Persist FAISS indexes between sessions.
- Add automated evaluation for retrieval precision and answer faithfulness.
- Add authentication, access control, and audit logging.
- Add tests for document extraction, chunking, and retrieval.
