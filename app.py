import io
import logging
import re
import time
from typing import Dict, List

import faiss
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# -------------------- App configuration --------------------
st.set_page_config(
    page_title="Enterprise Documentation & SLA Assistant",
    page_icon="📚",
    layout="wide",
)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.8-flash"
EMBEDDING_DIMENSION = 768
DEFAULT_CHUNK_SIZE = 900
DEFAULT_OVERLAP = 150


# -------------------- Document processing --------------------
def extract_pages(uploaded_file) -> List[Dict]:
    """Extract text while keeping the original page number."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"text": text, "page": page_number})
        return pages

    if name.endswith(".txt"):
        text = raw.decode("utf-8", errors="replace")
        return [{"text": text, "page": 1}] if text.strip() else []

    raise ValueError("Please upload a PDF or TXT file.")


def split_text(pages: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    """Split page text into overlapping chunks without losing page metadata."""
    chunks = []
    for item in pages:
        text = re.sub(r"\s+", " ", item["text"]).strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Prefer ending at a word boundary.
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start + chunk_size // 2:
                    end = boundary

            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": item["page"]})

            if end >= len(text):
                break
            start = max(end - overlap, start + 1)

    return chunks


# -------------------- Gemini and FAISS --------------------
def embed_texts(client, texts: List[str], task_type: str) -> np.ndarray:
    """Create Gemini embeddings. Each text is embedded separately for predictable batching."""
    vectors = []
    for text in texts:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )
        vectors.append(response.embeddings[0].values)

    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix


def build_search_index(client, chunks: List[Dict]):
    vectors = embed_texts(
        client,
        [chunk["text"] for chunk in chunks],
        task_type="RETRIEVAL_DOCUMENT",
    )
    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(vectors)
    return index


def retrieve_chunks(client, question: str, index, chunks: List[Dict], top_k: int):
    query_vector = embed_texts(
        client, [question], task_type="RETRIEVAL_QUERY"
    )
    scores, indices = index.search(query_vector, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append({
                **chunks[int(idx)],
                "score": float(score),
                "chunk_id": int(idx) + 1,
            })
    return results



def generate_answer(client, question: str, retrieved: List[Dict]) -> str:
    """Generate answers with automatic retry for temporary Gemini errors."""

    context_parts = []

    for item in retrieved:
        context_parts.append(
            f"[Source: {item['file_name']}, page {item['page']}, "
            f"chunk {item['chunk_id']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an enterprise documentation assistant.
Answer using ONLY the supplied document excerpts.
If the answer is missing, say:
"I couldn't find this information in the uploaded document."
Do not invent facts.
Cite sources using [Source: filename, page N].

DOCUMENT EXCERPTS:
{context}

USER QUESTION:
{question}

Give a clear, concise answer with source citations.
"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )

            return response.text or "The model returned an empty response."

        except Exception as exc:
            error = str(exc)

            if ("503" in error or "UNAVAILABLE" in error) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue

            raise

    return response.text or "The model returned an empty response."


# -------------------- Streamlit interface --------------------
st.title("📚 Enterprise Documentation & SLA Assistant")
st.caption(
    "A Retrieval-Augmented Generation (RAG) application for asking "
    "questions about policy and technical documents."
)

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Google Gemini API key",
        type="password",
        help=(
            "This key is sent to the app server and used to call Gemini. "
            "Only enter it on a deployment you trust."
        ),
    )
    st.caption(
        "Uploaded document text and questions are sent to Google Gemini. "
        "Anyone with this app's public URL can open it."
    )
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Chunk size", 300, 1500, DEFAULT_CHUNK_SIZE, 100)
    overlap = st.slider("Chunk overlap", 0, 300, DEFAULT_OVERLAP, 25)
    top_k = st.slider("Retrieved chunks (top-k)", 1, 8, 3)

    build_clicked = st.button(
        "Build knowledge base",
        type="primary",
        use_container_width=True,
        disabled=not (api_key and uploaded_files),
    )

if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if build_clicked:
    try:
        client = genai.Client(api_key=api_key)
        all_chunks = []

        with st.spinner("Reading documents and creating text chunks..."):
            for uploaded in uploaded_files:
                pages = extract_pages(uploaded)
                document_chunks = split_text(pages, chunk_size, overlap)
                for chunk in document_chunks:
                    chunk["file_name"] = uploaded.name
                all_chunks.extend(document_chunks)

        if not all_chunks:
            st.error(
                "No readable text was found. If this is a scanned PDF, "
                "run OCR on it first and upload a searchable PDF or TXT file."
            )
        else:
            with st.spinner(
                f"Creating embeddings and indexing {len(all_chunks)} chunks..."
            ):
                search_index = build_search_index(client, all_chunks)

            st.session_state.knowledge_base = {
                "client": client,
                "index": search_index,
                "chunks": all_chunks,
                "file_names": [f.name for f in uploaded_files],
            }
            st.session_state.messages = []
            st.success(
                f"Knowledge base ready: {len(uploaded_files)} document(s), "
                f"{len(all_chunks)} chunks."
            )
    except Exception as exc:
        logger.exception("Could not build the knowledge base")
        st.error(
            "Could not build the knowledge base "
            f"({type(exc).__name__}). Check the app logs for details."
        )
        st.info(
            "Check your API key, internet connection, Gemini API access, "
            "and installed package versions."
        )

knowledge_base = st.session_state.knowledge_base

if knowledge_base:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Ask your documents")
        question = st.text_input(
            "Enter a question",
            placeholder="Example: What is the response SLA for a critical incident?",
        )
        ask_clicked = st.button("Ask question", type="primary")
    with right:
        st.subheader("Knowledge base")
        st.metric("Indexed chunks", len(knowledge_base["chunks"]))
        st.caption("Files: " + ", ".join(knowledge_base["file_names"]))

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Searching documents and generating an answer..."):
                    retrieved = retrieve_chunks(
                        knowledge_base["client"],
                        question.strip(),
                        knowledge_base["index"],
                        knowledge_base["chunks"],
                        top_k,
                    )
                    answer = generate_answer(
                        knowledge_base["client"], question.strip(), retrieved
                    )

                st.session_state.messages.append({
                    "question": question.strip(),
                    "answer": answer,
                    "sources": retrieved,
                })
            except Exception as exc:
                logger.exception("Could not answer the question")
                st.error(
                    f"Could not answer the question ({type(exc).__name__}). "
                    "Check the app logs for details."
                )

    for number, message in enumerate(reversed(st.session_state.messages), start=1):
        with st.container(border=True):
            st.markdown(f"**Question:** {message['question']}")
            st.markdown("**Answer**")
            st.write(message["answer"])
            with st.expander("View retrieved source chunks"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['file_name']} — page {source['page']} "
                        f"— chunk {source['chunk_id']}**"
                    )
                    st.write(source["text"])
                    st.caption(f"Similarity score: {source['score']:.3f}")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

else:
    st.info(
        "Enter your Gemini API key, upload one or more PDF/TXT documents, "
        "and select **Build knowledge base** to begin."
    )

st.divider()
st.caption(
    "Demo note: this app processes uploaded documents in the current session. "
    "Do not upload confidential company data to an unapproved external AI service."
)
