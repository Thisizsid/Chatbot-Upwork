import os
import tempfile
import hashlib
import streamlit as st
from pypdf import PdfReader
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
#  Page config  (centered layout like reference)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Chat",
    page_icon="📄",
    layout="centered",
)

st.title("📄Chatbot")
st.caption("Upload PDFs → Ask questions. Knowledge stored in memory.")

# ─────────────────────────────────────────────
#  Session state initialisation
# ─────────────────────────────────────────────
if "chunks"      not in st.session_state: st.session_state.chunks      = []
if "embeddings"  not in st.session_state: st.session_state.embeddings  = []
if "messages"    not in st.session_state: st.session_state.messages    = []
if "processed"   not in st.session_state: st.session_state.processed   = {}

# ─────────────────────────────────────────────
#  API key — loaded from .env
# ─────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("❌ OPENAI_API_KEY not found. Add it to your .env file and restart.")
    st.stop()

# ─────────────────────────────────────────────
#  Helper utilities
# ─────────────────────────────────────────────
def get_client() -> OpenAI:
    return OpenAI(api_key=OPENAI_API_KEY)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm else 0.0


def file_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


# ─────────────────────────────────────────────
#  PDF processing  (unchanged)
# ─────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> list[dict]:
    pages = []
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        reader = PdfReader(tmp_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"page": i + 1, "text": text.strip()})
    finally:
        os.unlink(tmp_path)
    return pages


def chunk_text(pages: list[dict], chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    chunks = []
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunks.append({
                "text":     " ".join(words[start:end]),
                "page":     page["page"],
                "chunk_id": len(chunks),
            })
            if end == len(words):
                break
            start += chunk_size - overlap
    return chunks


# ─────────────────────────────────────────────
#  Embeddings  (unchanged)
# ─────────────────────────────────────────────
def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    client = get_client()
    batch_size = 100
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([item.embedding for item in response.data])
    return all_embeddings


def embed_query(query: str, model: str = "text-embedding-3-small") -> list[float]:
    client = get_client()
    response = client.embeddings.create(input=[query], model=model)
    return response.data[0].embedding


# ─────────────────────────────────────────────
#  Retrieval  (unchanged)
# ─────────────────────────────────────────────
def retrieve(query: str, top_k: int = 5) -> list[dict]:
    if not st.session_state.embeddings:
        return []
    query_vec = embed_query(query)
    scored = [
        (cosine_similarity(query_vec, emb), chunk)
        for emb, chunk in zip(st.session_state.embeddings, st.session_state.chunks)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


# ─────────────────────────────────────────────
#  Generation  (unchanged)
# ─────────────────────────────────────────────
def build_prompt(query: str, context_chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[Page {c['page']} | File: {c.get('filename', 'unknown')}]\n{c['text']}"
        for c in context_chunks
    )
    return f"""You are a helpful assistant that answers questions based strictly on the provided context from PDF documents.

CONTEXT:
{context}

QUESTION:
{query}

INSTRUCTIONS:
- Answer based only on the context above.
- If the answer is not in the context, say "I couldn't find this information in the uploaded documents."
- Cite the page number(s) you used, e.g. (Page 3).
- Be concise yet thorough.

ANSWER:"""


def generate_answer(query: str, context_chunks: list[dict], model: str = "gpt-4o-mini") -> str:
    client = get_client()
    prompt = build_prompt(query, context_chunks)
    history_msgs = []
    for msg in st.session_state.messages[-6:]:
        if msg["role"] in ("user", "assistant"):
            history_msgs.append({"role": msg["role"], "content": msg["content"]})

    messages = [
        {"role": "system", "content": "You are a precise document-analysis assistant."},
        *history_msgs,
        {"role": "user", "content": prompt},
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
    )
    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")

    chat_model = st.selectbox(
        "Chat model",
        ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"],
        index=0,
    )
    embed_model = st.selectbox(
        "Embedding model",
        ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"],
        index=0,
    )
    top_k      = st.slider("Top-k chunks to retrieve", 1, 10, 5)
    chunk_size = st.slider("Chunk size (words)", 200, 1500, 800, step=50)
    overlap    = st.slider("Chunk overlap (words)", 0, 300, 150, step=25)

    st.markdown("---")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        st.session_state.chunks     = []
        st.session_state.embeddings = []
        st.session_state.processed  = {}
        st.session_state.messages   = []
        st.rerun()

    if st.session_state.processed:
        st.markdown("---")
        st.caption("📊 Loaded documents:")
        for fname, cnt in st.session_state.processed.items():
            st.caption(f"• {fname} ({cnt} chunks)")

# ─────────────────────────────────────────────
#  Session ID
# ─────────────────────────────────────────────
session_id = st.text_input(
    "Session ID (for conversation memory)",
    value="default_session",
)

# ─────────────────────────────────────────────
#  PDF Upload  (st.status like reference)
# ─────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "Upload PDF(s)",
    type="pdf",
    accept_multiple_files=True,
    help="Files will be chunked and embedded into the in-memory knowledge base.",
)

if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.processed]

    if new_files:
        with st.status("Processing PDFs...", expanded=True) as status:
            for file in new_files:
                file_bytes = file.read()

                status.write(f"Extracting text from {file.name}…")
                pages = extract_text_from_pdf(file_bytes)
                if not pages:
                    status.write(f"❌ No extractable text in {file.name} (scanned/image PDF?)")
                    continue

                status.write(f"Chunking {file.name}…")
                chunks = chunk_text(pages, chunk_size=chunk_size, overlap=overlap)
                for c in chunks:
                    c["filename"] = file.name

                status.write(f"Embedding {file.name}…")
                texts      = [c["text"] for c in chunks]
                embeddings = embed_texts(texts, model=embed_model)

                st.session_state.chunks.extend(chunks)
                st.session_state.embeddings.extend(embeddings)
                st.session_state.processed[file.name] = len(chunks)

                status.write(f"✅ {file.name} — {len(chunks)} chunks added.")

            status.update(
                label=f"✅ Done! {len(new_files)} file(s) processed.",
                state="complete",
            )
    else:
        st.info("All uploaded files are already in the knowledge base.")

# ─────────────────────────────────────────────
#  Chat interface  (st.chat_message + st.chat_input)
# ─────────────────────────────────────────────
if not st.session_state.chunks:
    st.info("👆 Upload at least one PDF to start chatting.")
else:
    # Render existing conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Retrieved passages"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(
                            f"**Source {i}** (`{src.get('filename', 'unknown')}` — Page {src['page']})\n\n"
                            f"{src['text'][:600]}{'…' if len(src['text']) > 600 else ''}"
                        )

    # Chat input
    if prompt := st.chat_input("Ask anything about the uploaded PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                context_chunks = retrieve(prompt, top_k=top_k)
                answer         = generate_answer(prompt, context_chunks, model=chat_model)
            st.markdown(answer)
            if context_chunks:
                with st.expander("📚 Retrieved passages"):
                    for i, src in enumerate(context_chunks, 1):
                        st.markdown(
                            f"**Source {i}** (`{src.get('filename', 'unknown')}` — Page {src['page']})\n\n"
                            f"{src['text'][:600]}{'…' if len(src['text']) > 600 else ''}"
                        )

        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "sources": context_chunks,
        })

st.caption("Built with OpenAI Embeddings + Cosine Similarity RAG")