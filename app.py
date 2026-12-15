
import os
import re
import hashlib
from typing import List, Dict

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DocuMind AI | Chat with your PDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# 2. CUSTOM CSS - PROFESSIONAL RESPONSIVE UI
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #172033;
        --muted: #667085;
        --purple: #7357ff;
        --cyan: #21c8d8;
        --surface: #ffffff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 5% 0%, rgba(115,87,255,.12), transparent 27rem),
            radial-gradient(circle at 95% 8%, rgba(33,200,216,.12), transparent 25rem),
            #f6f8fc;
        color: var(--ink);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #171a35 0%, #22264a 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] * {
        color: #f5f6ff !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #c9cbed !important;
    }

    [data-testid="stSidebar"] input {
        color: #172033 !important;
        background: #fff !important;
        border-radius: 10px !important;
    }

    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background: #fff;
        color: #172033;
    }

    .hero {
        padding: 1.65rem 1.8rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(
            115deg,
            #29245e 0%,
            #5946c9 48%,
            #16aebd 100%
        );
        box-shadow: 0 18px 45px rgba(61,67,150,.20);
        position: relative;
        overflow: hidden;
        animation: riseIn .7s ease both;
        margin-bottom: 1.2rem;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 230px;
        height: 230px;
        right: -55px;
        top: -105px;
        border: 1px solid rgba(255,255,255,.22);
        border-radius: 50%;
        box-shadow:
            0 0 0 24px rgba(255,255,255,.05),
            0 0 0 52px rgba(255,255,255,.04);
    }

    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.8rem, 4vw, 2.7rem);
        line-height: 1.12;
        margin: 0 0 .55rem 0;
        color: white;
    }

    .hero p {
        color: rgba(255,255,255,.86);
        margin: 0;
        max-width: 720px;
    }

    .eyebrow {
        text-transform: uppercase;
        letter-spacing: .14em;
        font-size: .72rem;
        font-weight: 700;
        opacity: .82;
        margin-bottom: .7rem;
    }

    .metric-card {
        background: rgba(255,255,255,.9);
        border: 1px solid #e8ebf4;
        border-radius: 17px;
        padding: 1rem 1.1rem;
        box-shadow: 0 7px 22px rgba(31,41,72,.045);
        min-height: 92px;
        animation: riseIn .55s ease both;
    }

    .metric-label {
        color: #77809a;
        font-size: .78rem;
        font-weight: 600;
    }

    .metric-value {
        color: #24294b;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: .2rem;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: #25294a;
        margin: .55rem 0 .7rem 0;
    }

    .hint {
        border: 1px solid #e5e8f4;
        border-left: 4px solid #7357ff;
        background: #fff;
        border-radius: 12px;
        padding: .8rem 1rem;
        color: #667085;
        font-size: .9rem;
    }

    .stButton > button {
        border: 0 !important;
        border-radius: 11px !important;
        color: white !important;
        background: linear-gradient(
            100deg, #7357ff, #19b8c7
        ) !important;
        font-weight: 700 !important;
        transition: transform .18s ease,
                    box-shadow .18s ease !important;
        box-shadow: 0 7px 18px rgba(93,91,220,.18);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 24px rgba(93,91,220,.27);
    }

    .stChatMessage {
        background: rgba(255,255,255,.84);
        border: 1px solid #e9ecf4;
        border-radius: 15px;
        padding: .35rem .6rem;
    }

    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,.82);
        border: 1px dashed #a9a4e8;
        border-radius: 15px;
        padding: .6rem;
    }

    .status-pill {
        display: inline-block;
        padding: .28rem .65rem;
        border-radius: 999px;
        background: #e9fbf7;
        color: #087d68;
        font-size: .76rem;
        font-weight: 700;
        border: 1px solid #c8f0e7;
    }

    @keyframes riseIn {
        from {
            opacity: 0;
            transform: translateY(12px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @media (max-width: 700px) {
        .hero {
            padding: 1.25rem;
            border-radius: 18px;
        }

        .hero p {
            font-size: .9rem;
        }

        .metric-card {
            min-height: 78px;
            padding: .8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. LOAD OPEN-SOURCE EMBEDDING MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name: str):
    """
    Load and cache a Hugging Face Sentence Transformer.
    Runs locally on CPU.
    """
    return SentenceTransformer(
        model_name,
        device="cpu"
    )


# ============================================================
# 4. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf(uploaded_file) -> List[Dict]:
    """
    Extract PDF text page by page.
    Page numbers are retained for source citations.
    """

    reader = PdfReader(uploaded_file)

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# ============================================================
# 5. TOKEN-BASED TEXT CHUNKING
# ============================================================

def make_token_chunks(
    pages: List[Dict],
    tokenizer,
    chunk_size: int,
    overlap: int
) -> List[Dict]:

    """
    Split extracted PDF text into token-based chunks.

    Chunk overlap helps preserve context between
    consecutive chunks.
    """

    chunks = []

    step = max(1, chunk_size - overlap)

    for page in pages:

        token_ids = tokenizer.encode(
            page["text"],
            add_special_tokens=False
        )

        if not token_ids:
            continue

        for start in range(
            0,
            len(token_ids),
            step
        ):

            token_slice = token_ids[
                start:start + chunk_size
            ]

            if not token_slice:
                break

            chunk_text = tokenizer.decode(
                token_slice,
                skip_special_tokens=True
            ).strip()

            if len(chunk_text) >= 25:

                chunks.append({
                    "text": chunk_text,
                    "page": page["page"],
                    "chunk_id": len(chunks) + 1
                })

            if start + chunk_size >= len(token_ids):
                break

    return chunks


# ============================================================
# 6. GENERATE EMBEDDINGS AND BUILD FAISS INDEX
# ============================================================

def build_faiss_index(
    chunks: List[Dict],
    embedding_model
):

    """
    Generate vector embeddings and create a FAISS index.

    Embeddings are normalized, so inner product
    similarity corresponds to cosine similarity.
    """

    texts = [
        item["text"]
        for item in chunks
    ]

    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    vectors = np.asarray(
        vectors,
        dtype="float32"
    )

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    return index, vectors


# ============================================================
# 7. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve(
    question: str,
    index,
    chunks: List[Dict],
    embedding_model,
    top_k: int
):

    """
    Convert the question into an embedding and
    retrieve the most relevant chunks from FAISS.
    """

    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_vector = np.asarray(
        query_vector,
        dtype="float32"
    )

    scores, positions = index.search(
        query_vector,
        min(top_k, len(chunks))
    )

    results = []

    for score, position in zip(
        scores[0],
        positions[0]
    ):

        if position >= 0:

            item = dict(chunks[int(position)])

            item["score"] = float(score)

            results.append(item)

    return results


# ============================================================
# 8. GROQ API KEY MANAGEMENT
# ============================================================

def get_default_api_key() -> str:

    """
    Read default API key from Streamlit Secrets
    or environment variables.
    """

    try:
        secret_key = st.secrets.get(
            "GROQ_API_KEY",
            ""
        )
    except Exception:
        secret_key = ""

    return secret_key or os.getenv(
        "GROQ_API_KEY",
        ""
    )


# ============================================================
# 9. GROQ LLM RESPONSE GENERATION
# ============================================================

def answer_with_groq(
    question: str,
    context_chunks: List[Dict],
    chat_history: List[Dict],
    api_key: str,
    model_name: str
) -> str:

    """
    Send retrieved PDF context and user question
    to the Groq-hosted language model.
    """

    client = Groq(
        api_key=api_key
    )

    context = "\n\n".join([
        (
            f"[Source: PDF page {item['page']}, "
            f"chunk {item['chunk_id']}]\n"
            f"{item['text']}"
        )
        for item in context_chunks
    ])

    system_prompt = f"""
You are DocuMind, a careful assistant that answers
questions using the user's uploaded PDF.

Rules:

1. Use the supplied document context as your primary source.

2. If the answer is not present in the context,
   clearly say that the PDF does not provide enough
   information. Do not invent facts.

3. Cite supporting information using page citations
   like [PDF p. 4].

4. You may explain or summarize retrieved text,
   but distinguish inference from facts explicitly
   stated in the document.

5. Be clear, structured, and helpful.

RETRIEVED DOCUMENT CONTEXT:

{context}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Retain a short conversation history.
    for message in chat_history[-6:]:

        if message.get("role") in (
            "user",
            "assistant"
        ):

            messages.append({
                "role": message["role"],
                "content": message["content"]
            })

    messages.append({
        "role": "user",
        "content": question
    })

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.2,
        max_tokens=1800
    )

    return (
        response.choices[0].message.content
        or "The model returned an empty response."
    )


# ============================================================
# 10. RESET APPLICATION SESSION
# ============================================================

def reset_document_state():

    keys = [
        "chunks",
        "faiss_index",
        "doc_name",
        "page_count",
        "chunk_count",
        "chat_history",
        "file_hash",
        "indexed_embedding_model"
    ]

    for key in keys:
        st.session_state.pop(key, None)


# ============================================================
# 11. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.markdown("## ⚙️ Workspace settings")

    st.markdown(
        "Customize the model and retrieval pipeline."
    )

    # ---------------- GROQ API KEY ----------------

    st.markdown("### 🔑 Groq API")

    user_api_key = st.text_input(
        "Groq API key",
        value="",
        type="password",
        placeholder="Paste your own key if needed",
        help=(
            "Your key is used for this session only. "
            "It is not saved in the repository."
        )
    )

    saved_api_key = get_default_api_key()

    active_api_key = (
        user_api_key.strip()
        or saved_api_key
    )

    if active_api_key:

        st.markdown(
            '<span class="status-pill">'
            'API key available'
            '</span>',
            unsafe_allow_html=True
        )

    else:

        st.caption(
            "Add a key here or configure "
            "GROQ_API_KEY in Streamlit Secrets."
        )

    # ---------------- MODEL NAME ----------------

    st.markdown("### 🧠 Language model")

    model_name = st.text_input(
        "Groq model ID",
        value=DEFAULT_MODEL,
        help=(
            "Enter any chat model ID enabled "
            "for your Groq account."
        )
    ).strip() or DEFAULT_MODEL

    st.caption(
        "Example: openai/gpt-oss-120b or "
        "llama-3.3-70b-versatile"
    )

    # ---------------- EMBEDDING MODEL ----------------

    st.markdown("---")

    st.markdown("### 🔎 Retrieval settings")

    embedding_model_name = st.text_input(
        "Open-source embedding model",
        value=DEFAULT_EMBEDDING_MODEL,
        help=(
            "A Hugging Face Sentence-Transformers "
            "model downloaded and run locally."
        )
    ).strip() or DEFAULT_EMBEDDING_MODEL

    # ---------------- CHUNK SETTINGS ----------------

    chunk_size = st.slider(
        "Chunk size (tokens)",
        200,
        900,
        450,
        50
    )

    chunk_overlap = st.slider(
        "Chunk overlap (tokens)",
        0,
        min(200, chunk_size // 2),
        70,
        10
    )

    # ---------------- TOP K ----------------

    top_k = st.slider(
        "Retrieved chunks",
        2,
        8,
        4
    )

    # ---------------- RESET ----------------

    st.markdown("---")

    st.markdown("### 🧹 Session")

    if st.button(
        "Clear document and chat",
        use_container_width=True
    ):

        reset_document_state()

        st.rerun()

    st.caption(
        "FAISS runs in memory. Your uploaded PDF "
        "and index are not persisted."
    )


# ============================================================
# 12. MAIN APPLICATION HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">

        <div class="eyebrow">
            YOUR DOCUMENT INTELLIGENCE WORKSPACE
        </div>

        <h1>
            Chat with your PDFs. ✨
        </h1>

        <p>
            Upload a document, build a semantic search
            index, and get grounded answers with
            page-level references — powered by
            open-source embeddings, FAISS and Groq.
        </p>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 13. TECHNOLOGY METRIC CARDS
# ============================================================

col_a, col_b, col_c = st.columns(3)

with col_a:

    st.markdown(
        '<div class="metric-card">'
        '<div class="metric-label">VECTOR DATABASE</div>'
        '<div class="metric-value">FAISS</div>'
        '</div>',
        unsafe_allow_html=True
    )

with col_b:

    st.markdown(
        '<div class="metric-card">'
        '<div class="metric-label">EMBEDDINGS</div>'
        '<div class="metric-value">Open source</div>'
        '</div>',
        unsafe_allow_html=True
    )

with col_c:

    st.markdown(
        '<div class="metric-card">'
        '<div class="metric-label">LLM PROVIDER</div>'
        '<div class="metric-value">Groq API</div>'
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 14. PDF UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">'
    '① Upload your document'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help=(
        "Text-based PDFs are supported. "
        "Scanned/image-only PDFs need OCR first."
    )
)


# ============================================================
# 15. PROCESS PDF AND CREATE VECTOR INDEX
# ============================================================

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if st.session_state.get("file_hash") != current_hash:

        st.info(
            f"Selected: **{uploaded_file.name}** · "
            f"{len(file_bytes) / 1024:.1f} KB"
        )

        if st.button(
            "⚡ Process PDF and build vector index",
            type="primary"
        ):

            try:

                # Extract PDF text
                with st.spinner(
                    "Extracting PDF text..."
                ):

                    pages = extract_pdf(
                        uploaded_file
                    )

                if not pages:

                    st.error(
                        "No selectable text was found. "
                        "This may be a scanned PDF; "
                        "OCR support is not included "
                        "in this starter version."
                    )

                    st.stop()

                # Load embedding model and tokenize
                with st.spinner(
                    "Loading embedding model and "
                    "splitting into token chunks..."
                ):

                    embedder = load_embedding_model(
                        embedding_model_name
                    )

                    chunks = make_token_chunks(
                        pages,
                        embedder.tokenizer,
                        chunk_size,
                        chunk_overlap
                    )

                if not chunks:

                    st.error(
                        "No usable text chunks were "
                        "created from this PDF."
                    )

                    st.stop()

                # Create embeddings and FAISS index
                with st.spinner(
                    "Creating embeddings and "
                    "building the FAISS index..."
                ):

                    index, _ = build_faiss_index(
                        chunks,
                        embedder
                    )

                # Save data in Streamlit session
                st.session_state["chunks"] = chunks

                st.session_state["faiss_index"] = index

                st.session_state["doc_name"] = (
                    uploaded_file.name
                )

                st.session_state["page_count"] = len(
                    pages
                )

                st.session_state["chunk_count"] = len(
                    chunks
                )

                st.session_state[
                    "indexed_embedding_model"
                ] = embedding_model_name

                st.session_state["file_hash"] = (
                    current_hash
                )

                st.session_state["chat_history"] = []

                st.success(
                    "Your PDF has been indexed. "
                    "You can start asking questions below."
                )

                st.rerun()

            except Exception as exc:

                st.error(
                    f"PDF processing failed: {exc}"
                )

                st.exception(exc)

    else:

        st.success(
            f"Indexed document: **"
            f"{st.session_state.get('doc_name', uploaded_file.name)}**"
        )


# ============================================================
# 16. CHAT INTERFACE
# ============================================================

if "faiss_index" in st.session_state:

    st.markdown(
        '<div class="section-title">'
        '② Ask questions about your PDF'
        '</div>',
        unsafe_allow_html=True
    )

    # Document metrics
    m1, m2, m3 = st.columns(3)

    with m1:

        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">PDF PAGES WITH TEXT</div>'
            f'<div class="metric-value">'
            f'{st.session_state.get("page_count", 0)}'
            f'</div></div>',
            unsafe_allow_html=True
        )

    with m2:

        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">TEXT CHUNKS</div>'
            f'<div class="metric-value">'
            f'{st.session_state.get("chunk_count", 0)}'
            f'</div></div>',
            unsafe_allow_html=True
        )

    with m3:

        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">RETRIEVAL TOP-K</div>'
            f'<div class="metric-value">{top_k}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    # Display previous chat messages
    for msg in st.session_state.get(
        "chat_history",
        []
    ):

        with st.chat_message(msg["role"]):

            st.markdown(
                msg["content"]
            )

    # Chat input
    question = st.chat_input(
        "Ask something about your uploaded PDF..."
    )

    if question:

        if not active_api_key:

            st.warning(
                "Please enter your Groq API key "
                "in the sidebar, or add GROQ_API_KEY "
                "to your Streamlit Secrets."
            )

        else:

            st.session_state.setdefault(
                "chat_history",
                []
            )

            st.session_state["chat_history"].append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):

                st.markdown(question)

            try:

                # Use the same embedding model used
                # when the document was indexed.
                embedder = load_embedding_model(
                    st.session_state.get(
                        "indexed_embedding_model",
                        embedding_model_name
                    )
                )

                with st.spinner(
                    "Searching the document and "
                    "generating an answer..."
                ):

                    # Retrieve relevant chunks
                    retrieved = retrieve(
                        question,
                        st.session_state["faiss_index"],
                        st.session_state["chunks"],
                        embedder,
                        top_k
                    )

                    # Generate LLM answer
                    answer = answer_with_groq(
                        question,
                        retrieved,
                        st.session_state["chat_history"][:-1],
                        active_api_key,
                        model_name
                    )

                # Display assistant response
                with st.chat_message("assistant"):

                    st.markdown(answer)

                    # Display retrieved sources
                    with st.expander(
                        "🔎 View retrieved PDF passages"
                    ):

                        for item in retrieved:

                            st.markdown(
                                f"**PDF page {item['page']} "
                                f"· Chunk {item['chunk_id']} "
                                f"· Similarity {item['score']:.3f}**"
                            )

                            st.write(
                                item["text"]
                            )

                            st.divider()

                # Save assistant message
                st.session_state["chat_history"].append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as exc:

                # Remove unanswered user message
                if (
                    st.session_state.get("chat_history")
                    and st.session_state["chat_history"][-1]["role"] == "user"
                ):

                    st.session_state["chat_history"].pop()

                st.error(
                    "The request failed. Check your API key, "
                    "model ID, Groq account access and "
                    f"network connection. Details: {exc}"
                )


# ============================================================
# 17. INITIAL INSTRUCTIONS
# ============================================================

else:

    st.markdown(
        """
        <div class="hint">

        <b>How it works:</b>

        PDF extraction → tokenizer-based chunking
        with overlap → local sentence-transformer
        embeddings → FAISS similarity search →
        Groq chat completion with retrieved context
        and PDF page citations.

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 18. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "DocuMind AI · Starter RAG application · "
    "Use documents you have permission to upload. "
    "For production, add authentication, upload limits, "
    "OCR, and persistent per-user storage."
)
