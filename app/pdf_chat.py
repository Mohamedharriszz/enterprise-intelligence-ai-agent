
import streamlit as st
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.pdf_processor import (
    extract_pdf_pages,
    create_pdf_chunks,
    get_document_id
)
from src.pdf_retriever import PDFHybridRetriever
from src.pdf_qa import (
    answer_pdf_question,
    generate_suggested_questions
)

st.set_page_config(
    page_title="Enterprise Intelligence 2.0",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Enterprise Intelligence 2.0")
st.subheader("Chat with Your PDF")

st.write(
    "Upload one PDF. Important topics and suggested questions "
    "will be generated automatically."
)

defaults = {
    "pdf_bytes": None,
    "pdf_name": None,
    "pdf_document_id": None,
    "pdf_extraction": None,
    "pdf_chunks": [],
    "pdf_error": None,
    "pdf_retriever": None,
    "pdf_index_ready": False,
    "pdf_chat_history": [],
    "pdf_suggestions": [],
    "pending_question": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def get_retriever():
    if st.session_state.pdf_retriever is None:
        with st.spinner("Loading AI retrieval models..."):
            retriever = PDFHybridRetriever()
            retriever.load_models()
            st.session_state.pdf_retriever = retriever

    return st.session_state.pdf_retriever


# --------------------------------------------------
# PDF UPLOAD AND AUTOMATIC PROCESSING
# --------------------------------------------------

st.markdown("### 1. Upload your PDF")

uploaded_file = st.file_uploader(
    "Choose one PDF",
    type=["pdf"],
    accept_multiple_files=False
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        st.error("Invalid PDF file.")

    else:
        document_id = get_document_id(pdf_bytes)

        if document_id != st.session_state.pdf_document_id:

            st.session_state.pdf_bytes = pdf_bytes
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.pdf_document_id = document_id

            st.session_state.pdf_extraction = None
            st.session_state.pdf_chunks = []
            st.session_state.pdf_error = None
            st.session_state.pdf_index_ready = False
            st.session_state.pdf_chat_history = []
            st.session_state.pdf_suggestions = []
            st.session_state.pending_question = None

            try:
                with st.spinner(
                    "Extracting PDF and identifying important topics..."
                ):
                    extraction = extract_pdf_pages(pdf_bytes)

                    chunks = create_pdf_chunks(
                        extraction["pages"],
                        chunk_size=1000,
                        overlap=150
                    )

                    if not chunks:
                        raise ValueError(
                            "No readable text found. "
                            "Scanned PDFs need OCR."
                        )

                    st.session_state.pdf_extraction = extraction
                    st.session_state.pdf_chunks = chunks

                retriever = get_retriever()

                with st.spinner("Building hybrid search index..."):
                    retriever.build_index(chunks)

                st.session_state.pdf_retriever = retriever

                # Generate suggestions from this PDF
                with st.spinner("Generating important questions..."):
                    suggestions = generate_suggested_questions(
                        chunks,
                        max_questions=6
                    )

                st.session_state.pdf_suggestions = suggestions
                st.session_state.pdf_index_ready = True

                st.success(
                    "PDF processed! Your document-specific "
                    "questions are ready."
                )

            except Exception as exc:
                st.session_state.pdf_error = str(exc)
                st.session_state.pdf_index_ready = False


if st.session_state.pdf_error:
    st.error(st.session_state.pdf_error)


# --------------------------------------------------
# DOCUMENT INFORMATION
# --------------------------------------------------

if st.session_state.pdf_index_ready:

    extraction = st.session_state.pdf_extraction

    st.divider()
    st.markdown("### 2. Document overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Pages", extraction["total_pages"])
    c2.metric("Text characters", extraction["total_characters"])
    c3.metric("Searchable chunks", len(st.session_state.pdf_chunks))

    st.caption(f"Uploaded document: {st.session_state.pdf_name}")

    if extraction.get("scanned_pages"):
        st.warning(
            "Possible scanned pages detected: "
            f"{extraction['scanned_pages']}. OCR is not implemented yet."
        )

    st.divider()

    # --------------------------------------------------
    # IMPORTANT TOPICS / SUGGESTED QUESTIONS
    # --------------------------------------------------

    st.markdown("### ⭐ Important questions from your PDF")
    st.caption(
        "These questions are generated from the currently uploaded "
        "document. Tap any question to ask it."
    )

    suggestions = st.session_state.pdf_suggestions

    for start in range(0, len(suggestions), 2):
        cols = st.columns(2)

        for offset, col in enumerate(cols):
            index = start + offset

            if index < len(suggestions):
                question = suggestions[index]

                with col:
                    if st.button(
                        f"💡 {question}",
                        key=f"suggested_question_{index}",
                        use_container_width=True
                    ):
                        st.session_state.pending_question = question
                        st.rerun()

    st.divider()

    # --------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------

    st.markdown("### 3. Chat with your PDF")

    for message in st.session_state.pdf_chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View PDF page evidence"):
                    for source in message["sources"]:
                        st.markdown(f"**Page {source['page']}**")
                        st.write(source["text"])

    typed_question = st.chat_input(
        "Ask anything about this PDF..."
    )

    question = (
        st.session_state.pending_question
        or typed_question
    )

    if question:

        st.session_state.pending_question = None

        st.session_state.pdf_chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Searching your PDF..."):

                    result = answer_pdf_question(
                        st.session_state.pdf_retriever,
                        question
                    )

                answer = result["answer"]
                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:
                    st.markdown("**PDF sources:**")

                    for source in sources:
                        st.caption(
                            f"Page {source['page']} "
                            f"| Chunk {source['chunk_id']}"
                        )

                    with st.expander("Read source passages"):
                        for source in sources:
                            st.markdown(f"**Page {source['page']}**")
                            st.write(source["text"])

                st.session_state.pdf_chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as exc:
                error = f"Question processing failed: {exc}"
                st.error(error)

                st.session_state.pdf_chat_history.append({
                    "role": "assistant",
                    "content": error,
                    "sources": []
                })

    # --------------------------------------------------
    # EXTRACTED PDF PREVIEW
    # --------------------------------------------------

    with st.expander("View extracted PDF text"):
        for page in extraction["pages"]:
            st.markdown(f"**Page {page['page']}**")
            st.text(page["text"] or "No selectable text.")

    if st.button("🗑️ Remove PDF and start new chat"):
        for key, value in defaults.items():
            st.session_state[key] = value
        st.rerun()

else:
    if not st.session_state.pdf_error:
        st.info("Upload a PDF to get started.")

st.divider()
st.caption(
    "Enterprise Intelligence 2.0 | PDF Question Answering"
)
