import os

import streamlit as st
from pypdf import PdfReader

from chatbot import DocumentChatbot


st.set_page_config(
    page_title="Z3-US Document Chatbot",
    page_icon="Z",
    layout="wide",
)

st.title("Z3-US Document Chatbot")
st.caption("Upload a document and ask questions grounded in its contents.")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

with st.sidebar:
    st.header("Document")
    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
    )
    st.markdown("---")
    st.caption("Never share API keys or sensitive documents.")

if not api_key:
    st.warning("Set OPENAI_API_KEY or add it to Streamlit secrets.")
    st.stop()

if "chatbot" not in st.session_state:
    st.session_state.chatbot = DocumentChatbot(api_key)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_file" not in st.session_state:
    st.session_state.indexed_file = None

if uploaded_file is not None and st.session_state.indexed_file != uploaded_file.name:
    try:
        if uploaded_file.type == "application/pdf":
            reader = PdfReader(uploaded_file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = uploaded_file.getvalue().decode("utf-8")

        chunk_count = st.session_state.chatbot.index(text)
        st.session_state.indexed_file = uploaded_file.name
        st.session_state.messages = []
        st.success(f"Indexed {uploaded_file.name} into {chunk_count} sections.")
    except Exception as exc:
        st.error(f"Could not read the document: {exc}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if st.session_state.indexed_file:
    question = st.chat_input("Ask a question about the document")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the document..."):
                try:
                    answer, sources = st.session_state.chatbot.answer(
                        question,
                        st.session_state.messages[:-1],
                    )
                    st.markdown(answer)
                    if sources:
                        st.caption(
                            "Most relevant sections: "
                            + ", ".join(
                                f"[Source {source.source_number}]"
                                for source in sources
                            )
                        )
                except Exception as exc:
                    answer = f"I could not answer that: {exc}"
                    st.error(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Upload a PDF or TXT document to begin.")
