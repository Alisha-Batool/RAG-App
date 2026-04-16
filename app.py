import streamlit as st
from ingest import ingest
from llm import query_rag
import os

st.set_page_config(page_title="RAG App", layout="wide")

st.title("📄 RAG App — Ask Your Documents")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    file_path = os.path.join("data", uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    st.info("Processing document...")
    ingest(file_path)
    st.success("Document indexed successfully!")

query = st.text_input("Ask a question:")

if query:
    with st.spinner("Thinking..."):
        result = query_rag(query)

    st.subheader("Answer")
    st.write(result["result"])

    with st.expander("Sources"):
        for doc in result["source_documents"]:
            st.write(doc.page_content[:300])
            st.write("---")