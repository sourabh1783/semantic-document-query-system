import tempfile
import streamlit as st
from backend import ingest_pdf, query_documents

st.set_page_config(page_title="Semantic Document Query Engine", layout="centered")
st.title("Semantic Document Query System")

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
if uploaded_file and st.button("Index Document"):
    with st.spinner("Generating embeddings..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            ingest_pdf(tmp.name, uploaded_file.name)
    st.success(f"Indexed {uploaded_file.name}")

question = st.text_input("Ask a question about your documents:")
if question:
    with st.spinner("Searching vector index..."):
        answer, sources = query_documents(question)
    st.markdown("### Answer")
    st.write(answer)
    st.markdown("**Retrieved Sources:**")
    for s in sources:
        st.caption(f"- {s['source']} (Page {s['page']})")