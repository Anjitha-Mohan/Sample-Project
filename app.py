import tempfile
import streamlit as st

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFacePipeline
from langchain.vectorstores import FAISS
try:
    from langchain.chains import RetrievalQA
except Exception:
    RetrievalQA = None

if RetrievalQA is None:
    st.error(
        "The installed `langchain` package doesn't provide `langchain.chains`.\n"
        "Please install a compatible version, for example:\n"
        "pip install 'langchain==0.0.293'\n"
        "Or update this app to use your installed langchain's API."
    )
    st.stop()

st.set_page_config(
    page_title="RAG Document Assistant",
    layout="wide"
)

st.title("RAG Document Assistant")
st.write("Upload a PDF and ask questions based on its content.")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    with st.spinner("Reading and processing the PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.read())
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(documents)

        # Use a compact local Hugging Face sentence-transformers model for embeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        llm = HuggingFacePipeline.from_model_id(
            model_id="distilgpt2",
            task="text-generation",
            pipeline_kwargs={"max_new_tokens": 256, "do_sample": False},
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

    st.success("PDF processed successfully.")

    question = st.text_input("Ask a question about the document")

    if question:
        with st.spinner("Generating answer..."):
            result = qa_chain.invoke({"query": question})

        st.subheader("Answer")
        st.write(result["result"])

        st.subheader("Sources")

        for i, doc in enumerate(result["source_documents"], start=1):
            page = doc.metadata.get("page", "Unknown")
            st.write(f"Source {i}, Page: {page}")
            st.write(doc.page_content[:500])
            st.divider()
