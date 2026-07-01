import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
import types
import openai

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import FAISS
try:
    from langchain.chains import RetrievalQA
except Exception:
    RetrievalQA = None


load_dotenv()

if RetrievalQA is None:
    st.error(
        "The installed `langchain` package doesn't provide `langchain.chains`.\n"
        "Please install a compatible version, for example:\n"
        "pip install 'langchain==0.0.293'\n"
        "Or update this app to use your installed langchain's API."
    )
    st.stop()

# Compatibility shim: older/newer `openai` packages may not expose an `error`
# namespace expected by some langchain versions. Provide a minimal shim so
# `openai.error.Timeout` and related names exist.
err_names = [
    "APIConnectionError",
    "APIError",
    "AuthenticationError",
    "InvalidRequestError",
    "OpenAIError",
    "PermissionError",
    "RateLimitError",
    "ServiceUnavailableError",
    "SignatureVerificationError",
    "Timeout",
    "TryAgain",
    "APITimeoutError",
]

# Ensure `openai.error` exists and provides the common exception names that
# some langchain versions expect. Map to attributes available at module-level
# when possible, otherwise fall back to `Exception`.
if not hasattr(openai, "error"):
    openai.error = types.SimpleNamespace()

for name in err_names:
    if not hasattr(openai.error, name):
        mapped = getattr(openai, name, None) or getattr(openai, name.replace('Error',''), None)
        if mapped is None:
            mapped = getattr(openai, 'OpenAIError', Exception)
        setattr(openai.error, name, mapped)

st.set_page_config(
    page_title="RAG Document Assistant",
    layout="wide"
)

st.title("RAG Document Assistant")
st.write("Upload a PDF and ask questions based on its content.")

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OpenAI API key not found. Please add it to your .env file.")
    st.stop()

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

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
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
