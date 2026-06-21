import os
import fitz
import streamlit as st
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

load_dotenv()

st.set_page_config(page_title="PDF Chatbot", layout="wide")

st.title("LLM PDF Question Answering Chatbot")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

def extract_text_from_pdf(pdf_file):
    text = ""
    pdf_document = fitz.open(stream=pdf_file.read(), filetype="pdf")

    for page_num, page in enumerate(pdf_document):
        page_text = page.get_text()
        text += f"\n\nPage {page_num + 1}\n{page_text}"

    return text

def create_vectorstore(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_text(text)

    documents = [
        Document(page_content=chunk)
        for chunk in chunks
    ]

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)

    return vectorstore

def ask_llm(question, context):
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = f"""
You are a helpful assistant. Answer the question using only the given context.
If the answer is not available in the context, say that the document does not contain enough information.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)
    return response.content

if uploaded_file is not None:
    st.success("PDF uploaded successfully.")

    with st.spinner("Reading PDF and creating vector database..."):
        pdf_text = extract_text_from_pdf(uploaded_file)
        vectorstore = create_vectorstore(pdf_text)

    st.success("Vector database created.")

    question = st.text_input("Ask a question about the PDF:")

    if question:
        results = vectorstore.similarity_search(question, k=3)

        context = "\n\n".join([
            doc.page_content for doc in results
        ])

        answer = ask_llm(question, context)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Context")
        for i, doc in enumerate(results, start=1):
            st.markdown(f"**Chunk {i}:**")
            st.write(doc.page_content[:1000])
