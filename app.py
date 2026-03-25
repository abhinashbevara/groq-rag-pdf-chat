import streamlit as st
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="PDF RAG Chatbot", layout="centered")
st.title("📄 Chat with your PDF (RAG + Groq)")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Upload PDF")
uploaded_file = st.sidebar.file_uploader("Upload your PDF", type="pdf")

# -----------------------------
# Cache Embeddings & Vector DB
# -----------------------------
@st.cache_resource
def process_pdf(file):
    with open("temp.pdf", "wb") as f:
        f.write(file.getbuffer())

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Vector DB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore

# -----------------------------
# Initialize LLM
# -----------------------------
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0
)

# -----------------------------
# Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_template(
"""
You are a helpful AI assistant.

Use the context to answer.
If not found, say:
"(Answer based on general knowledge)"

Context:
{context}

Chat History:
{chat_history}

Question:
{question}

Answer:
"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# -----------------------------
# Session State (Memory)
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = ""

if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Process PDF
# -----------------------------
if uploaded_file:
    vectorstore = process_pdf(uploaded_file)
    retriever = vectorstore.as_retriever()

    st.success("PDF processed successfully!")

    # -----------------------------
    # Chat UI
    # -----------------------------
    user_input = st.chat_input("Ask something about the PDF...")

    if user_input:
        st.session_state.messages.append(("user", user_input))

        # Retrieve context
        docs = retriever.invoke(user_input)
        context = format_docs(docs)

        # Generate response
        chain_input = {
            "context": context,
            "question": user_input,
            "chat_history": st.session_state.chat_history
        }

        response = llm.invoke(prompt.format(**chain_input))

        answer = response.content

        # Save history
        st.session_state.messages.append(("assistant", answer))
        st.session_state.chat_history += f"\nUser: {user_input}\nAssistant: {answer}"

    # -----------------------------
    # Display Chat
    # -----------------------------
    for role, msg in st.session_state.messages:
        if role == "user":
            st.chat_message("user").write(msg)
        else:
            st.chat_message("assistant").write(msg)

else:
    st.info("Upload a PDF to start chatting.")
