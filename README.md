🚀 Groq-Powered RAG PDF Chat System

An end-to-end Retrieval-Augmented Generation (RAG) pipeline that enables intelligent question-answering over PDF documents using Groq’s Llama 3.1 model, HuggingFace embeddings, and Chroma vector database.

This system retrieves relevant document context before generating responses, ensuring accurate and context-aware answers.

🧠 Project Overview

Large Language Models (LLMs) are powerful but lack access to private or custom documents.
This project solves that limitation using Retrieval-Augmented Generation (RAG).

The workflow:

📄 Load PDF documents

✂️ Split text into semantic chunks

🔎 Convert chunks into vector embeddings

🗂 Store embeddings in ChromaDB

📌 Retrieve relevant context based on user query

🤖 Generate accurate responses using Llama 3.1 via Groq

If the answer is not found in the document, the system explicitly mentions that it is responding using general knowledge.

🏗 Architecture

User Query
→ Retriever (Chroma Vector Search)
→ Context Injection
→ Prompt Template
→ Groq Llama 3.1 (LLM)
→ Final Response

This project uses LangChain Expression Language (LCEL) for building a modular and composable RAG pipeline.

⚙️ Tech Stack

LangChain (LCEL architecture)

Groq (Llama 3.1-8B-Instant)

HuggingFace Embeddings (all-MiniLM-L6-v2)

Chroma Vector Database

PyPDFLoader

Python

✨ Key Features

Context-aware question answering

Vector similarity search

Persistent vector storage

Modular RAG pipeline

Fallback to general knowledge when context is insufficient

Clean LCEL-based implementation
