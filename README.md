# 🚀 Groq-Powered RAG PDF Chat System

An end-to-end **Retrieval-Augmented Generation (RAG)** system that enables intelligent question-answering over PDF documents using **Groq’s Llama 3.1**, **HuggingFace embeddings**, and a **Chroma vector database**.

This system enhances Large Language Models by grounding responses in document context, ensuring **accurate, relevant, and explainable answers**.

---

## 🧠 Project Overview

Large Language Models (LLMs) are powerful but inherently limited—they do not have access to private or domain-specific documents.

This project addresses that limitation using a **Retrieval-Augmented Generation (RAG)** pipeline.

### 🔄 Workflow

* 📄 Load PDF documents
* ✂️ Split content into semantically meaningful chunks
* 🔎 Convert text into vector embeddings
* 🗂 Store embeddings in ChromaDB
* 📌 Retrieve relevant context based on user query
* 🤖 Generate responses using Groq-powered Llama 3.1

If relevant context is not found, the system transparently falls back to **general knowledge**.

---

## 🏗️ Architecture

```
User Query 
   ↓
Retriever (Chroma Vector Search) 
   ↓
Context Injection 
   ↓
Prompt Template 
   ↓
Groq Llama 3.1 (LLM) 
   ↓
Final Response
```

This project is built using **LangChain Expression Language (LCEL)** for a modular and scalable pipeline design.

---

## ⚙️ Tech Stack

* **LangChain (LCEL Architecture)**
* **Groq (Llama 3.1-8B-Instant)**
* **HuggingFace Embeddings (all-MiniLM-L6-v2)**
* **Chroma Vector Database**
* **PyPDFLoader**
* **Python**

---

## ✨ Key Features

* ✅ Context-aware question answering
* ✅ Efficient vector similarity search
* ✅ Persistent vector database (ChromaDB)
* ✅ Modular and scalable RAG pipeline
* ✅ Transparent fallback to general knowledge
* ✅ Clean and production-oriented LCEL implementation

---

## 📌 Use Cases

* 📚 Document-based Q&A systems
* 🏢 Enterprise knowledge assistants
* 🎓 Study material summarization
* 📄 Resume and report analysis

---

## 🚀 Future Improvements

* 🔹 Add web interface (Streamlit / React)
* 🔹 Support multi-document querying
* 🔹 Implement caching for faster retrieval
* 🔹 Enhance prompt engineering for better accuracy

---


## ⭐ Acknowledgements

* Groq for ultra-fast LLM inference
* HuggingFace for embeddings
* LangChain for RAG pipeline abstraction

---


Clean LCEL-based implementation
