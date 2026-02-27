import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# -----------------------------
# 1. Load PDF
# -----------------------------
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# -----------------------------
# 2. Split into chunks
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

# -----------------------------
# 3. Create embeddings
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# -----------------------------
# 4. Store in Chroma
# -----------------------------
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever()

# -----------------------------
# 5. Connect Groq LLM
# -----------------------------
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0
)
chat_history = ""

# -----------------------------
# 6. Create Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_template(
"""
You are a helpful AI assistant.

First try to answer using the provided context.
If the answer is not found in the context,
you may use your general knowledge but clearly mention:
"(Answer based on general knowledge)"

Context:
{context}

Question:
{question}

Answer:
"""
)

# Helper function to format retrieved docs
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# -----------------------------
# 7. Build LCEL RAG Chain
# -----------------------------
rag_chain = (
    {"context": retriever | format_docs,
     "question": RunnablePassthrough(),
     "chat_history": lambda x: chat_history}
    | prompt
    | llm
    | StrOutputParser()
)

# -----------------------------
# 8. Chat Loop
# -----------------------------
print("RAG System Ready. Type 'exit' to quit.\n")

while True:
    query = input("Ask: ")
    if query.lower() == "exit":
        break

    result = rag_chain.invoke(query)
    print("\nAnswer:", result)
    print("-" * 50)
    chat_history += f"\nUser: {query}\nAssistant: {result}\n"