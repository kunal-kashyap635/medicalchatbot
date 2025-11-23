import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore  
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# 🔹 Environment variables
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# 🔹 Database engine
DB_USER = "root"
DB_PASS = ""
DB_NAME = "medical"

engine = create_engine(f"mysql+mysqlconnector://{DB_USER}:{DB_PASS}@localhost/{DB_NAME}")

# 🔹 Initialize Pinecone & Embeddings
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "medical-chatbot"

if index_name not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = PineconeVectorStore.from_existing_index(index_name, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

PROMPT_TEMPLATE = """
You are **MedBot**, a professional and trustworthy medical assistant chatbot.

CONTEXT:
{context}

QUESTION:
{question}

Provide a clear, concise, and patient-friendly answer.
"""

def format_docs(docs):
    """Combine retrieved document text."""
    return "\n\n".join(doc.page_content for doc in docs)

def ask_medbot(question: str) -> str:
    """Retrieve relevant data and query the LLM."""
    try:
        docs = retriever.invoke(question)
        context = format_docs(docs) if docs else "No relevant data found."
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        response = llm.invoke(prompt)

        if isinstance(response, str):
            return response
        elif hasattr(response, "content"):
            return response.content
        return str(response)

    except Exception as e:
        return f"⚠️ Error processing query: {e}"
