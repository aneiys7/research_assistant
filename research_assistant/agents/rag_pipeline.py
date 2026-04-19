"""
Retrieval-Augmented Generation (RAG) Pipeline

Implements:
- Document loading from local files (txt, md, csv, pdf)
- Text chunking with overlap
- Embedding using OpenAI text-embedding-3-small
- FAISS vector store for similarity search
- Retrieval chain for Q&A over documents
"""

import os
import json
from pathlib import Path
from typing import Optional


def get_rag_pipeline(data_dir: str = "./data", openai_api_key: str = None):
    """
    Build and return a RAG retrieval chain over documents in data_dir.
    Returns (retriever, vectorstore, doc_count) or None on failure.
    """
    try:
        from langchain_community.document_loaders import (
            TextLoader, DirectoryLoader, PyPDFLoader, CSVLoader
        )
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_community.vectorstores import FAISS
        from langchain_openai import OpenAIEmbeddings
        from langchain.chains import RetrievalQA
        from langchain_openai import ChatOpenAI

        api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "")
        if not api_key or "your-openai" in api_key:
            return None

        data_path = Path(data_dir)
        if not data_path.exists():
            data_path.mkdir(parents=True, exist_ok=True)

        # Step 1: Load documents 
        documents = []

        for txt_file in data_path.glob("*.txt"):
            try:
                loader = TextLoader(str(txt_file), encoding="utf-8")
                documents.extend(loader.load())
            except Exception as e:
                print(f"Could not load {txt_file}: {e}")

        for md_file in data_path.glob("*.md"):
            try:
                loader = TextLoader(str(md_file), encoding="utf-8")
                documents.extend(loader.load())
            except Exception as e:
                print(f"Could not load {md_file}: {e}")

        for pdf_file in data_path.glob("*.pdf"):
            try:
                loader = PyPDFLoader(str(pdf_file))
                documents.extend(loader.load())
            except Exception as e:
                print(f"Could not load {pdf_file}: {e}")

        if not documents:
            return None

        #  Step 2: Chunk documents 
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(documents)

        #  Step 3: Embed and store in FAISS 
        embeddings = OpenAIEmbeddings(
            api_key=api_key,
            model="text-embedding-3-small"
        )
        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        return retriever, vectorstore, len(chunks)

    except ImportError as e:
        print(f"RAG pipeline dependency missing: {e}")
        return None
    except Exception as e:
        print(f"RAG pipeline error: {e}")
        return None


def simple_keyword_retrieval(query: str, data_dir: str = "./data") -> list[dict]:
    """
    Fallback retrieval using simple keyword matching.
    Used when OpenAI embeddings are not available.
    """
    data_path = Path(data_dir)
    results = []
    query_words = query.lower().split()

    for filepath in data_path.glob("*.txt"):
        try:
            content = filepath.read_text(encoding="utf-8", errors="ignore")
            lines = content.split("\n")
            for i, line in enumerate(lines):
                if any(word in line.lower() for word in query_words):
                    # Grab context: line + neighbors
                    start = max(0, i - 1)
                    end = min(len(lines), i + 3)
                    snippet = "\n".join(lines[start:end]).strip()
                    if len(snippet) > 30:
                        results.append({
                            "source": filepath.name,
                            "content": snippet,
                            "relevance": sum(1 for w in query_words if w in line.lower())
                        })
        except Exception:
            continue

    # Sort by relevance and deduplicate
    results.sort(key=lambda x: x["relevance"], reverse=True)
    seen = set()
    unique = []
    for r in results:
        key = r["content"][:100]
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique[:5]
