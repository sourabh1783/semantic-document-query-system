import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")
llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ingest_pdf(file_path: str, filename: str):
    reader = PdfReader(file_path)
    chunks, metadatas, ids = [], [], []
    
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        for i in range(0, len(text), 400):
            chunk = text[i:i + 500].strip()
            if len(chunk) > 50:
                chunks.append(chunk)
                metadatas.append({"source": filename, "page": page_num + 1})
                ids.append(f"{filename}_p{page_num}_c{i}")

    if chunks:
        embeddings = embedder.encode(chunks).tolist()
        collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)

def query_documents(question: str, top_k: int = 4):
    q_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=q_embedding, n_results=top_k)
    
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    
    context = "\n\n".join(
        [f"[{m['source']} - Page {m['page']}]: {d}" for d, m in zip(docs, metas)]
    )
    
    prompt = (
        f"Answer the question using only the context below. "
        f"Cite the source and page number.\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    
    response = llm_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content, metas