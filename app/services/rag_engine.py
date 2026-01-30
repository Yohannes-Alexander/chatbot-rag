"""
RAG (Retrieval Augmented Generation) Engine.
Menggabungkan Vector Search + LLM (Groq).
"""
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from app.config import get_settings
from app.services.vector_store import VectorStoreService
from typing import List, Dict

class RAGEngine:
    def __init__(self):
        self.settings = get_settings()
        self.vector_store = VectorStoreService()
        
        # Inisialisasi Groq LLM
        print(f"🤖 Connecting to Groq LLM: {self.settings.LLM_MODEL}...")
        self.llm = ChatGroq(
            api_key=self.settings.GROQ_API_KEY,
            model_name=self.settings.LLM_MODEL,
            temperature=0.3,  # Rendah = lebih faktual, kurang kreatif/fantasi
            max_tokens=1024
        )
        print("✅ LLM connected")
        
        # Prompt Engineering - Instruksi spesifik untuk RAG
        self.prompt_template = """Anda adalah asisten AI yang hanya menjawab berdasarkan konteks yang diberikan.

KONTEKS DARI DOKUMEN:
{context}

PERTANYAAN USER:
{question}

INSTRUKSI:
1. Jawab hanya berdasarkan konteks di atas.
2. Jika jawaban tidak ada dalam konteks, katakan: "Maaf, informasi tersebut tidak ditemukan dalam dokumen."
3. Jawab dengan bahasa yang sama dengan pertanyaan user (Indonesia/English).
4. Sertakan referensi halaman jika tersedia.

JAWABAN:"""
    
    async def query(self, question: str) -> Dict:
        """
        Alur kerja RAG:
        1. Retrieve dokumen relevan dari Qdrant
        2. Gabungkan dokumen jadi context
        3. Buat prompt lengkap
        4. Kirim ke Groq LLM
        5. Return jawaban + sumber
        """
        print(f"\n🔍 Question: {question}")
        
        # Step 1: Retrieval
        print("📡 Searching vector database...")
        relevant_docs = self.vector_store.search_similar(question, k=4)
        
        if not relevant_docs:
            return {
                "answer": "Tidak ditemukan informasi yang relevan dalam dokumen.",
                "sources": []
            }
        
        print(f"📑 Found {len(relevant_docs)} relevant sections")
        
        # Step 2: Construct Context
        # Gabungkan semua chunk dengan separator jelas
        context_parts = []
        for i, doc in enumerate(relevant_docs, 1):
            header = f"[Bagian {i} - Halaman {doc['metadata'].get('page', '?')}]"
            context_parts.append(f"{header}\n{doc['content']}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Step 3: Build Prompt
        prompt = self.prompt_template.format(
            context=context,
            question=question
        )
        
        # Step 4: Generate dengan Groq
        print("🧠 Generating answer with LLM...")
        messages = [
            SystemMessage(content="Anda adalah asisten AI yang akurat dan faktual."),
            HumanMessage(content=prompt)
        ]
        
        response = self.llm.invoke(messages)
        answer = response.content
        
        # Step 5: Format sources untuk response
        sources = []
        for doc in relevant_docs:
            sources.append({
                "content": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                "metadata": doc["metadata"],
                "relevance_score": round(doc["score"], 3)
            })
        
        print("✅ Answer generated\n")
        
        return {
            "answer": answer,
            "sources": sources
        }