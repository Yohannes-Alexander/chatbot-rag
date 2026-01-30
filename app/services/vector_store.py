"""
Service untuk mengelola Vector Database (Qdrant).
Tugasnya: embed text jadi vector dan similarity search.
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_huggingface import HuggingFaceEmbeddings
from app.config import get_settings
from typing import List, Dict, Optional
import uuid

class VectorStoreService:
    def __init__(self):
        self.settings = get_settings()
        
        # 1. Inisialisasi Embedding Model (lokal, gratis)
        # all-MiniLM-L6-v2 menghasilkan vector 384 dimensi
        print(f"🔄 Loading embedding model: {self.settings.EMBEDDING_MODEL}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.settings.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},  # ubah ke 'cuda' kalau punya GPU
            encode_kwargs={'normalize_embeddings': True}  # Penting untuk cosine similarity
        )
        print("✅ Embedding model ready")
        
        # 2. Koneksi ke Qdrant
        self.client = QdrantClient(
            host=self.settings.QDRANT_HOST,
            port=self.settings.QDRANT_PORT
        )
        
        # 3. Setup collection (table di SQL)
        self._ensure_collection()
    
    def _ensure_collection(self):
        """Cek apakah collection sudah ada, kalau belum buat baru"""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.settings.COLLECTION_NAME for c in collections)
        
        if not exists:
            print(f"📦 Creating collection: {self.settings.COLLECTION_NAME}")
            self.client.create_collection(
                collection_name=self.settings.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=384,  # Dimensi dari all-MiniLM-L6-v2
                    distance=Distance.COSINE  # Metode similarity (0-1, semakin besar semakin mirip)
                )
            )
            print("✅ Collection created")
        else:
            print(f"📦 Using existing collection: {self.settings.COLLECTION_NAME}")
    
    def add_documents(self, documents: List[Dict]) -> List[str]:
        """
        Embed dan simpan dokumen ke Qdrant.
        
        Args:
            documents: List of {"content": str, "metadata": dict}
        
        Returns:
            List of document IDs
        """
        ids = []
        points = []
        
        print(f"🔧 Embedding {len(documents)} chunks...")
        
        for doc in documents:
            # Generate ID unik
            doc_id = str(uuid.uuid4())
            ids.append(doc_id)
            
            # Embed text jadi vector (384 dimensi)
            vector = self.embeddings.embed_query(doc["content"])
            
            # Buat point untuk Qdrant
            point = PointStruct(
                id=doc_id,
                vector=vector,
                payload={
                    "content": doc["content"],
                    **doc["metadata"]  # Unpack metadata (page, source, dll)
                }
            )
            points.append(point)
        
        # Batch upload ke Qdrant
        self.client.upsert(
            collection_name=self.settings.COLLECTION_NAME,
            points=points
        )
        
        print(f"✅ Saved {len(points)} vectors to Qdrant")
        return ids
    
    def search_similar(self, query: str, k: int = 4) -> List[Dict]:
        """
        Cari dokumen paling mirip dengan pertanyaan user.
        """
        # 1. Embed query jadi vector
        query_vector = self.embeddings.embed_query(query)
        
        # 2. Search di Qdrant - HAPUS score_threshold agar selalu return hasil
        results = self.client.search(
            collection_name=self.settings.COLLECTION_NAME,
            query_vector=query_vector,
            limit=k,
            with_payload=True
            # HAPUS: score_threshold=0.7  <-- Ini penyebabnya!
        )
        
        # 3. Format output
        documents = []
        for result in results:
            documents.append({
                "content": result.payload["content"],
                "metadata": {k: v for k, v in result.payload.items() if k != "content"},
                "score": result.score
            })
            print(f"  📄 Found: score={result.score:.3f}, page={result.payload.get('page', '?')}")
        
        return documents
    
    def clear_collection(self):
        """Hapus semua data (untuk testing)"""
        self.client.delete_collection(self.settings.COLLECTION_NAME)
        self._ensure_collection()