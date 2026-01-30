"""
Service untuk mengekstrak text dari PDF dan memecah jadi chunks kecil.
Ini penting karena LLM punya limit token, jadi kita split dokumen panjang.
"""
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tempfile
import os
from app.config import get_settings

class PDFProcessor:
    def __init__(self):
        self.settings = get_settings()
        
        # Strategi splitting: recursive = pecah dulu paling besar (paragraph),
        # kalau masih kegedean, pecah lagi ke lebih kecil
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.CHUNK_SIZE,      # 500 karakter
            chunk_overlap=self.settings.CHUNK_OVERLAP, # 50 karakter overlap
            length_function=len,
            separators=[
                "\n\n",    # Pisah per paragraf dulu
                "\n",      # Kalau masih gede, pisah per line
                ". ",      # Kalau masih gede, pisah per kalimat
                " ",       # Terakhir pisah per kata
                ""
            ]
        )
    
    async def process_pdf(self, file_content: bytes, filename: str) -> List[Dict]:
        """
        Workflow:
        1. Simpan bytes ke file temporary
        2. Load dengan PyPDFLoader (baca per halaman)
        3. Split jadi chunks kecil
        4. Return list dict dengan content + metadata
        
        Returns:
            List[{"content": str, "metadata": dict}, ...]
        """
        
        # Step 1: Simpan ke file temp (PyPDFLoader butuh path file)
        suffix = f"_{filename}"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_content)
            tmp_path = tmp.name
        
        try:
            # Step 2: Load PDF
            print(f"📖 Membaca PDF: {filename}...")
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            
            total_pages = len(pages)
            print(f"✅ PDF memiliki {total_pages} halaman")
            
            # Step 3: Split dokumen
            # Dokumentasi: pages adalah list of Document objects
            chunks = self.text_splitter.split_documents(pages)
            print(f"✂️  Dibagi menjadi {len(chunks)} chunks")
            
            # Step 4: Format output
            documents = []
            for chunk in chunks:
                doc = {
                    "content": chunk.page_content.strip(),
                    "metadata": {
                        "source": filename,
                        "page": chunk.metadata.get("page", 0) + 1,  # +1 biar mulai dari 1 bukan 0
                        "total_pages": total_pages,
                        "chunk_size": len(chunk.page_content)
                    }
                }
                documents.append(doc)
            
            return documents
            
        finally:
            # Cleanup: hapus file temp meskipun error
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)