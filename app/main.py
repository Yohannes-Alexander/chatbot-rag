"""
Entry point aplikasi FastAPI.
Menyediakan 3 endpoint utama:
1. POST /upload-pdf  -> Upload & proses PDF
2. POST /ask         -> Tanya pertanyaan (RAG)
3. GET /health       -> Cek status sistem
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles  # untuk serve frontend
from app.models.schemas import QuestionRequest, QuestionResponse, UploadResponse
from app.services.pdf_processor import PDFProcessor
from app.services.vector_store import VectorStoreService
from app.services.rag_engine import RAGEngine
import magic
import os

# Inisialisasi FastAPI
app = FastAPI(
    title="RAG PDF System",
    description="Upload PDF document and ask questions using AI (Groq + Qdrant)",
    version="1.0.0",
    docs_url="/docs",      # Swagger UI
    redoc_url="/redoc"     # Redoc (alternative UI)
)

# CORS - Izinkan frontend (beda port) akses API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production: ganti dengan domain spesifik
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inisialisasi services (singleton)
pdf_processor = PDFProcessor()
vector_service = VectorStoreService()
rag_engine = RAGEngine()

# Buat folder uploads kalau belum ada
os.makedirs("uploads", exist_ok=True)

@app.post(
    "/upload-pdf",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload file PDF untuk di-index",
    description="Upload PDF, sistem akan extract text, split jadi chunks, dan simpan ke vector database."
)
async def upload_pdf(file: UploadFile = File(...)):
    """
    1. Validasi file type (harus PDF)
    2. Extract text & chunking
    3. Embed & save to Qdrant
    """
    try:
        # Validasi 1: Cek extension
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="File harus berformat .pdf")
        
        # Validasi 2: Cek MIME type (lebih aman)
        contents = await file.read()
        mime = magic.from_buffer(contents, mime=True)
        if mime != "application/pdf":
            raise HTTPException(status_code=400, detail=f"File bukan PDF valid (detected: {mime})")
        
        # Validasi 3: Cek size (max 10MB)
        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File terlalu besar (max 10MB)")
        
        # Proses PDF
        documents = await pdf_processor.process_pdf(contents, file.filename)
        
        if not documents:
            raise HTTPException(
                status_code=400, 
                detail="Tidak bisa mengekstrak text dari PDF (mungkin file scan/gambar)"
            )
        
        # Simpan ke vector store
        ids = vector_service.add_documents(documents)
        
        return UploadResponse(
            message=f"PDF '{file.filename}' berhasil diproses dan di-index",
            filename=file.filename,
            total_chunks=len(documents),
            total_pages=documents[0]["metadata"]["total_pages"] if documents else 0,
            document_ids=ids[:5]  # Tampilkan 5 ID pertama saja (debugging)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal error: {str(e)}"
        )

@app.post(
    "/ask",
    response_model=QuestionResponse,
    summary="Tanya pertanyaan tentang dokumen",
    description="AI akan mencari jawaban dari dokumen-dokumen yang sudah di-upload sebelumnya."
)
async def ask_question(request: QuestionRequest):
    """
    Endpoint RAG utama.
    """
    try:
        result = await rag_engine.query(request.question)
        return QuestionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Cek status koneksi ke services"""
    try:
        # Cek Qdrant
        collection_info = vector_service.client.get_collection(
            vector_service.settings.COLLECTION_NAME
        )
        vector_count = collection_info.points_count
        
        return {
            "status": "healthy",
            "services": {
                "api": "running",
                "qdrant": "connected",
                "vectors_stored": vector_count,
                "llm": "connected (Groq)"
            }
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.delete("/reset")
async def reset_database():
    """Hapus semua data (hati-hati!)"""
    vector_service.clear_collection()
    return {"message": "Database cleared"}

@app.get("/debug/vectors")
async def debug_vectors():
    """Lihat isi database (untuk debugging)"""
    try:
        # Scroll semua data
        result = vector_service.client.scroll(
            collection_name=vector_service.settings.COLLECTION_NAME,
            limit=10  # ambil 10 saja
        )[0]
        
        return {
            "total_vectors": vector_service.client.count(
                collection_name=vector_service.settings.COLLECTION_NAME
            ).count,
            "sample_data": [
                {
                    "id": point.id,
                    "content_preview": point.payload.get("content", "")[:100] + "...",
                    "page": point.payload.get("page"),
                    "source": point.payload.get("source")
                }
                for point in result
            ]
        }
    except Exception as e:
        return {"error": str(e)}
        
@app.post("/debug/search")
async def debug_search(query: str):
    """Test similarity search tanpa LLM"""
    results = vector_service.search_similar(query, k=3)
    return {
        "query": query,
        "results_found": len(results),
        "results": results
    }        
# Mount frontend folder (untuk akses HTTP localhost:8000/)
# Pastikan folder 'frontend' ada di root project
if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting server...")
    print("📚 API Docs: http://localhost:8000/docs")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)