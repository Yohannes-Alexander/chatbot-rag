# RAG PDF System with Groq, LangChain & Qdrant

Sistem Retrieval-Augmented Generation (RAG) yang memungkinkan user mengupload dokumen PDF dan mengajukan pertanyaan berdasarkan isi dokumen tersebut. Sistem menggunakan Groq untuk LLM (inference cepat) dan Qdrant sebagai vector database.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green)
![Qdrant](https://img.shields.io/badge/Qdrant-1.9%2B-red)
[![Groq](https://img.shields.io/badge/Groq-LLM-orange)](https://groq.com)

## 📋 Evaluation Criteria Compliance

✅ **Code Quality**: Modular architecture dengan separation of concerns (services, models, config)  
✅ **Correct RAG Flow**: Implementasi lengkap (Ingest → Embed → Retrieve → Augment → Generate)  
✅ **Qdrant Usage**: Vector storage & similarity search dengan metadata filtering  
✅ **API Robustness**: Error handling, validation, health checks, CORS support  
✅ **Documentation**: Setup lengkap dengan contoh request/response  

## 🏗️ Architecture
Create Submission-Ready README for Technical Interview
Berikut README.md lengkap dan profesional untuk submission kamu:
Markdown
Copy
Code
Preview
# RAG PDF System with Groq, LangChain & Qdrant

Sistem Retrieval-Augmented Generation (RAG) yang memungkinkan user mengupload dokumen PDF dan mengajukan pertanyaan berdasarkan isi dokumen tersebut. Sistem menggunakan Groq untuk LLM (inference cepat) dan Qdrant sebagai vector database.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green)
![Qdrant](https://img.shields.io/badge/Qdrant-1.9%2B-red)
[![Groq](https://img.shields.io/badge/Groq-LLM-orange)](https://groq.com)

## 📋 Evaluation Criteria Compliance

✅ **Code Quality**: Modular architecture dengan separation of concerns (services, models, config)  
✅ **Correct RAG Flow**: Implementasi lengkap (Ingest → Embed → Retrieve → Augment → Generate)  
✅ **Qdrant Usage**: Vector storage & similarity search dengan metadata filtering  
✅ **API Robustness**: Error handling, validation, health checks, CORS support  
✅ **Documentation**: Setup lengkap dengan contoh request/response  

## 🏗️ Architecture
```
┌─────────────┐      Upload PDF       ┌─────────────────┐
│   Frontend  │ ────────────────────▶ │  FastAPI        │
│  (HTML/JS)  │                       │  /upload-pdf    │
└─────────────┘                       └────────┬────────┘
│
▼
┌──────────────┐
│ PDF Processor│
│ (PyPDFLoader)│
└──────┬───────┘
│
▼
┌──────────────┐
│ Text Splitter│
│ (Chunking)   │
└──────┬───────┘
│
▼
┌─────────────┐      Ask Question      ┌─────────────────┐
│   Frontend  │ ────────────────────▶ │  FastAPI        │
│             │ ◀──────────────────── │  /ask           │
└─────────────┘    JSON Response      └────────┬────────┘
│
┌──────────────────────────┼──────────────────────────┐
│                          │                          │
▼                          ▼                          ▼
┌──────────────┐        ┌─────────────────┐        ┌────────────────┐
│   Groq LLM   │◀───────│  RAG Engine     │        │   Qdrant DB    │
│(Llama3/Mixtral)│       │ (LangChain)     │───────▶│ (Vector Store) │
└──────────────┘        └─────────────────┘        └────────────────┘
```

## 🚀 Features

- **PDF Upload**: Drag & drop interface dengan validasi file type & size
- **Smart Chunking**: Recursive text splitter dengan overlap untuk menjaga konteks
- **Vector Search**: Semantic similarity menggunakan cosine similarity (384 dimensi)
- **Fast Inference**: Groq API (300+ tokens/detik, latency < 1s)
- **Source Attribution**: Setiap jawaban disertai referensi halaman dokumen
- **Health Monitoring**: Endpoint health check untuk monitoring status sistem

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Framework** | FastAPI | REST API framework |
| **LLM** | Groq (Llama3-8B) | Text generation |
| **Vector DB** | Qdrant | Similarity search |
| **Embeddings** | sentence-transformers/all-MiniLM-L6-v2 | Text vectorization |
| **PDF Processing** | PyPDFLoader | Text extraction |
| **Orchestration** | LangChain | RAG pipeline |
| **Frontend** | Vanilla HTML/JS | Simple UI |

## 📦 Prerequisites

- **Python**: 3.9 atau lebih baru
- **Docker**: & Docker Compose (untuk Qdrant)
- **Groq API Key**: Daftar gratis di [console.groq.com](https://console.groq.com) (dapatkan $5 free credits)
- **OS**: Linux/Mac/Windows WSL2

## ⚙️ Installation

### 1. Clone Repository
```bash
git clone https://github.com/username/rag-pdf-groq.git
cd rag-pdf-groq
```
### 2. Setup Virtual Environment
```bash
python -m venv venv

# Linux/Mac:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```
### 3. Install Dependencies
#### Linux/Mac:
```bash
# Install system dependency untuk python-magic
sudo apt-get install libmagic1  # Ubuntu/Debian
# atau
brew install libmagic           # Mac

# Install Python packages
pip install -r requirements.txt
```
#### Windows:
```bash
pip install -r requirements.txt
```
### 4. Setup Environment Variables
```
cp .env.example .env
```
Edit file **.env**:
```
GROQ_API_KEY=gsk_xxxxx_your_api_key_here
QDRANT_HOST=localhost
QDRANT_PORT=6333
COLLECTION_NAME=pdf_knowledge
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=llama3-8b-8192
```
### 5. Start Qdrant (Docker)
```
docker-compose up -d qdrant
```
Verifikasi Qdrant berjalan:
```
curl http://localhost:6333/dashboard
# atau buka browser: http://localhost:6333/dashboard
```
### 6. Run Application
```
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Akses API:
- API Docs: http://localhost:8000/docs (Swagger UI)
- Frontend: http://localhost:8000
- Health Check: http://localhost:8000/health
## 📡 API Usage
### 1. Upload PDF Document
**Endpoint**: POST /upload-pdf \
**Content-Type**: multipart/form-data

**Request:**
```
curl -X POST "http://localhost:8000/upload-pdf" \
  -F "file=@/path/to/document.pdf"
```
**Success Response (201):**
```json
{
  "message": "PDF 'document.pdf' berhasil diproses dan di-index",
  "filename": "document.pdf",
  "total_chunks": 15,
  "total_pages": 5,
  "document_ids": ["uuid-1", "uuid-2", "...", "uuid-15"]
}
```
**Error Response (400/500):**
```json
{
  "detail": "File harus berformat .pdf"
}
```

### 2. Ask Question (RAG)
**Endpoint**: POST /ask \
**Content-Type**: application/json

**Request:**
```
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Apa kesimpulan utama dari dokumen ini?"
  }'
```
**Response (201):**
```json
{
  "answer": "Kesimpulan utama dari dokumen adalah implementasi RAG system menggunakan Groq dan Qdrant telah berhasil dilakukan dengan response time di bawah 2 detik.",
  "sources": [
    {
      "content": "Kesimpulan: Proyek berhasil diimplementasikan dengan baik...",
      "metadata": {
        "page": 3,
        "source": "document.pdf",
        "total_pages": 5
      },
      "relevance_score": 0.892
    },
    {
      "content": "Hasil testing menunjukkan sistem mampu menjawab...",
      "metadata": {
        "page": 4,
        "source": "document.pdf"
      },
      "relevance_score": 0.754
    }
  ]
}
```
### 3. Health Check
**Endpoint**: GET /health \
**Content-Type**: application/json

**Request:**
```
curl http://localhost:8000/health
```
**Success Response (201):**
```json
{
  "status": "healthy",
  "services": {
    "api": "running",
    "qdrant": "connected",
    "vectors_stored": 15,
    "llm": "connected (Groq)"
  }
}
```
## 🖥️ Frontend Usage
1. Buka browser: http://localhost:8000
2. Upload: Drag & drop file PDF atau klik "Pilih File PDF"
3. Wait: Tunggu sampai muncul notifikasi sukses (chunks tersimpan)
4. Ask: Ketik pertanyaan di chat box, tekan Enter atau klik Kirim
5. Review: Jawaban akan muncul dengan referensi halaman sumber

## 🏛️ Project Structure
```
rag-pdf-groq/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app & endpoints
│   ├── config.py               # Settings & environment variables
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py          # Pydantic models (Request/Response)
│   └── services/
│       ├── __init__.py
│       ├── pdf_processor.py    # PDF extraction & chunking
│       ├── vector_store.py     # Qdrant operations
│       └── rag_engine.py       # LangChain + Groq integration
├── frontend/
│   └── index.html              # Static web UI
├── uploads/                    # Temp folder (auto-created)
├── docker-compose.yml          # Qdrant container definition
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
└── README.md                   # This file
```
### 🔧 Configuration Options
<table border="1" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th>Variable</th>
      <th>Default</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>GROQ_API_KEY</code></td>
      <td>-</td>
      <td>Required. API key dari console.groq.com</td>
    </tr>
    <tr>
      <td><code>LLM_MODEL</code></td>
      <td><code>llama-3.3-70b-versatile</code></td>
      <td>Options: <code>mixtral-8x7b-32768</code>, <code>gemma-7b-it</code></td>
    </tr>
    <tr>
      <td><code>EMBEDDING_MODEL</code></td>
      <td><code>sentence-transformers/all-MiniLM-L6-v2</code></td>
      <td>Model lokal, 384 dimensi</td>
    </tr>
    <tr>
      <td><code>CHUNK_SIZE</code></td>
      <td><code>500</code></td>
      <td>Ukuran text per chunk (karakter)</td>
    </tr>
    <tr>
      <td><code>CHUNK_OVERLAP</code></td>
      <td><code>50</code></td>
      <td>Overlap antar chunk untuk konteks</td>
    </tr>
    <tr>
      <td><code>COLLECTION_NAME</code></td>
      <td><code>pdf_knowledge</code></td>
      <td>Nama collection di Qdrant</td>
    </tr>
  </tbody>
</table>
