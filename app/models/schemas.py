"""
Pydantic models untuk validasi input/output API.
Ini memastikan data yang masuk & keluar sesuai format.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class QuestionRequest(BaseModel):
    """Input untuk endpoint /ask"""
    question: str = Field(
        ..., 
        min_length=3, 
        description="Pertanyaan tentang isi dokumen",
        example="Apa kesimpulan dari laporan ini?"
    )

class SourceDocument(BaseModel):
    """Metadata sumber dokumen"""
    content: str
    metadata: Dict[str, Any]
    relevance_score: float

class QuestionResponse(BaseModel):
    """Output dari endpoint /ask"""
    answer: str
    sources: List[SourceDocument]

class UploadResponse(BaseModel):
    """Output dari endpoint upload PDF"""
    message: str
    filename: str
    total_chunks: int
    total_pages: int
    document_ids: List[str]