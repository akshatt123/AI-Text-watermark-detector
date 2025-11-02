from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
from .models.ai_detector import AIDetector
from .models.stylometry import Stylometry
from .models.plagiarism_checker import PlagiarismChecker
from .models.watermark_analyzer import WatermarkAnalyzer
from .models.embeddings import EmbeddingManager

router = APIRouter()

# Instantiate modules (singleton style for simple demo)
ai_detector = AIDetector()
stylometry = Stylometry()
plag_checker = PlagiarismChecker()
watermark_analyzer = WatermarkAnalyzer()
embedding_manager = EmbeddingManager()

class TextRequest(BaseModel):
    text: str
    check_plagiarism: Optional[bool] = False  # Disabled by default
    top_k: Optional[int] = 3

@router.post("/analyze")
def analyze(req: TextRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text provided.")

    # AI detector
    ai_res = ai_detector.predict(text)

    # Stylometric features
    stylom = stylometry.analyze(text)

    # Watermark analysis
    watermark = watermark_analyzer.analyze(text)

    # Plagiarism check (embedding-based)
    plag_res = None
    if req.check_plagiarism:
        plag_res = plag_checker.check_similarity(text, top_k=req.top_k)

    response = {
        "ai_detection": ai_res,
        "stylometry": stylom,
        "watermark": watermark
    }
    # Only include plagiarism results if explicitly requested
    if req.check_plagiarism and plag_res:
        response["plagiarism"] = plag_res
    return response


@router.post("/analyze/file")
async def analyze_with_file(text: str = Form(...), file: UploadFile = File(...), check_plagiarism: Optional[bool] = Form(False), top_k: Optional[int] = Form(3)):
    """Analyze text and an uploaded file; if check_plagiarism is True, check similarity between the text and uploaded file."""
    t = text.strip()
    if not t:
        raise HTTPException(status_code=400, detail="Empty text provided.")

    # AI detector
    ai_res = ai_detector.predict(t)

    # Stylometric features
    stylom = stylometry.analyze(t)

    # Watermark analysis
    watermark = watermark_analyzer.analyze(t)

    plag_res = None
    if check_plagiarism:
        try:
            contents = await file.read()
            try:
                file_text = contents.decode('utf-8')
            except Exception:
                file_text = contents.decode('latin-1')
            plag_res = plag_checker.check_similarity(t, top_k=top_k, file_text=file_text)
        except Exception as e:
            plag_res = {"error": str(e)}

    response = {
        "ai_detection": ai_res,
        "stylometry": stylom,
        "watermark": watermark
    }
    if check_plagiarism and plag_res:
        response["plagiarism"] = plag_res
    return response

@router.get("/health")
def health():
    return {"status": "healthy"}

