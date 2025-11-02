from app.models.ai_detector import AIDetector
from app.models.stylometry import Stylometry
from app.models.watermark_analyzer import WatermarkAnalyzer
from app.models.plagiarism_checker import PlagiarismChecker

def test_ai_detector():
    det = AIDetector()
    res = det.predict("This is a simple human like sentence.")
    assert "ai_probability" in res

def test_stylometry():
    s = Stylometry()
    res = s.analyze("This is sentence one. This is sentence two.")
    assert "avg_sentence_length" in res

def test_watermark():
    w = WatermarkAnalyzer()
    res = w.analyze("repeat repeat repeat unique tokens repeat")
    assert "watermark_confidence" in res

def test_plagiarism_no_corpus():
    p = PlagiarismChecker()
    res = p.check_similarity("some random text", top_k=1)
    assert "matches" in res
