# AI Text Watermark Detector

Lightweight toolkit and API for detecting AI-generated text, stylometric analysis, watermark heuristics and plagiarism/similarity checks.

This repository provides:
+- A FastAPI backend (`app/`) exposing analysis endpoints.
+- A Streamlit front-end (`streamlit_app/ui.py`) for interactive use.
+- Model-backed AI detection using a pretrained detector (cached locally after first download).
+- A heuristic watermark analyzer and a stylometry feature extractor.
+- A plagiarism checker with optional corpus search and file-upload comparison.

## Features
+- AI detection (RoBERTa-based detector) — returns AI/human probabilities, label and confidence bands.
+- Stylometry analysis — token/sentence counts, lexical diversity, readability metrics.
+- Watermark analysis (heuristic) — repeat fraction, punctuation ratio and a combined watermark confidence score.
+- Plagiarism / similarity — FAISS-backed search when available, or simple cosine fallback. File upload support to compare an input text against a user-supplied file.

## Repository structure
```
AI Text Watermark Detector/
├─ main.py
├─ pyproject.toml
├─ requirements.txt
├─ README.md
├─ app/
│  ├─ __init__.py
│  ├─ main.py               # FastAPI app entrypoint
│  ├─ routes.py             # API route definitions
│  ├─ config.py             # Configuration and constants
│  ├─ utils.py              # Utility helpers (cosine_sim etc.)
│  ├─ db/
│  │  ├─ store.py
│  │  └─ vector_db.py
│  ├─ models/
│  │  ├─ ai_detector.py     # AI detection model wrapper
│  │  ├─ embeddings.py      # Embedding manager (Sentence-Transformers + FAISS)
│  │  ├─ plagiarism_checker.py
│  │  ├─ stylometry.py
│  │  └─ watermark_analyzer.py
│  └─ ...
├─ data/
│  ├─ train_data.csv
│  └─ plagiarism_corpus/
│     ├─ academic_essay_4.txt
│     ├─ blog_article_2.txt
│     └─ news_story_3.txt
├─ notebooks/
│  └─ model_training.ipynb
├─ streamlit_app/
│  └─ ui.py                 # Streamlit user interface
└─ tests/
	├─ test_api.py
	└─ test_models.py
```

## Quickstart

Install dependencies

```powershell
uv init
uv venv
.\.venv\Scripts\Activate
uv add -r requirements.txt

```

Run the backend API

```powershell
# from project root
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open the Streamlit UI 

```powershell
streamlit run streamlit_app/ui.py
```

## API

POST /api/analyze

Request JSON

```json
{
	"text": "Text to analyze",
	"check_plagiarism": false,
	"top_k": 3
}
```

Response (abridged)

```json
{
	"ai_detection": {
		"ai_probability": 0.69,
		"human_probability": 0.31,
		"label": "AI",
		"confidence": "high",
		"model": "roberta-base-openai-detector"
	},
	"stylometry": { /* stylometry fields */ },
	"watermark": {
		"repeat_fraction": 0.0,
		"punct_ratio": 0.03,
		"watermark_confidence": 0.063,
		"verdict": "unlikely_watermarked"
	}
}
```

POST /api/analyze/file

Multipart form endpoint for analyzing `text` and an uploaded `file` (useful to directly compare the given text to an uploaded document). Fields:
+- `text` (form field)
+- `file` (file upload)
+- `check_plagiarism` (form boolean)
+- `top_k` (form int)

Example curl (file upload):

```powershell
curl -X POST "http://127.0.0.1:8000/api/analyze/file" `
	-F "text=Text you want to check" `
	-F "file=@C:\path\to\file.txt" `
	-F "check_plagiarism=true" `
	-F "top_k=3"
```

## Understanding the Watermark Analysis

The built-in watermark analyzer is a heuristic prototype. It computes two simple signals and combines them into a single `watermark_confidence` score (0.0–1.0):

+- `repeat_fraction`: fraction of token types that appear more than once divided by the total token count. A high value may indicate repeated token selection biases used by some watermarking schemes.
+- `punct_ratio`: ratio of punctuation characters to total characters. Some watermarking schemes alter punctuation patterns.

Computation (summary):
+- If `repeat_fraction` exceeds a small threshold (default 0.05) it contributes up to 0.6 to the confidence.
+- If `punct_ratio` exceeds a small baseline (default 0.02) it contributes up to 0.4.
+- The two contributions are summed and clamped to [0,1].
+- `verdict` is `likely_watermarked` when confidence >= 0.5, otherwise `unlikely_watermarked`.

Important: this is a heuristic detector and not scheme-aware. For reliable watermark detection you need a detector matched to the watermarking algorithm or a calibrated statistical approach trained with labeled data.

## Stylometry Analysis (what the numbers mean)

The stylometry module computes a set of interpretable features useful for characterizing writing style:

+- `num_tokens`, `num_sentences`, `avg_sentence_length` — basic length and complexity measures.
+- `lexical_diversity` — unique tokens / total tokens; higher values usually indicate more diverse vocabulary (often human writing).
+- `burstiness` — measure of variability in sentence/token lengths.
+- Readability metrics: Flesch Reading Ease, SMOG index, Flesch–Kincaid grade level.

These features are intended for exploratory analysis and can be combined with model-based detectors for improved accuracy.

## Plagiarism / Similarity

+- The `EmbeddingManager` uses `sentence-transformers` when available to embed documents and FAISS for fast nearest-neighbor search. If FAISS is not available, the code falls back to a numpy-based cosine similarity search.
+- You can upload a file in the Streamlit UI or use `/api/analyze/file` to compare the provided input text directly against an uploaded document.

## Tips for Improving Detection Quality

+- Use a well-balanced training / validation set to calibrate thresholds and perform temperature scaling on logits if re-training.
+- Ensemble multiple detectors or features (statistical + model) for robustness.
+- For watermark detection, prefer scheme-aware detectors when a watermarking method is known.



