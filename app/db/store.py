"""
Simple storage: save uploaded docs to a directory with incremental filenames.
"""

import os
from datetime import datetime

BASE_DIR = os.path.join(os.path.dirname(__file__), "../../data/uploads")
os.makedirs(BASE_DIR, exist_ok=True)

def save_document(text: str, filename: str = None) -> str:
    if filename is None:
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        filename = f"doc_{timestamp}.txt"
    path = os.path.join(BASE_DIR, filename)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return os.path.abspath(path)
