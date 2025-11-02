"""
Compute a set of stylometric features: average sentence length, lexical diversity,
readability (textstat if available), burstiness.
"""

from typing import Dict
import math
try:
    import nltk
    nltk_available = True
    _ = nltk.data.find("tokenizers/punkt")
except Exception:
    nltk_available = False

try:
    import textstat
    textstat_available = True
except Exception:
    textstat_available = False

class Stylometry:
    def __init__(self):
        if nltk_available:
            import nltk
            try:
                nltk.data.find("tokenizers/punkt")
            except Exception:
                nltk.download("punkt")

    def analyze(self, text: str) -> Dict:
        if not text:
            return {}
        # Tokens/sentences
        if nltk_available:
            from nltk import word_tokenize, sent_tokenize
            sents = sent_tokenize(text)
            tokens = word_tokenize(text)
        else:
            sents = [s for s in text.replace("?", ".").replace("!", ".").split(".") if s.strip()]
            tokens = text.split()

        num_sents = len(sents) if sents else 1
        num_tokens = len(tokens) if tokens else 1
        avg_sent_len = sum(len(s.split()) for s in sents)/num_sents if sents else num_tokens
        lexical_diversity = len(set(tokens))/num_tokens

        # Burstiness: variance/mean of sentence lengths
        lengths = [len(s.split()) for s in sents] if sents else [num_tokens]
        mean = sum(lengths)/len(lengths)
        var = sum((l-mean)**2 for l in lengths)/len(lengths)
        burstiness = var/mean if mean > 0 else 0.0

        readability = None
        if textstat_available:
            try:
                readability = {
                    "flesch_reading_ease": textstat.flesch_reading_ease(text),
                    "smog_index": textstat.smog_index(text),
                    "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text)
                }
            except Exception:
                readability = None

        return {
            "num_sentences": num_sents,
            "num_tokens": num_tokens,
            "avg_sentence_length": round(avg_sent_len, 3),
            "lexical_diversity": round(lexical_diversity, 3),
            "burstiness": round(burstiness, 3),
            "readability": readability
        }
