"""
Simple watermark detector: looks for token distribution anomalies, repeating token biases, punctuation skew.
This is a prototype; real watermark detection requires knowledge of the watermarking scheme.
"""

from collections import Counter
import math

class WatermarkAnalyzer:
    def __init__(self):
        # parameters / thresholds
        self.repetition_threshold = 0.05  # fraction of repeated tokens to flag
        self.punct_skew_threshold = 0.7

    def analyze(self, text: str):
        tokens = [t for t in text.split()]
        n = max(len(tokens), 1)
        token_counts = Counter(tokens)
        repeated = sum(1 for t, c in token_counts.items() if c > 1)
        repeat_fraction = repeated / n

        # punctuation skew: fraction of tokens that are punctuation-like
        punct_chars = set(".,;:!?()[]{}\"'`-")
        punct_tokens = sum(1 for ch in text if ch in punct_chars)
        punct_ratio = punct_tokens / max(len(text), 1)

        # naive "watermark confidence"
        watermark_confidence = 0.0
        if repeat_fraction > self.repetition_threshold:
            watermark_confidence += min((repeat_fraction - self.repetition_threshold) * 5, 0.6)
        if punct_ratio > 0.02:
            watermark_confidence += min((punct_ratio - 0.02) * 10, 0.4)

        watermark_confidence = min(max(watermark_confidence, 0.0), 1.0)
        verdict = "likely_watermarked" if watermark_confidence >= 0.5 else "unlikely_watermarked"
        return {
            "repeat_fraction": repeat_fraction,
            "punct_ratio": punct_ratio,
            "watermark_confidence": round(watermark_confidence, 3),
            "verdict": verdict,
            "notes": "Heuristic detector — replace with scheme-specific detector for production"
        }
