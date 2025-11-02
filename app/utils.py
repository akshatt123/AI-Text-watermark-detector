import math
import numpy as np
from typing import List

def cosine_sim(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def top_k_indices(scores, k=3):
    import numpy as np
    idx = np.argsort(scores)[::-1]
    return idx[:k].tolist()
