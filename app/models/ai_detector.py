#############
# The below code is our initial attempt to used a trained a custom model for AI text detection by me in the notebooks/model_training.ipynb file.
# However,due to limited training data, the model tends to overfit and does not generalize
#############

# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
# from typing import Dict
# import os
# from pathlib import Path

# # Default to the local `saved_models` directory next to this file. This avoids
# # passing an absolute filesystem path that doesn't exist to the HF hub (which
# # would cause HF to treat the string as a repo id and raise the validation
# # error you saw). If you trained and saved your model under
# # `app/models/saved_models`, this will resolve to that folder.
# DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "saved_models"
# model_dir = str(DEFAULT_MODEL_DIR)

# class AIDetector:
#     def __init__(self, model_dir : str = model_dir):
#         self.model_dir = os.path.abspath(model_dir)
#         self.use_transformers = False

#         # If the configured path doesn't exist, don't try to load from it.
#         # Hugging Face helpers sometimes interpret non-existing strings as
#         # repo ids (and validate them), which is the cause of the error
#         # reported: 'Repo id must use alphanumeric chars ...'.
#         if not os.path.isdir(self.model_dir):
#             print(f"⚠️ Model directory not found at {self.model_dir}. Skipping transformer load.")
#             self.use_transformers = False
#             return

#         try:
#             self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
#             self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
#             self.use_transformers = True
#         except Exception as e:
#             print("⚠️ Could not load transformer model:", e)
#             self.use_transformers = False

#     def predict(self, text: str) -> Dict:
#         if self.use_transformers:
#             try:
#                 inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
                
#                 # Get logits and apply temperature scaling (T=1.5 reduces overconfidence)
#                 with torch.no_grad():
#                     logits = self.model(**inputs).logits / 1.5  # temperature scaling
                
#                 # Get probabilities
#                 probs = torch.softmax(logits, dim=1)[0].tolist()
#                 ai_prob = float(probs[1])  # index 1 = AI class
                
#                 # Apply confidence thresholds:
#                 # - If prob is between 0.4-0.6, mark as "Uncertain"
#                 # - Use higher threshold (0.65) for "AI" classification
#                 # - Scale very high probabilities down slightly
#                 if 0.4 <= ai_prob <= 0.6:
#                     label = "Uncertain"
#                     # Scale confidence to show uncertainty
#                     ai_prob = 0.5 + (ai_prob - 0.5) * 0.5  # reduce confidence near middle
#                 else:
#                     # Require higher confidence for AI label
#                     label = "AI" if ai_prob >= 0.65 else "Human"
#                     # Slightly reduce very high confidences
#                     if ai_prob > 0.8:
#                         ai_prob = 0.8 + (ai_prob - 0.8) * 0.5
                
#                 return {
#                     "ai_probability": ai_prob,
#                     "label": label,
#                     "confidence": "low" if 0.4 <= ai_prob <= 0.6 else "medium" if 0.6 < ai_prob < 0.8 else "high",
#                     "model": self.model_dir
#                 }
#             except Exception as e:
#                 print("⚠️ Prediction failed:", e)

#         # fallback heuristic with more balanced features
#         tokens = text.split()
#         num_tokens = len(tokens) if tokens else 1
#         sentences = [s for s in text.replace("?", ".").replace("!", ".").split(".") if s.strip()]
#         avg_sent_len = sum(len(s.split()) for s in sentences)/len(sentences) if sentences else num_tokens
        
#         # Calculate more nuanced features
#         lexical_diversity = len(set(tokens))/num_tokens
#         sentence_variance = np.std([len(s.split()) for s in sentences]) if len(sentences) > 1 else 0
        
#         # Start with neutral score
#         score = 0.5
        
#         # Lexical diversity (human writers tend to have higher diversity)
#         if lexical_diversity > 0.7:  # high diversity -> likely human
#             score -= 0.15
#         elif lexical_diversity < 0.4:  # very low diversity -> likely AI
#             score += 0.15
            
#         # Sentence length variance (humans tend to vary more)
#         if sentence_variance > 5:  # high variance -> likely human
#             score -= 0.1
        
#         # Very long avg sentence length -> likely human
#         if avg_sent_len > 25:
#             score -= 0.15
#         elif avg_sent_len < 8:  # very short -> slight AI signal
#             score += 0.05
            
#         # Bound the score and apply uncertainty band
#         ai_prob = min(max(score, 0.2), 0.8)  # limit extreme probabilities
        
#         # Apply same confidence bands as transformer model
#         if 0.4 <= ai_prob <= 0.6:
#             label = "Uncertain"
#             confidence = "low"
#         else:
#             label = "AI" if ai_prob >= 0.65 else "Human"
#             confidence = "medium" if 0.6 < ai_prob < 0.8 else "high"
            
#         return {
#             "ai_probability": ai_prob,
#             "label": label,
#             "confidence": confidence,
#             "model": "heuristic"
#         }


###############
# The below code uses a Hugging Face transformer model(roberta-base-openai-detector) for AI text detection as
# our trained model is overfiiting on limited data.and also not giving accurate results.
###############

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Dict
import os
from pathlib import Path

# Model constants
MODEL_ID = "roberta-base-openai-detector"  # OpenAI's detector (public model)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Number of labels for classification
NUM_LABELS = 2  # [human, ai]

# Cache directory for models
CACHE_DIR = Path(__file__).resolve().parent / "model_cache"
CACHE_DIR.mkdir(exist_ok=True)

class AIDetector:
    def __init__(self):
        """Initialize the DeBERTa-v3 model for AI text detection."""
        try:
            # Load tokenizer and model from Hugging Face Hub or cache
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID, 
                cache_dir=CACHE_DIR,
                local_files_only=False  # Allow downloading if not in cache
            )
            
            # Load model and configure for binary classification
            self.model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_ID,
                cache_dir=CACHE_DIR,
                num_labels=NUM_LABELS,  # Binary classification: [human, ai]
                problem_type="single_label_classification",
                local_files_only=False
            ).to(DEVICE)
            
            # Set model to evaluation mode
            self.model.eval()
            print(f"✅ Loaded AI detection model ({MODEL_ID}) successfully")
            self.is_ready = True
            
        except Exception as e:
            print(f"⚠️ Could not load AI detection model: {e}")
            self.is_ready = False

    def predict(self, text: str) -> Dict:
        """
        Detect if text is AI-generated using DeBERTa-v3 model.
        Returns dict with probability, label, and confidence.
        """
        if not self.is_ready:
            return {
                "error": "Model not initialized properly",
                "ai_probability": 0.5,
                "label": "Error",
                "confidence": "none",
                "model": MODEL_ID
            }

        try:
            # Prepare input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(DEVICE)

            # Get model prediction
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)[0]
                
                # Get human/AI probabilities
                human_prob = float(probabilities[0])
                ai_prob = float(probabilities[1])
                
                # Apply confidence thresholds for more balanced predictions
                if 0.45 <= ai_prob <= 0.55:
                    label = "Uncertain"
                    confidence = "low"
                elif 0.35 <= ai_prob <= 0.65:
                    confidence = "medium"
                    label = "AI" if ai_prob > 0.5 else "Human"
                else:
                    confidence = "high"
                    label = "AI" if ai_prob > 0.5 else "Human"

                # Scale down very high probabilities to avoid overconfidence
                if ai_prob > 0.85:
                    ai_prob = 0.85 + (ai_prob - 0.85) * 0.5
                elif ai_prob < 0.15:
                    ai_prob = 0.15 - (0.15 - ai_prob) * 0.5

                return {
                    "ai_probability": ai_prob,
                    "human_probability": human_prob,
                    "label": label,
                    "confidence": confidence,
                    "model": MODEL_ID
                }

        except Exception as e:
            print(f"⚠️ Prediction failed: {e}")
            return {
                "error": str(e),
                "ai_probability": 0.5,
                "label": "Error",
                "confidence": "none",
                "model": MODEL_ID
            }

        # fallback heuristic with more balanced features
        tokens = text.split()
        num_tokens = len(tokens) if tokens else 1
        sentences = [s for s in text.replace("?", ".").replace("!", ".").split(".") if s.strip()]
        avg_sent_len = sum(len(s.split()) for s in sentences)/len(sentences) if sentences else num_tokens
        
        # Calculate more nuanced features
        lexical_diversity = len(set(tokens))/num_tokens
        sentence_variance = np.std([len(s.split()) for s in sentences]) if len(sentences) > 1 else 0
        
        # Start with neutral score
        score = 0.5
        
        # Lexical diversity (human writers tend to have higher diversity)
        if lexical_diversity > 0.7:  # high diversity -> likely human
            score -= 0.15
        elif lexical_diversity < 0.4:  # very low diversity -> likely AI
            score += 0.15
            
        # Sentence length variance (humans tend to vary more)
        if sentence_variance > 5:  # high variance -> likely human
            score -= 0.1
        
        # Very long avg sentence length -> likely human
        if avg_sent_len > 25:
            score -= 0.15
        elif avg_sent_len < 8:  # very short -> slight AI signal
            score += 0.05
            
        # Bound the score and apply uncertainty band
        ai_prob = min(max(score, 0.2), 0.8)  # limit extreme probabilities
        
        # Apply same confidence bands as transformer model
        if 0.4 <= ai_prob <= 0.6:
            label = "Uncertain"
            confidence = "low"
        else:
            label = "AI" if ai_prob >= 0.65 else "Human"
            confidence = "medium" if 0.6 < ai_prob < 0.8 else "high"
            
        return {
            "ai_probability": ai_prob,
            "label": label,
            "confidence": confidence,
            "model": "heuristic"
        }
