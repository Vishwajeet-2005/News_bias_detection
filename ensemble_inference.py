import os
import time
import json
import glob
import torch
import pandas as pd
from google import genai
from google.genai.errors import APIError
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score

# --- Configuration ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyBHk9lGQ2Wzbw8cF63V543hHIJa1SjOpRo") 
RESULTS_DIR = "./results"
MAX_SAMPLES = 10  # Change to higher number for full evaluation
DELAY_BETWEEN_REQUESTS = 3 # Automatically wait 3 seconds between API calls to avoid 429

# Mapping dictionaries
LABEL_MAP = {'left': 0, 'center': 1, 'right': 2}
ID_TO_LABEL = {0: 'Left', 1: 'Center', 2: 'Right'}

# --- Functions ---

def get_latest_checkpoint(results_dir):
    """Automatically detects the latest checkpoint inside the results directory."""
    if not os.path.exists(results_dir):
        return None
        
    checkpoints = glob.glob(os.path.join(results_dir, "checkpoint-*"))
    if not checkpoints:
        return None
        
    # Sort by checkpoint number
    checkpoints.sort(key=lambda x: int(x.split('-')[-1]))
    return checkpoints[-1]

def load_data():
    """Loads the dataset using HEADLINES (titles) instead of full article text."""
    print("Loading data...")
    df1 = pd.read_csv('data/news_article_dataset.tsv', sep='\t')
    
    # Extract only the titles for headlines
    df_left = pd.DataFrame(df1['left_story_title']).rename(columns={'left_story_title': 'text'})
    df_center = pd.DataFrame(df1['center_story_title']).rename(columns={'center_story_title': 'text'})
    df_right = pd.DataFrame(df1['right_story_title']).rename(columns={'right_story_title': 'text'})
    
    df_left['label'] = 'left'
    df_center['label'] = 'center'
    df_right['label'] = 'right'
    
    df_final = pd.concat([df_left, df_center, df_right]).dropna()
    df_final['text'] = df_final['text'].str.strip()
    df_final = df_final[df_final['text'] != ""]
    df_final = df_final.drop_duplicates().reset_index(drop=True)
    df_final['label_id'] = df_final['label'].map(LABEL_MAP)
    
    df_sample = df_final.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
    return df_sample

def get_distilbert_prediction(text, model, tokenizer, device):
    """Runs inference on the provided DistilBERT model."""
    inputs = tokenizer(text, truncation=True, padding=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=-1)
        conf, pred_id = torch.max(probs, dim=-1)
    
    return ID_TO_LABEL[pred_id.item()], round(conf.item() * 100, 2)

def call_gemini_with_retry(client, prompt, retries=3):
    """Calls Gemini API with automatic retry handling for 429 and 503 errors."""
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model='gemini-1.5-flash',
                contents=prompt,
            )
            text_resp = response.text.strip()
            # Clean markdown if present
            if text_resp.startswith("```json"):
                text_resp = text_resp[7:]
            if text_resp.startswith("```"):
                text_resp = text_resp[3:]
            if text_resp.endswith("```"):
                text_resp = text_resp[:-3]
            
            parsed = json.loads(text_resp.strip())
            return parsed.get("final_bias", "Center")
            
        except APIError as e:
            if e.code in [429, 503]:
                wait_time = 2 ** attempt * 5  # Exponential backoff (5s, 10s, 20s...)
                print(f"  [!] API Error {e.code} (Rate Limit / Unavailable). Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"  [!] Unhandled Gemini API Error: {e}")
                return "Center"
        except json.JSONDecodeError:
            print("  [!] Failed to parse JSON from Gemini. Falling back to Center.")
            return "Center"
        except Exception as e:
            print(f"  [!] Unexpected Error: {e}")
            return "Center"
            
    print("  [!] Max retries exceeded. Falling back to Center.")
    return "Center"

def get_gemini_prediction(client, headline, ml_bias=None, ml_confidence=None):
    """Generates the prompt and gets the prediction from Gemini. 
       If ml_bias is None, it acts as a standalone Gemini model."""
       
    if ml_bias and ml_confidence:
        prompt = f"""You are an advanced political bias analysis system.

A machine learning model has provided an initial prediction, but the model may be uncertain or incorrect.

IMPORTANT:

* Treat the ML prediction only as a weak supporting signal.
* If confidence is below 60, mostly rely on your own analysis.
* Make your own independent judgment from the headline.
* Return ONLY strict JSON.

Headline:
"{headline}"

ML Prediction:

* Bias: {ml_bias}
* Confidence: {ml_confidence}

Output format:
{{
"final_bias": "",
"confidence": 0,
"sentiment": "",
"biased_words": [],
"reasoning": ""
}}
"""
    else:
        prompt = f"""You are an advanced political bias analysis system.

IMPORTANT:

* Make your own independent judgment of the political bias from the headline.
* Return ONLY strict JSON.

Headline:
"{headline}"

Output format:
{{
"final_bias": "",
"confidence": 0,
"sentiment": "",
"biased_words": [],
"reasoning": ""
}}
"""
    return call_gemini_with_retry(client, prompt)

# --- Main Execution ---
def main():
    # 1. Detect Checkpoint
    checkpoint_path = get_latest_checkpoint(RESULTS_DIR)
    
    if not checkpoint_path:
        raise FileNotFoundError(
            f"\n[ERROR] No DistilBERT checkpoints found in {RESULTS_DIR}/.\n"
            "Please run your training script (run_model.py or in the notebook) first to generate a model."
        )
        
    print(f"Successfully located fine-tuned model checkpoint: {checkpoint_path}")
    
    # 2. Load DistilBERT and Tokenizer
    print("Loading tokenizer and model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint_path)
        model = DistilBertForSequenceClassification.from_pretrained(checkpoint_path, num_labels=3)
        model.to(device)
        model.eval()
        print(f"Model loaded successfully with {model.config.num_labels} labels.")
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {checkpoint_path}: {e}")

    # 3. Load Data
    df_sample = load_data()
    print(f"Sampled {MAX_SAMPLES} headline titles for evaluation.")
    
    # 4. Initialize Gemini
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # Lists for tracking accuracy
    distilbert_preds = []
    gemini_only_preds = []
    hybrid_preds = []
    true_labels = []

    print("\nStarting Evaluation...")
    for idx, row in df_sample.iterrows():
        headline = row['text']
        true_label = ID_TO_LABEL[row['label_id']]
        true_labels.append(true_label)
        
        # Mode 1: DistilBERT Only
        ml_bias, ml_conf = get_distilbert_prediction(headline, model, tokenizer, device)
        distilbert_preds.append(ml_bias)
        
        # Mode 2: Gemini Only
        gemini_bias = get_gemini_prediction(client, headline, ml_bias=None, ml_confidence=None)
        gemini_only_preds.append(gemini_bias)
        time.sleep(DELAY_BETWEEN_REQUESTS) # Prevent 429 limit
        
        # Mode 3: Hybrid Ensemble
        hybrid_bias = get_gemini_prediction(client, headline, ml_bias=ml_bias, ml_confidence=ml_conf)
        hybrid_preds.append(hybrid_bias)
        time.sleep(DELAY_BETWEEN_REQUESTS) # Prevent 429 limit
        
        if (idx + 1) % 5 == 0:
            print(f"Processed {idx + 1}/{MAX_SAMPLES} samples...")

    # 5. Evaluate and Print Results
    distilbert_acc = accuracy_score(true_labels, distilbert_preds) * 100
    gemini_acc = accuracy_score(true_labels, gemini_only_preds) * 100
    hybrid_acc = accuracy_score(true_labels, hybrid_preds) * 100

    print("\n" + "=" * 40)
    print(f"EVALUATION RESULTS (N={MAX_SAMPLES} headlines)")
    print("=" * 40)
    print(f"1. DistilBERT Only Accuracy : {distilbert_acc:.2f}%")
    print(f"2. Gemini Only Accuracy     : {gemini_acc:.2f}%")
    print(f"3. Hybrid Ensemble Accuracy : {hybrid_acc:.2f}%")
    print("=" * 40)

if __name__ == "__main__":
    main()
