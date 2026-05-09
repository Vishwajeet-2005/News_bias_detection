import os
import json
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from transformers import (
    DistilBertTokenizerFast, 
    DistilBertForSequenceClassification, 
    Trainer, 
    TrainingArguments, 
    EarlyStoppingCallback
)

# --- Configuration ---
RESULTS_DIR = "./results"
MAX_LENGTH = 64
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

LABEL_MAP = {'left': 0, 'center': 1, 'right': 2}
ID_TO_LABEL = {0: 'Left', 1: 'Center', 2: 'Right'}

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Check GPU ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type != 'cuda':
    print("\n[WARNING] GPU not detected. Training on CPU will be extremely slow.")
    print("If you are in Google Colab, go to Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU.\n")

# --- 1. Load Dataset ---
print("Loading dataset (Headlines only)...")
try:
    df1 = pd.read_csv('data/news_article_dataset.tsv', sep='\t')
    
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
    
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

# --- 2. Train/Test Split (Stratified) ---
print("Splitting data...")
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df_final['text'].tolist(),
    df_final['label_id'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df_final['label_id']
)
print(f"Train samples: {len(train_texts)} | Test samples: {len(test_texts)}")

# --- 3. Tokenization ---
print("Tokenizing texts...")
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LENGTH)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=MAX_LENGTH)

# --- 4. PyTorch Dataset ---
class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = NewsDataset(train_encodings, train_labels)
test_dataset = NewsDataset(test_encodings, test_labels)

# --- 5. Model Initialization ---
print("Initializing model...")
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3)
model.to(device)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# --- 6. Trainer Setup ---
training_args = TrainingArguments(
    output_dir=RESULTS_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    eval_strategy="epoch",            # Evaluate at the end of each epoch
    save_strategy="epoch",            # Save at the end of each epoch
    load_best_model_at_end=True,      # Load the best model when finished
    metric_for_best_model="f1",       # Use F1 to determine the best model
    greater_is_better=True,
    logging_dir='./logs',
    logging_steps=50,
    report_to="none"                  # Disable wandb/tensorboard for clean local run
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] # Stop if no improvement after 2 epochs
)

# --- 7. Training ---
print("Starting training...")
trainer.train()

# --- 8. Final Evaluation & Saving ---
print("\nEvaluating best model on test set...")
eval_results = trainer.evaluate()
print("-" * 30)
print(f"Validation Loss: {eval_results.get('eval_loss', 0):.4f}")
print(f"Accuracy:        {eval_results.get('eval_accuracy', 0):.4f}")
print(f"F1 Score:        {eval_results.get('eval_f1', 0):.4f}")
print("-" * 30)

print("\nGenerating Predictions for Classification Report...")
predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = predictions.label_ids

print("\n--- Classification Report ---")
target_names = ['Left (0)', 'Center (1)', 'Right (2)']
print(classification_report(y_true, y_pred, target_names=target_names))

print("--- Confusion Matrix ---")
print(confusion_matrix(y_true, y_pred))

print("\nSaving best model, tokenizer, and label mapping...")
final_model_path = os.path.join(RESULTS_DIR, "final_best_model")
trainer.save_model(final_model_path)
tokenizer.save_pretrained(final_model_path)

# Save the label mapping as a JSON
mapping_path = os.path.join(final_model_path, "label_mapping.json")
with open(mapping_path, "w") as f:
    json.dump({"LABEL_MAP": LABEL_MAP, "ID_TO_LABEL": ID_TO_LABEL}, f, indent=4)

print(f"\n[SUCCESS] Production model saved successfully to: {final_model_path}")
print("You can now run ensemble_inference.py using this checkpoint path.")
