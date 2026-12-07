import torch
from transformers import pipeline
from src.config import MODEL_DIR

def load_classifier(model_path=MODEL_DIR):
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text-classification", model=str(model_path), tokenizer=str(model_path), device=device)

if __name__ == "__main__":
    clf = load_classifier()
    samples = ["Congratulations! You won a free prize", "Hey, are you coming to school today?"]
    for text, result in zip(samples, clf(samples)):
        print(text, "=>", result)
