from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.config import MODEL_NAME, ID2LABEL, LABEL2ID

def load_tokenizer(model_name=MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)

def load_model(model_name=MODEL_NAME):
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )
