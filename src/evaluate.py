import json
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from src.config import OUTPUT_DIR
from src.data import load_and_split_data, tokenize_splits
from src.model import load_tokenizer, load_model
from src.metrics import compute_metrics
from transformers import Trainer, TrainingArguments

def evaluate_model(trainer, test_ds):
    metrics = trainer.evaluate(eval_dataset=test_ds)
    print("Test metrics:", metrics)
    output = trainer.predict(test_ds)
    y_pred = np.argmax(output.predictions, axis=-1)
    y_true = output.label_ids
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=["HAM", "SPAM"], zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred, labels=[0, 1]))
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics

def evaluate_saved_model():
    _, _, test_ds = load_and_split_data()
    tokenizer = load_tokenizer()
    _, _, test_ds = tokenize_splits(None, None, test_ds, tokenizer) if False else (None, None, test_ds.map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=128), batched=True
    ))
    model = load_model_from_saved()
    args = TrainingArguments(output_dir=str(OUTPUT_DIR / "eval_tmp"), per_device_eval_batch_size=16, report_to="none")
    trainer = Trainer(model=model, args=args, processing_class=tokenizer, compute_metrics=compute_metrics)
    return evaluate_model(trainer, test_ds)

def load_model_from_saved():
    from transformers import AutoModelForSequenceClassification
    from src.config import MODEL_DIR
    return AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

if __name__ == "__main__":
    evaluate_saved_model()
