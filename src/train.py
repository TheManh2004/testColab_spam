import torch
from transformers import Trainer, TrainingArguments, set_seed
from src.config import CHECKPOINT_DIR, MODEL_DIR, EPOCHS, BATCH_SIZE, LEARNING_RATE, RANDOM_SEED
from src.data import load_and_split_data, tokenize_splits
from src.model import load_model, load_tokenizer
from src.metrics import compute_metrics

def train_model(resume = False):
    set_seed(RANDOM_SEED)
    train_ds, val_ds, test_ds = load_and_split_data()
    tokenizer = load_tokenizer()
    train_ds, val_ds, test_ds = tokenize_splits(train_ds, val_ds, test_ds, tokenizer)
    model = load_model()
    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=RANDOM_SEED
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer, compute_metrics=compute_metrics
    )
    if resume:
        trainer.train(
            resume_from_checkpoint=True
        )
    else:
        trainer.train()

    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    return trainer, test_ds

if __name__ == "__main__":
    train_model()
