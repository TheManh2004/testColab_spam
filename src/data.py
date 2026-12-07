import pandas as pd
from datasets import load_dataset, ClassLabel
from src.config import RAW_DATA_FILE, CLEAN_DATA_FILE, RANDOM_SEED, MAX_LENGTH

def clean_csv():
    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError(f"Đặt spam.csv vào {RAW_DATA_FILE}")
    df = None
    for enc in ["cp1252", "utf-8-sig", "utf-8", "latin1"]:
        try:
            df = pd.read_csv(RAW_DATA_FILE, encoding=enc)
            print("Đọc thành công:", enc)
            break
        except UnicodeDecodeError:
            pass
    if df is None:
        raise ValueError("Không đọc được encoding của CSV")

    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].copy()
        df.columns = ["label_name", "text"]
        df["label"] = df["label_name"].str.strip().str.lower().map({"ham": 0, "spam": 1})
        df = df[["label", "text"]]
    elif {"label", "text"}.issubset(df.columns):
        df = df[["label", "text"]].copy()
        if df["label"].dtype == object:
            df["label"] = df["label"].astype(str).str.strip().str.lower().map({"ham": 0, "spam": 1})
    else:
        raise ValueError(f"Cần cột v1/v2 hoặc label/text. Đang có: {list(df.columns)}")

    df["text"] = df["text"].astype("string").str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label", "text"])
    df = df[df["label"].isin([0, 1]) & (df["text"].str.len() > 0)]
    df["label"] = df["label"].astype("int64")
    df.to_csv(CLEAN_DATA_FILE, index=False, encoding="utf-8")
    print("Đã lưu:", CLEAN_DATA_FILE, "| shape:", df.shape)
    print(df["label"].value_counts())
    return df

def load_and_split_data():
    if not CLEAN_DATA_FILE.exists():
        clean_csv()
    ds = load_dataset("csv", data_files=str(CLEAN_DATA_FILE))["train"]
    ds = ds.cast_column("label", ClassLabel(num_classes=2, names=["HAM", "SPAM"]))
    first = ds.train_test_split(test_size=0.2, seed=RANDOM_SEED, stratify_by_column="label")
    second = first["test"].train_test_split(test_size=0.5, seed=RANDOM_SEED, stratify_by_column="label")
    train_ds, val_ds, test_ds = first["train"], second["train"], second["test"]
    print("Train:", len(train_ds), "Validation:", len(val_ds), "Test:", len(test_ds))
    return train_ds, val_ds, test_ds

def tokenize_splits(train_ds, val_ds, test_ds, tokenizer):
    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)
    return (
        train_ds.map(tok, batched=True),
        val_ds.map(tok, batched=True),
        test_ds.map(tok, batched=True)
    )

if __name__ == "__main__":
    clean_csv()
