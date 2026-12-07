# Spam Fine-tuning với BERT

## Chạy trên Colab
1. Đặt `spam.csv` vào `data/`.
2. Mở `notebooks/02_training.ipynb` bằng Colab.
3. Sửa `PROJECT_DIR` cho đúng đường dẫn thư mục.
4. Chạy lần lượt các cell.

## Cấu trúc
- `data/`: CSV gốc và CSV đã clean
- `src/config.py`: cấu hình
- `src/data.py`: clean, split, tokenize
- `src/model.py`: tải BERT/tokenizer
- `src/metrics.py`: KPI
- `src/train.py`: huấn luyện
- `src/evaluate.py`: đánh giá
- `src/predict.py`: dự đoán
- `outputs/`: checkpoint, model cuối và metrics

## Chạy local
```bash
pip install -r requirements.txt
python -m src.data
python -m src.train
python -m src.evaluate
python -m src.predict
```

`src/data.py` hỗ trợ CSV SMS gốc (`v1`, `v2`) hoặc CSV đã chuẩn hóa (`label`, `text`). Nhãn quy ước 0=HAM, 1=SPAM.
