# Kết quả Lab 3A - Exercise 1: Sentiment Analysis with Hugging Face

Đánh giá trên 110,811 câu sau khi làm sạch và bỏ trùng ({'positive': 36735, 'negative': 74076}). Không có bước train nào: các model đều dùng nguyên trọng số pretrained tải từ Hugging Face Hub.

## Bảng loss và accuracy

| Model | Loss | Accuracy | Precision (macro) | Recall (macro) | F1-macro | F1 positive | F1 negative | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| DistilBERT-SST2 | 1.1806 | 0.7454 | 0.7120 | 0.7054 | 0.7084 | 0.6044 | 0.8123 | 0.7897 |
| Twitter-RoBERTa | 0.7457 | 0.7516 | 0.7429 | 0.7732 | 0.7416 | 0.6908 | 0.7924 | 0.8535 |
| SiEBERT | 1.4847 | 0.7359 | 0.7241 | 0.7512 | 0.7240 | 0.6667 | 0.7813 | 0.8210 |

Loss = cross-entropy trung bình của xác suất model gán cho nhãn đúng. Với model 3 nhãn, phần xác suất 'neutral' được bỏ và chuẩn hóa lại 2 lớp còn lại.

## Thông tin model

| Model | Hub id | Số tham số | % câu model gán neutral | Câu/giây |
|---|---|---|---|---|
| DistilBERT-SST2 | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | 66,955,010 |  | 740 |
| Twitter-RoBERTa | `cardiffnlp/twitter-roberta-base-sentiment-latest` | 124,647,939 | 26.1% | 543 |
| SiEBERT | `siebert/sentiment-roberta-large-english` | 355,361,794 |  | 258 |

Model có F1-macro cao nhất: **Twitter-RoBERTa** (accuracy 0.7516, F1-macro 0.7416, loss 0.7457).
