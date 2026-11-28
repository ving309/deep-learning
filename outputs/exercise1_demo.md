# Exercise 1 - kết quả chạy demo

1. Thư viện: transformers 5.23.0, torch 2.7.1+cu118
2. Model pretrained: `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (DistilBertForSequenceClassification)
3. Câu mẫu: "I love this new phone, but the battery life is a bit disappointing." được tách thành 17 token:

| # | token | input_id | attention_mask |
|---|---|---|---|
| 0 | `[CLS]` | 101 | 1 |
| 1 | `i` | 1045 | 1 |
| 2 | `love` | 2293 | 1 |
| 3 | `this` | 2023 | 1 |
| 4 | `new` | 2047 | 1 |
| 5 | `phone` | 3042 | 1 |
| 6 | `,` | 1010 | 1 |
| 7 | `but` | 2021 | 1 |
| 8 | `the` | 1996 | 1 |
| 9 | `battery` | 6046 | 1 |
| 10 | `life` | 2166 | 1 |
| 11 | `is` | 2003 | 1 |
| 12 | `a` | 1037 | 1 |
| 13 | `bit` | 2978 | 1 |
| 14 | `disappointing` | 15640 | 1 |
| 15 | `.` | 1012 | 1 |
| 16 | `[SEP]` | 102 | 1 |

4. Kết quả: **NEGATIVE** với score 0.9994 (NEGATIVE = 0.9994, POSITIVE = 0.0006)
