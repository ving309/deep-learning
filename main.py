"""
main.py - Điểm bắt đầu của Lab 3A (Exercise 1: Sentiment Analysis with Hugging Face).

Cách dùng (chạy ở thư mục gốc của project):
    python main.py                       # demo 4 bước Exercise 1 + đánh giá các model trên dataset
    python main.py --mode demo           # chỉ chạy 4 bước Exercise 1 với câu mẫu
    python main.py --mode demo --text "I can't wait for the weekend!"
    python main.py --mode evaluate       # chỉ đánh giá các model pretrained trên dataset
    python main.py --mode evaluate --full            # dùng toàn bộ dataset kể cả khi không có GPU
    python main.py --mode evaluate --sample_size 5000
    python main.py --mode predict --text "I love it" "worst day ever"
    python main.py --models distilbert/distilbert-base-uncased-finetuned-sst-2-english
"""

import argparse
import sys

from src.config import DEFAULT_MODEL, Config, short_name
from src.utils import Timer, ensure_dirs, format_seconds, log_section, save_json, setup_logger


def parse_args():
    p = argparse.ArgumentParser(description="Lab 3A - Sentiment Analysis with Hugging Face")
    p.add_argument("--mode", choices=["all", "demo", "evaluate", "predict"], default="all")
    p.add_argument("--text", nargs="+", help="Câu cần phân tích (demo dùng câu đầu tiên)")
    p.add_argument("--models", nargs="+", help="Danh sách model trên Hugging Face Hub để đánh giá")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model dùng cho demo / predict")
    p.add_argument("--sample_size", type=int, help="Chỉ đánh giá trên N câu (lấy mẫu stratified)")
    p.add_argument("--full", action="store_true", help="Đánh giá trên toàn bộ dataset kể cả khi chạy CPU")
    p.add_argument("--batch_size", type=int, help="Số câu mỗi batch khi dự đoán")
    return p.parse_args()


def run_exercise1_demo(cfg: Config, logger, model_name: str, sentence: str) -> dict:
    """Đúng 4 bước của Exercise 1, in ra màn hình và lưu outputs/exercise1_demo.md."""
    import torch
    import transformers

    from src.model import load_pipeline, map_model_labels, tokenize_sentence

    log_section(logger, "EXERCISE 1 - SENTIMENT ANALYSIS WITH HUGGING FACE")

    # Bước 1
    logger.info(f"Bước 1. Thư viện transformers {transformers.__version__} đã được cài "
                f"(torch {torch.__version__})")

    # Bước 2
    logger.info(f"Bước 2. Tải model pretrained từ Hugging Face Hub: {model_name}")
    with Timer() as t:
        clf = load_pipeline(model_name)
    logger.info(f"        Xong sau {format_seconds(t.elapsed)} | kiến trúc "
                f"{type(clf.model).__name__} | nhãn {clf.model.config.id2label}")

    # Bước 3
    logger.info(f"Bước 3. Tokenize câu mẫu: \"{sentence}\"")
    tokens = tokenize_sentence(clf.tokenizer, sentence)
    logger.info(f"        {len(tokens)} token: {tokens['token'].tolist()}")
    logger.info(f"        input_ids: {tokens['input_id'].tolist()}")
    logger.info(f"        giải mã lại: {clf.tokenizer.decode(tokens['input_id'].tolist())}")

    # Bước 4
    result = clf(sentence)[0]
    all_scores = clf(sentence, top_k=None)
    logger.info(f"Bước 4. Kết quả phân tích cảm xúc: {result['label']} "
                f"(score = {result['score']:.4f})")
    logger.info("        Xác suất từng nhãn: " + ", ".join(
        f"{s['label']}={s['score']:.4f}" for s in all_scores))

    demo = {"model": model_name, "sentence": sentence, "tokens": tokens["token"].tolist(),
            "input_ids": tokens["input_id"].tolist(), "result": result,
            "all_scores": all_scores, "label_map": map_model_labels(
                {int(k): v for k, v in clf.model.config.id2label.items()}),
            "versions": {"transformers": transformers.__version__, "torch": torch.__version__}}
    ensure_dirs(cfg.output_dir)
    save_json(demo, cfg.output_dir / "exercise1_demo.json")
    md = ["# Exercise 1 - kết quả chạy demo", "",
          f"1. Thư viện: transformers {transformers.__version__}, torch {torch.__version__}",
          f"2. Model pretrained: `{model_name}` ({type(clf.model).__name__})",
          f"3. Câu mẫu: \"{sentence}\" được tách thành {len(tokens)} token:", "",
          "| # | token | input_id | attention_mask |", "|---|---|---|---|"]
    md += [f"| {i} | `{r.token}` | {r.input_id} | {r.attention_mask} |" for i, r in tokens.iterrows()]
    md += ["", f"4. Kết quả: **{result['label']}** với score {result['score']:.4f} "
               "(" + ", ".join(f"{s['label']} = {s['score']:.4f}" for s in all_scores) + ")", ""]
    (cfg.output_dir / "exercise1_demo.md").write_text("\n".join(md), encoding="utf-8")
    return demo


def run_predict(cfg: Config, logger, model_name: str, texts):
    from src.model import PretrainedSentimentModel

    model = PretrainedSentimentModel(model_name, max_length=cfg.max_length)
    logger.info(f"Model: {short_name(model_name)} ({model_name})")
    for r in model.predict(texts):
        logger.info(f"[{r['label'].upper():8s} {r['confidence']:.1%} | nhãn gốc: {r['model_label']}]"
                    f"  {r['text']}")


def main():
    args = parse_args()
    cfg = Config()
    if args.models:
        cfg.models = args.models
    if args.batch_size:
        cfg.batch_size = args.batch_size
    logger = setup_logger("main", cfg.log_dir)
    log_section(logger, "LAB 3A - EXERCISE 1: SENTIMENT ANALYSIS WITH HUGGING FACE")
    logger.info(f"Chế độ: {args.mode}")

    with Timer() as timer:
        if args.mode in ("all", "demo"):
            sentence = args.text[0] if args.text else cfg.sample_sentence
            run_exercise1_demo(cfg, logger, args.model, sentence)

        if args.mode in ("all", "evaluate"):
            import torch
            from src.evaluate import evaluate_all

            sample_size = args.sample_size or cfg.sample_size
            if not sample_size and not args.full and not torch.cuda.is_available():
                sample_size = cfg.cpu_sample_size
                logger.info(f"Không thấy GPU: lấy mẫu {sample_size:,} câu cho kịp "
                            f"(muốn chạy toàn bộ thì thêm --full)")
            evaluate_all(cfg, logger, sample_size=sample_size)
            logger.info(f"Xem kết quả: {cfg.output_dir / 'results_summary.md'}")

        if args.mode == "predict":
            if not args.text:
                logger.info("Thiếu câu. Ví dụ: python main.py --mode predict --text \"I love it\"")
            else:
                run_predict(cfg, logger, args.model, args.text)

    logger.info(f"Hoàn tất sau {format_seconds(timer.elapsed)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã dừng theo yêu cầu.")
        sys.exit(1)
