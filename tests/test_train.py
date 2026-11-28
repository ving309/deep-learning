"""Kiểm tra EarlyStopping bằng chuỗi val_acc giả và bằng log thật của lần chạy đầu."""
from src.train import EarlyStopping


def run(values, **kw):
    es = EarlyStopping(verbose=False, **kw)
    for i, v in enumerate(values, 1):
        if es(v):
            return i, es
    return None, es


def test_no_stop_when_improving():
    stop, es = run([70, 75, 80, 85], patience=3)
    assert stop is None and es.counter == 0 and es.best_score == 85


def test_equal_is_not_improvement():
    assert run([80, 80, 80, 80], patience=3)[0] == 4


def test_counter_resets():
    assert run([80, 79, 81, 80, 79, 78], patience=3)[0] == 6


def test_min_delta():
    assert run([80, 80.5, 80.9, 81.0], patience=3, min_delta=1.0)[0] == 4


def test_mode_min():
    assert run([0.9, 0.8, 0.85, 0.86, 0.87], patience=3, mode="min")[0] == 5


def test_first_run_log_resnet50_fe():
    vals = [72.00, 74.86, 78.86, 77.14, 78.86, 80.00, 80.00, 74.86,
            79.43, 81.14, 79.43, 80.57, 81.14, 81.14, 77.14]
    stop, es = run(vals, patience=5)
    assert stop == 15 and es.best_score == 81.14
