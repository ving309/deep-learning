"""Kiểm tra dữ liệu thật (bỏ qua nếu chưa có thư mục train/test)."""
import os
import pytest
import torch
from src import config

pytestmark = pytest.mark.skipif(not os.path.isdir(config.TRAIN_DIR), reason="chưa có dữ liệu")


@pytest.fixture(scope="module")
def data():
    from src.dataset import create_datasets, split_train_val
    tr, te = create_datasets()
    ts, vs = split_train_val(tr)
    return tr, te, ts, vs


def test_classes(data):
    tr, te, _, _ = data
    assert tr.classes == te.classes == config.CLASS_NAMES


def test_split_sizes(data):
    tr, _, ts, vs = data
    assert len(ts) + len(vs) == len(tr)
    assert set(ts.indices).isdisjoint(vs.indices)


def test_val_not_augmented(data):
    _, _, _, vs = data
    a, _ = vs[0]
    b, _ = vs[0]
    assert torch.equal(a, b)


def test_train_augmented(data):
    _, _, ts, _ = data
    a, _ = ts[0]
    b, _ = ts[0]
    assert not torch.equal(a, b)


def test_value_range(data):
    _, te, _, _ = data
    x, _ = te[0]
    assert x.shape == (3, 224, 224)
    assert -2.2 < x.min() and x.max() < 2.7
