"""Kiểm tra số tham số, shape đầu ra và freeze/unfreeze (không cần dữ liệu, không tải weights)."""
import pytest
import torch
from src.model import get_model, load_pretrained_model, freeze_bn_stats


def count(m):
    return (sum(p.numel() for p in m.parameters()),
            sum(p.numel() for p in m.parameters() if p.requires_grad))


@pytest.mark.parametrize("name, freeze, total, trainable", [
    ("resnet50",    True,  23_516_228,      8_196),
    ("resnet50",    False, 23_516_228, 22_071_300),
    ("vgg16",       True,  134_276_932,    16_388),
    ("densenet121", True,  6_957_956,       4_100),
])
def test_param_counts(name, freeze, total, trainable):
    m = get_model(name, num_classes=4, freeze=freeze, weights=None)
    assert count(m) == (total, trainable)


@pytest.mark.parametrize("name", ["resnet50", "vgg16", "densenet121"])
def test_output_shape(name):
    m = get_model(name, num_classes=4, freeze=True, weights=None).eval()
    dev = next(m.parameters()).device
    with torch.no_grad():
        assert m(torch.randn(2, 3, 224, 224, device=dev)).shape == (2, 4)


def test_finetune_groups():
    m = get_model("resnet50", num_classes=4, freeze=False, weights=None)
    assert {n.split(".")[0] for n, p in m.named_parameters() if p.requires_grad} == {"layer3", "layer4", "fc"}


def test_bn_frozen_in_feature_extraction():
    m = get_model("resnet50", num_classes=4, freeze=True, weights=None)
    m.train()
    assert freeze_bn_stats(m) == 53          # tất cả BatchNorm của ResNet50
    assert not m.bn1.training


def test_unknown_model():
    with pytest.raises(ValueError):
        load_pretrained_model("alexnet", weights=None)
