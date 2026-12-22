import numpy as np
import pytest
import torch

from sprmff.learning import events_from_probability, predict, sample_patch, train
from sprmff.model import FCN3D, ResUNet3D, SelfAttention3D, focal_dice_loss


def test_unet_shape_and_paper_widths():
    model = ResUNet3D()
    assert [e.body[0].out_channels for e in model.encoders] == [32, 64, 128, 256, 512]
    small = ResUNet3D(base=4)
    assert small(torch.zeros(2, 1, 16, 64, 64)).shape == (2, 1, 16, 64, 64)
    with pytest.raises(ValueError, match="divisible"):
        small(torch.zeros(1, 1, 8, 64, 64))


def test_attention_starts_as_identity():
    x = torch.randn(1, 8, 16, 32, 32)
    assert torch.equal(SelfAttention3D(8)(x), x)


def test_all_parameters_receive_gradients():
    model = ResUNet3D(base=4, levels=3)
    for name, parameter in model.named_parameters():
        if name.endswith("gamma"):
            torch.nn.init.constant_(parameter, 0.1)
    target = torch.zeros(2, 1, 8, 16, 16)
    target[:, :, 4:, 5:8, 5:8] = 1
    focal_dice_loss(model(torch.randn(2, 1, 8, 16, 16)), target).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_loss_prefers_correct_prediction():
    target = torch.zeros(1, 1, 4, 8, 8)
    target[..., 2:4, 2:4] = 1
    good = (target * 2 - 1) * 8
    assert focal_dice_loss(good, target) < 0.05 < focal_dice_loss(-good, target)


def test_patches_contain_events_when_asked():
    volume = np.zeros((32, 96, 96), np.float32)
    labels = np.zeros_like(volume, dtype=np.uint8)
    labels[20:, 80:83, 5:8] = 1
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y = sample_patch(volume, labels, [(20, 81, 6)], rng, event_fraction=1.0)
        assert x.shape == y.shape == (16, 64, 64)
        assert y.any()


def test_probability_to_events():
    probability = np.full((32, 64, 64), 0.05, np.float32)
    probability[12:, 30:34, 40:44] = 0.9
    probability[5:7, 10:14, 10:14] = 0.9  # too short to be a binding event
    assert events_from_probability(probability, 0.5) == [(12, 31.5, 41.5)]


def test_training_and_prediction_run():
    rng = np.random.default_rng(0)
    volume = rng.normal(0, 1, (16, 64, 64)).astype(np.float32)
    labels = np.zeros(volume.shape, np.uint8)
    labels[8:, 20:24, 20:24] = 1
    model = FCN3D(base=2, depth=1)
    history = train(
        model, [(volume, labels, [(8, 22, 22)])], lambda m: 0.0, steps=2, batch_size=1, checks=1
    )
    assert len(history) == 1
    output = predict(model, volume)
    assert output.shape == volume.shape and 0 <= output.min() <= output.max() <= 1
