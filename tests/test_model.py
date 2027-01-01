import pytest
import torch

from unet_em.model import UNet, predict


@pytest.mark.parametrize("skip", [True, False])
def test_output_has_the_input_size(skip):
    assert UNet(width=4, skip=skip)(torch.randn(2, 1, 64, 96)).shape == (2, 1, 64, 96)


def test_output_is_a_logit_that_can_be_negative():
    # An activation after the last layer (for example a ReLU) would trap probabilities at 0.5 or above.
    model = UNet(width=4)
    torch.nn.init.constant_(model.head.weight, 0)
    torch.nn.init.constant_(model.head.bias, -3)
    assert predict(model, torch.randn(1, 1, 32, 32)).max() < 0.1


def test_dropout_is_connected():
    model = UNet(width=4, dropout=0.5).train()
    x = torch.randn(1, 1, 64, 64)
    torch.manual_seed(0)
    first = model(x)
    torch.manual_seed(1)
    assert not torch.allclose(first, model(x))


def test_every_parameter_gets_a_gradient():
    model = UNet(width=4)
    model(torch.randn(2, 1, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_flip_averaging_undoes_each_flip():
    # A pixelwise model does not care about orientation, so averaging must change nothing.
    model = torch.nn.Conv2d(1, 1, 1)
    x = torch.randn(1, 1, 16, 16)
    assert torch.allclose(predict(model, x), predict(model, x, flips=False), atol=1e-6)
