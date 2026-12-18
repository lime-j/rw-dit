"""Unit tests for reader calibration and writer geometry (Tables 3-5 & Finding 5)."""

import pytest
import torch

from lakonlab.models.architectures.lightningdit.jit import JiT
from lakonlab.models.architectures.lightningdit.modules import GatedResidual
from lakonlab.models.architectures.lightningdit.residual_geometry import (
    StaticTangentGeometry,
    UpdateGeometry,
)

VARIANTS = [
    dict(reader='direction'),
    dict(reader='amplitude'),
    dict(update='radial'),
    dict(update='tangent'),
    dict(update='full'),
    dict(update='tangent', static_update=True),
    dict(reader='direction', update='tangent'),
    dict(reader='direction', update='norm_tangent'),
    dict(reader='direction', update='radial_tangent'),
]


@pytest.mark.parametrize('mode', ['direction', 'amplitude'])
def test_reader(mode):
    m = GatedResidual(16, bottleneck_dim=4, read_multiplier=2)
    x = torch.randn(2, 3, 32, requires_grad=True)
    original, _ = m.mix(x)
    ref = m._normalize(x).unflatten(-1, (2, 16)).mean(-2)
    m.read_geometry = mode
    out, _ = m.mix(x)
    if mode == 'direction':
        torch.testing.assert_close(out.norm(dim=-1), ref.norm(dim=-1))
        torch.testing.assert_close(
            torch.nn.functional.normalize(out, dim=-1),
            torch.nn.functional.normalize(original, dim=-1),
        )
    else:
        torch.testing.assert_close(out.norm(dim=-1), original.norm(dim=-1))
        torch.testing.assert_close(
            torch.nn.functional.normalize(out, dim=-1),
            torch.nn.functional.normalize(ref, dim=-1),
        )
    out.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    zero = torch.zeros_like(x, requires_grad=True)
    m.mix(zero)[0].sum().backward()
    assert torch.isfinite(zero.grad).all()


@pytest.mark.parametrize('part', ['radial', 'tangent', 'full', 'norm_tangent', 'radial_tangent'])
def test_update_geometry_modes(part):
    m = UpdateGeometry(16, part)
    h = torch.randn(2, 3, 2, 16)
    u = torch.randn(2, 3, 2, 16)
    t = torch.randn(2, 16)
    # Zero-initialized controller is an exact identity for all modes.
    torch.testing.assert_close(m(h, u, t), u)

    with torch.no_grad():
        m.bias.fill_(0.7)
        if part == 'radial_tangent':
            m.bias[1] = -0.4

    out = m(h, u, t)
    delta = out - u
    if part == 'tangent':
        torch.testing.assert_close((delta * h).sum(-1), torch.zeros(2, 3, 2), atol=2e-6, rtol=0)
    elif part == 'radial':
        projection = h * ((delta * h).sum(-1, keepdim=True) / h.square().sum(-1, keepdim=True))
        torch.testing.assert_close(delta, projection, atol=2e-6, rtol=1e-5)
    elif part == 'norm_tangent':
        torch.testing.assert_close(out.norm(dim=-1), u.norm(dim=-1), atol=1e-5, rtol=1e-5)


def test_static_tangent_geometry():
    m = StaticTangentGeometry()
    h = torch.randn(2, 3, 2, 16)
    u = torch.randn(2, 3, 2, 16)
    t = torch.randn(2, 16)
    torch.testing.assert_close(m(h, u, t), u)
    with torch.no_grad():
        m.bias.fill_(0.5)
    delta = m(h, u, t) - u
    torch.testing.assert_close((delta * h).sum(-1), torch.zeros(2, 3, 2), atol=2e-6, rtol=0)


def make_model(variant=None):
    torch.manual_seed(2021)
    return JiT(
        input_size=16,
        patch_size=4,
        hidden_size=32,
        depth=2,
        num_heads=4,
        bottleneck_dim=16,
        in_context_len=4,
        in_context_start=1,
        num_classes=10,
        attention_type='global',
        gated_residual_num_branches=2,
        gated_residual_bottleneck_dim=4,
        gated_residual_read_multiplier=2.0,
        checkpointing=False,
        residual_geometry=variant,
    )


@pytest.mark.parametrize('variant', VARIANTS)
def test_model_backbone_initialization_and_gradients(variant):
    baseline = make_model()
    model = make_model(variant)
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    out = model(
        torch.randn(2, 3, 16, 16),
        torch.tensor([0.2, 0.8]),
        class_labels=torch.tensor([1, 2]),
    )
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
