import pytest
import torch

from lakonlab.models.architectures.lightningdit.modules import GatedResidual
from lakonlab.models.architectures.lightningdit.residual_geometry import UpdateGeometry


def test_fixed_reader_dynamic_writer_does_not_force_identical_branches():
    torch.manual_seed(2021)
    m = GatedResidual(32, bottleneck_dim=4, read_multiplier=2.0, read_mode='static')
    m.update_geometry = UpdateGeometry(32, 'tangent')
    x = torch.randn(2, 5, 32)
    residual = m.expand(x)
    read, cache = m.mix(residual)
    expected = m._normalize(residual).unflatten(-1, (2, 32)).mean(-2)
    torch.testing.assert_close(read, expected)
    out = m.combine(torch.randn_like(x), cache, torch.randn(2, 32))
    branches = out.unflatten(-1, (2, 32))
    assert (branches[..., 0, :] - branches[..., 1, :]).square().mean() > 1e-6
    out.square().mean().backward()
    assert torch.isfinite(m.block_inject_weight.weight.grad).all()
    assert m.block_inject_weight.weight.grad.abs().sum() > 0
    for branch in range(2):
        altered = branches.detach().clone()
        altered[..., branch, 0] += 0.1
        assert not torch.allclose(m.mix(out)[0], m.mix(altered.flatten(-2))[0])


def test_fixed_read2_training_contract():
    mmcv = pytest.importorskip('mmcv')
    cfg = mmcv.Config.fromfile(
        'configs/table5_combined_interface/equal_weight_read_tangent_200ep.py'
    )
    d = cfg.model.diffusion.denoising
    assert cfg.total_iters == 250200
    assert cfg.data.train_dataloader.samples_per_gpu * 8 == 1024
    assert not d.checkpointing and d.in_context_start == 4
    assert d.gated_residual_read_multiplier == 2.0
    for site in ('attn', 'mlp', 'final'):
        assert d[f'gated_residual_{site}_read_mode'] == 'static'
    assert d.residual_geometry['update'] == 'tangent'
