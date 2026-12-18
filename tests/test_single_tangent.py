import pytest
import torch

from lakonlab.models.architectures.lightningdit.jit import JiT


def make(geometry=None):
    torch.manual_seed(2021)
    m = JiT(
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
        gated_residual_num_branches=1,
        checkpointing=False,
        residual_geometry=geometry,
        autocast_dtype=None,
    )
    m.init_weights()
    return m


def test_identity_and_parameter_budget():
    a = make()
    b = make(dict(reader='full', update='tangent'))
    for k, v in a.state_dict().items():
        torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
    assert sum(p.numel() for p in b.parameters()) - sum(p.numel() for p in a.parameters()) == 2 * 2 * 33
    with torch.no_grad():
        for m in (a, b):
            m.final_layer.linear.weight.fill_(0.01)
            for block in m.blocks:
                block.adaLN_modulation[-1].bias.fill_(0.1)
    x = torch.randn(2, 3, 16, 16)
    t = torch.tensor([0.2, 0.8])
    y = torch.tensor([1, 2])
    torch.testing.assert_close(a(x, t, class_labels=y), b(x, t, class_labels=y), rtol=0, atol=0)
    b(x, t, class_labels=y).square().mean().backward()
    for block in b.blocks:
        assert torch.isfinite(block.single_attn_geometry.control.grad).all()
        assert torch.isfinite(block.single_mlp_geometry.control.grad).all()


def test_matched_configs():
    mmcv = pytest.importorskip('mmcv')
    a = mmcv.Config.fromfile('configs/table5_combined_interface/single_stream_baseline_200ep.py')
    b = mmcv.Config.fromfile('configs/table5_combined_interface/single_state_tangent_200ep.py')
    da = dict(a.model.diffusion.denoising)
    db = dict(b.model.diffusion.denoising)
    assert da.get('residual_geometry') is None
    assert db.pop('residual_geometry') == dict(reader='full', update='tangent')
    da.pop('gated_residual_num_branches', None)
    db.pop('gated_residual_num_branches', None)
    assert da == db
    for key in ('data', 'optimizer', 'lr_config', 'evaluation', 'runner', 'custom_hooks', 'total_iters'):
        assert a[key] == b[key]
