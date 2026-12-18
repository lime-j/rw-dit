"""Numerical parity tests for the paper's fused training and inference backends."""

import copy

import pytest
import torch

from lakonlab.ops.e8_backend import CANONICAL_BACKENDS, configure_e8_backend

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for fused kernels')


def test_backend_configuration_preserves_parameters_and_state_dict():
    from lakonlab.models.architectures.lightningdit.modules import GatedResidual
    from lakonlab.models.architectures.lightningdit.residual_geometry import UpdateGeometry

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.r1 = GatedResidual(768, num_branches=2, bottleneck_dim=24, read_multiplier=2.0)
            self.r1.read_geometry = 'direction'
            self.r1.update_geometry = UpdateGeometry(768, 'tangent')
            self.r2 = GatedResidual(
                768, num_branches=2, bottleneck_dim=24, read_multiplier=2.0, use_combine=False
            )
            self.r2.read_geometry = 'direction'

    model = Probe()
    before_state = {k: v.clone() for k, v in model.state_dict().items()}
    for backend in CANONICAL_BACKENDS:
        info = configure_e8_backend(model, backend)
        assert info['backend'] == backend
        assert set(model.state_dict().keys()) == set(before_state.keys())
        for k, v in before_state.items():
            assert torch.equal(model.state_dict()[k], v)


@CUDA
@pytest.mark.parametrize('variant,backend', [
    ('ours', 'fused_train'),
    ('ours-k4', 'fused_multistream'),
])
def test_cuda_fused_training_parity_with_reference(variant, backend):
    from paired_official.models import build_model

    ref_model = build_model('jit-b', variant).cuda().train()
    with torch.no_grad():
        ref_model.net.backbone.final_layer.linear.weight.normal_(std=0.01)
        for blk in ref_model.net.blocks:
            blk.block.adaLN_modulation[-1].weight.normal_(std=0.01)
            for r in blk.readers:
                r.update_geometry.control.normal_(std=0.02)

    fused_model = copy.deepcopy(ref_model)
    configure_e8_backend(fused_model, backend)

    batch = 4
    x = torch.randn(batch, 3, 256, 256, device='cuda')
    t = torch.linspace(0.1, 0.9, batch, device='cuda')
    y = torch.arange(batch, device='cuda')

    with torch.autocast('cuda', dtype=torch.bfloat16):
        out_ref = ref_model(x, y, t=t)
        out_fused = fused_model(x, y, t=t)

    torch.testing.assert_close(out_fused.float(), out_ref.float(), rtol=5e-3, atol=5e-3)
    out_ref.float().square().mean().backward()
    out_fused.float().square().mean().backward()
    for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), fused_model.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            assert torch.isfinite(p2.grad).all(), n2
