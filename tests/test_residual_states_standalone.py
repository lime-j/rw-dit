"""Tests for the standalone `residual_states` package, aliases, backends, and paper configs."""

import ast
from pathlib import Path

import pytest
import torch

from lakonlab.models.architectures.lightningdit.modules import GatedResidual
from lakonlab.models.architectures.lightningdit.residual_geometry import (
    StaticTangentGeometry,
    UpdateGeometry,
)
from lakonlab.ops.e8_backend import CANONICAL_BACKENDS, configure_e8_backend, resolve_backend_name
from residual_states import (
    DirectionCalibratedReader,
    ResidualStateBlockWrapper,
    ResidualStateInterface,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('num_branches', [2, 4, 6, 8])
@pytest.mark.parametrize('read_geometry', ['direction', 'full', 'amplitude'])
@pytest.mark.parametrize(
    'writer_geometry', ['tangent', 'radial', 'full', 'norm_tangent', 'radial_tangent']
)
def test_standalone_interface_matches_gated_residual_bit_for_bit(
    num_branches, read_geometry, writer_geometry
):
    width, rank = 16, 4
    standalone = ResidualStateInterface(
        hidden_size=width,
        num_branches=num_branches,
        bottleneck_dim=rank,
        read_multiplier=2.0,
        read_geometry=read_geometry,
        writer_geometry=writer_geometry,
    )
    standalone.reset_parameters_xavier()
    with torch.no_grad():
        standalone.update_geometry.control.normal_(std=0.05)
        standalone.update_geometry.bias.fill_(0.3)

    reference = GatedResidual(
        hidden_size=width,
        num_branches=num_branches,
        bottleneck_dim=rank,
        read_multiplier=2.0,
    )
    reference.read_geometry = read_geometry
    reference.update_geometry = UpdateGeometry(width, writer_geometry)

    # Strict bi-directional state_dict compatibility.
    assert set(standalone.state_dict().keys()) == set(reference.state_dict().keys())
    reference.load_state_dict(standalone.state_dict(), strict=True)
    standalone.load_state_dict(reference.state_dict(), strict=True)

    x1 = torch.randn(2, 5, num_branches * width, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    u1 = torch.randn(2, 5, width, requires_grad=True)
    u2 = u1.detach().clone().requires_grad_(True)
    t1 = torch.randn(2, width, requires_grad=True)
    t2 = t1.detach().clone().requires_grad_(True)

    read1, cache1 = standalone.mix(x1)
    out1 = standalone.combine(u1, cache1, diffusion_cond=t1)

    read2, cache2 = reference.mix(x2)
    out2 = reference.combine(u2, cache2, diffusion_cond=t2)

    torch.testing.assert_close(read1, read2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out1, out2, rtol=1e-6, atol=1e-6)

    (read1.sum() + out1.square().mean()).backward()
    (read2.sum() + out2.square().mean()).backward()

    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(u1.grad, u2.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(t1.grad, t2.grad, rtol=1e-5, atol=1e-6)
    for name, p1 in standalone.named_parameters():
        p2 = dict(reference.named_parameters())[name]
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)


def test_standalone_static_writer_and_final_reader_state_dict_parity():
    standalone_static = ResidualStateInterface(
        hidden_size=16, num_branches=2, bottleneck_dim=4, static_writer=True
    )
    ref_static = GatedResidual(hidden_size=16, num_branches=2, bottleneck_dim=4, read_multiplier=2.0)
    ref_static.read_geometry = 'direction'
    ref_static.update_geometry = StaticTangentGeometry()
    ref_static.load_state_dict(standalone_static.state_dict(), strict=True)

    final_reader = DirectionCalibratedReader(hidden_size=16, num_branches=2, bottleneck_dim=4)
    ref_final = GatedResidual(
        hidden_size=16, num_branches=2, bottleneck_dim=4, use_combine=False, read_multiplier=2.0
    )
    ref_final.read_geometry = 'direction'
    ref_final.load_state_dict(final_reader.state_dict(), strict=True)


def test_residual_state_block_wrapper_end_to_end():
    class ToyDiTBlock(torch.nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.norm1 = torch.nn.LayerNorm(dim, elementwise_affine=False)
            self.norm2 = torch.nn.LayerNorm(dim, elementwise_affine=False)
            self.attn = torch.nn.Linear(dim, dim)
            self.mlp = torch.nn.Linear(dim, dim)
            self.adaLN_modulation = torch.nn.Linear(dim, 6 * dim)

    wrapped = ResidualStateBlockWrapper(ToyDiTBlock(16), hidden_size=16, num_branches=2, bottleneck_dim=4)
    x = wrapped.readers[0].expand(torch.randn(2, 6, 16))
    cond = torch.randn(2, 16)
    out = wrapped(x, cond)
    assert out.shape == (2, 6, 32)
    out.square().mean().backward()
    assert all(p.grad is not None for p in wrapped.parameters() if p.requires_grad)


def test_backend_aliases_and_validation():
    assert CANONICAL_BACKENDS == (
        'reference',
        'fused_train',
        'fused_multistream',
        'fused_inference',
    )
    assert resolve_backend_name('pipelined_native_cute_joint_lut_tail') == 'fused_train'
    assert resolve_backend_name('multistream_native_v47') == 'fused_multistream'
    assert (
        resolve_backend_name('pipelined_native_cute_inplace_fp32_delta_lut_tail')
        == 'fused_inference'
    )

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.r = GatedResidual(768, num_branches=2, bottleneck_dim=24, read_multiplier=2.0)
            self.r.read_geometry = 'direction'
            self.r.update_geometry = UpdateGeometry(768, 'tangent')

    m = DummyModel()
    for backend in CANONICAL_BACKENDS:
        info = configure_e8_backend(m, backend)
        assert info['backend'] == backend


def test_paper_variant_aliases_match_canonical_recipes():
    from latent_official.recipes import recipe as latent_recipe
    from paired_official.recipes import recipe as paired_recipe

    assert paired_recipe('jit-b', 'ours') == paired_recipe('jit-b', 'e8')
    assert paired_recipe('jit-b', 'ours-k4') == paired_recipe('jit-b', 'e8-4stream')
    assert paired_recipe('jit-b', 'gr') == paired_recipe('jit-b', 'gr-s1')
    assert paired_recipe('jit-b', 'k1-gated') == paired_recipe('jit-b', 'k1-gated-e8')
    assert paired_recipe('repa', 'ours-r64') == paired_recipe('repa', 'e8-r64')

    assert latent_recipe('sit', 'ours') == latent_recipe('sit', 'e8')
    assert latent_recipe('lightning', 'gr') == latent_recipe('lightning', 'gr-s1')
    assert latent_recipe('lightning', 'read2') == latent_recipe('lightning', 'dual')
    assert latent_recipe('sit', 'tangent-only') == latent_recipe('sit', 'e4')


def test_all_paper_configs_have_valid_syntax_and_base_chains():
    cfg_root = REPO_ROOT / 'configs'
    cfg_files = sorted(cfg_root.rglob('*.py'))
    assert len(cfg_files) >= 25
    for cfg in cfg_files:
        source = cfg.read_text()
        tree = ast.parse(source, filename=str(cfg))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == '_base_':
                        rel = ast.literal_eval(node.value)
                        resolved = (cfg.parent / rel).resolve()
                        assert resolved.is_file(), f'Missing _base_ {rel} in {cfg}'
