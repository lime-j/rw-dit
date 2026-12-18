import pytest
import torch
from torch import nn

from lakonlab.models.architectures.lightningdit.jit import JiT
from lakonlab.models.architectures.lightningdit.modules import (
    GatedResidual,
    LightningDiTBlock,
    modulate,
)


def test_gated_residual_zero_weights_match_closed_form():
    module = GatedResidual(
        hidden_size=4, num_branches=2, bottleneck_dim=2)
    with torch.no_grad():
        module.input_mix_weight_down.weight.zero_()
        module.input_mix_weight_up.weight.zero_()
        module.block_inject_weight.weight.zero_()

    x = torch.randn(2, 3, 4)
    residual = module.expand(x)
    mixed, cache = module.mix(residual)
    expected_normalized = x * torch.rsqrt(
        x.float().square().mean(dim=-1, keepdim=True) + module.eps)

    # sigmoid(0)=0.5 and the identical branches are averaged.
    torch.testing.assert_close(mixed, 0.5 * expected_normalized)

    block_output = torch.randn_like(x)
    combined = module.combine(block_output, cache).unflatten(-1, (2, 4))
    expected_combined = x.unsqueeze(-2) + block_output.unsqueeze(-2)
    torch.testing.assert_close(combined, expected_combined.expand_as(combined))


def test_gated_residual_read_multiplier_restores_unit_initial_read():
    module = GatedResidual(
        hidden_size=4,
        num_branches=2,
        bottleneck_dim=2,
        read_multiplier=2.0)
    with torch.no_grad():
        module.input_mix_weight_down.weight.zero_()
        module.input_mix_weight_up.weight.zero_()

    x = torch.randn(2, 3, 4)
    mixed, _ = module.mix(module.expand(x))
    expected = x * torch.rsqrt(
        x.float().square().mean(dim=-1, keepdim=True) + module.eps)
    torch.testing.assert_close(mixed, expected)


def test_gated_residual_static_modes_are_parameter_matched_controls():
    module = GatedResidual(
        hidden_size=4,
        num_branches=2,
        bottleneck_dim=2,
        read_mode='static',
        write_mode='static')
    x = torch.randn(2, 3, 4)
    residual = module.expand(x)
    mixed, cache = module.mix(residual)
    expected_normalized = x * torch.rsqrt(
        x.float().square().mean(dim=-1, keepdim=True) + module.eps)
    torch.testing.assert_close(mixed, 0.5 * expected_normalized)

    block_output = torch.randn_like(x)
    combined = module.combine(block_output, cache).unflatten(-1, (2, 4))
    expected = x.unsqueeze(-2) + block_output.unsqueeze(-2)
    torch.testing.assert_close(combined, expected.expand_as(combined))

    (mixed.square().mean() + combined.square().mean()).backward()
    assert module.input_mix_weight_down.weight.grad is not None
    assert module.input_mix_weight_up.weight.grad is not None
    assert module.block_inject_weight.weight.grad is not None
    assert torch.count_nonzero(
        module.input_mix_weight_down.weight.grad) == 0
    assert torch.count_nonzero(module.input_mix_weight_up.weight.grad) == 0
    assert torch.count_nonzero(module.block_inject_weight.weight.grad) == 0


def test_gated_residual_shared_write_prevents_differential_state():
    module = GatedResidual(
        hidden_size=4,
        num_branches=2,
        bottleneck_dim=2,
        write_mode='shared')
    x = torch.randn(2, 3, 4)
    residual = module.expand(x)
    _, cache = module.mix(residual)
    combined = module.combine(
        torch.randn_like(x), cache).unflatten(-1, (2, 4))
    torch.testing.assert_close(combined[:, :, 0], combined[:, :, 1])


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'read_mode': 'bad'}, 'read_mode'),
        ({'write_mode': 'bad'}, 'write_mode'),
        ({'use_combine': False, 'write_mode': 'static'}, 'read-only'),
    ],
)
def test_gated_residual_rejects_invalid_ablation_modes(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GatedResidual(
            hidden_size=4, num_branches=2, bottleneck_dim=2, **kwargs)


def test_gated_residual_validates_shapes_and_read_only_mixer():
    with pytest.raises(ValueError, match='num_branches'):
        GatedResidual(hidden_size=4, num_branches=1, bottleneck_dim=2)
    with pytest.raises(ValueError, match='bottleneck_dim'):
        GatedResidual(hidden_size=4, num_branches=2, bottleneck_dim=0)

    mixer = GatedResidual(
        hidden_size=4,
        num_branches=2,
        bottleneck_dim=2,
        use_combine=False)
    residual = mixer.expand(torch.randn(1, 2, 4))
    _, cache = mixer.mix(residual)
    with pytest.raises(RuntimeError, match='read-only'):
        mixer.combine(torch.randn(1, 2, 4), cache)


def test_gated_residual_block_backward_and_parameter_budget():
    block = LightningDiTBlock(
        hidden_size=32,
        num_heads=4,
        mlp_ratio=2.0,
        use_qknorm=True,
        use_swiglu=True,
        use_rmsnorm=True,
        attention_type='global',
        gated_residual_num_branches=2,
        gated_residual_bottleneck_dim=4,
    )
    x = torch.randn(2, 8, 64, requires_grad=True)
    cond = torch.randn(2, 32, requires_grad=True)
    output = block(x, cond)
    output.square().mean().backward()

    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert cond.grad is not None and torch.isfinite(cond.grad).all()
    assert block.attn_gated_residual.input_mix_weight_down.weight.grad is not None
    assert block.mlp_gated_residual.block_inject_weight.weight.grad is not None

    full_size = GatedResidual(
        hidden_size=768, num_branches=2, bottleneck_dim=24)
    assert sum(p.numel() for p in full_size.parameters()) == 78336


def test_default_block_matches_legacy_residual_equations():
    block = LightningDiTBlock(
        hidden_size=32,
        num_heads=4,
        mlp_ratio=2.0,
        use_qknorm=True,
        use_swiglu=True,
        use_rmsnorm=True,
        attention_type='global',
    ).eval()
    x = torch.randn(2, 8, 32)
    cond = torch.randn(2, 32)

    with torch.no_grad():
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.adaLN_modulation(cond).chunk(6, dim=1))
        expected = x + gate_msa.unsqueeze(1) * block.attn(
            modulate(block.norm1(x), shift_msa, scale_msa))
        expected = expected + gate_mlp.unsqueeze(1) * block.mlp(
            modulate(block.norm2(expected), shift_mlp, scale_mlp))
        actual = block(x, cond)

    torch.testing.assert_close(actual, expected)


def test_residual_prenorm_scale_scales_only_normalized_base_state():
    block = LightningDiTBlock(
        hidden_size=32,
        num_heads=4,
        mlp_ratio=2.0,
        use_qknorm=True,
        use_swiglu=True,
        use_rmsnorm=True,
        attention_type='global',
        residual_prenorm_scale=0.5,
    ).eval()
    x = torch.randn(2, 8, 32)
    cond = torch.randn(2, 32)

    with torch.no_grad():
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.adaLN_modulation(cond).chunk(6, dim=1))
        expected = x + gate_msa.unsqueeze(1) * block.attn(
            modulate(0.5 * block.norm1(x), shift_msa, scale_msa))
        expected = expected + gate_mlp.unsqueeze(1) * block.mlp(
            modulate(0.5 * block.norm2(expected), shift_mlp, scale_mlp))
        actual = block(x, cond)

    torch.testing.assert_close(actual, expected)


def test_jit_grlite_prefix_forward_backward_and_default_is_unchanged():
    common = dict(
        input_size=8,
        patch_size=4,
        in_channels=3,
        hidden_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        num_classes=10,
        bottleneck_dim=8,
        in_context_len=2,
        in_context_start=1,
        attention_type='global',
        torch_dtype='float32',
        compile_forward=False,
    )
    baseline = JiT(**common)
    assert not baseline.use_gated_residual
    assert baseline.final_gated_residual is None
    assert not any(
        'gated_residual' in name for name, _ in baseline.named_parameters())

    model = JiT(
        **common,
        gated_residual_num_branches=2,
        gated_residual_bottleneck_dim=4)
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    timestep = torch.rand(2)
    labels = torch.tensor([1, 2])
    output = model(x, timestep, class_labels=labels)
    output.square().mean().backward()

    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model.blocks[0].attn_gated_residual.norm_weight.grad is not None
    assert model.final_gated_residual.input_mix_weight_up.weight.grad is not None
    assert isinstance(model.final_layer.norm_final, nn.Identity)
    assert not [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]


def test_jit_gr_ablation_modes_preserve_initial_parameters():
    common = dict(
        input_size=8,
        patch_size=4,
        in_channels=3,
        hidden_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        num_classes=10,
        bottleneck_dim=8,
        in_context_len=2,
        in_context_start=1,
        attention_type='global',
        gated_residual_num_branches=2,
        gated_residual_bottleneck_dim=4,
        torch_dtype='float32',
        compile_forward=False,
    )
    torch.manual_seed(17)
    dynamic = JiT(**common)
    torch.manual_seed(17)
    static = JiT(
        **common,
        gated_residual_attn_read_mode='static',
        gated_residual_attn_write_mode='static',
        gated_residual_mlp_read_mode='static',
        gated_residual_mlp_write_mode='static',
        gated_residual_final_read_mode='static')

    dynamic_state = dynamic.state_dict()
    static_state = static.state_dict()
    assert dynamic_state.keys() == static_state.keys()
    for name in dynamic_state:
        torch.testing.assert_close(
            dynamic_state[name], static_state[name], msg=lambda msg: (
                f'{name}: {msg}'))


def test_jit_grlite_rejects_feature_cache_until_stream_state_is_supported():
    model = JiT(
        input_size=8,
        patch_size=4,
        in_channels=3,
        hidden_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        num_classes=10,
        bottleneck_dim=8,
        in_context_len=0,
        attention_type='global',
        gated_residual_num_branches=2,
        gated_residual_bottleneck_dim=4,
        torch_dtype='float32',
        compile_forward=False,
    )
    with pytest.raises(NotImplementedError, match='feature caching'):
        model(
            torch.randn(1, 3, 8, 8),
            torch.rand(1),
            class_labels=torch.tensor([1]),
            cache_mode='save',
            cache_config=dict(cache_after_block=0))
