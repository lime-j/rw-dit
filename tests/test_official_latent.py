"""Numerical tests use small depth/width but the unchanged official operations."""
import copy
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np
import pytest
import torch
from latent_official.model import build_model, build_transport, training_loss, build_sampler
from latent_official.recipes import recipe
from latent_official.state import make_ema, update_ema, save_checkpoint, restore_checkpoint, rng_state, restore_rng
from latent_official.upstream import model_module, gr_modules, transport_module
from latent_official.vae import fixed_epsilon

torch.set_num_threads(2)


def inputs(family):
    cfg = recipe(family)
    return (torch.randn(2, cfg["in_channels"], cfg["input_size"], cfg["input_size"]),
            torch.tensor([.25, .75]), torch.tensor([2, 3]))


def nonzero(model):
    base = getattr(model, "backbone", model)
    with torch.no_grad():
        base.final_layer.linear.weight.normal_(0, .01)
        for block in base.blocks:
            block.adaLN_modulation[-1].weight.normal_(0, .01)
            block.adaLN_modulation[-1].bias.normal_(0, .01)


@pytest.mark.parametrize("family", ["sit", "lightning"])
def test_nonzero_official_baseline_forward_backward_loss_cfg(family):
    model = build_model(family, tiny=True).eval()
    nonzero(model)
    # Independently instantiate the upstream class and strictly load weights.
    cls = model_module(family).SiT if family == "sit" else model_module(family).LightningDiT
    cfg = recipe(family)
    options = dict(input_size=cfg["input_size"], patch_size=cfg["patch_size"],
                   in_channels=cfg["in_channels"], hidden_size=64, depth=2, num_heads=4,
                   learn_sigma=cfg["learn_sigma"])
    if family == "lightning":
        options.update(use_rope=True, use_swiglu=True, use_rmsnorm=True)
    official = cls(**options).eval()
    official.load_state_dict(model.state_dict(), strict=True)
    x, t, y = inputs(family)
    a, b = model(x, t, y), official(x, t, y)
    assert a.abs().max() > .001  # zero-initialized output is not a parity test
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.square().mean().backward()
    b.square().mean().backward()
    for (n, p), (m, q) in zip(model.named_parameters(), official.named_parameters()):
        assert n == m
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    for scale in (1., 3.):
        options = {"cfg_interval": True, "cfg_interval_start": .11} if family == "lightning" else {}
        torch.testing.assert_close(model.forward_with_cfg(x, t, y, scale, **options),
                                   official.forward_with_cfg(x, t, y, scale, **options), rtol=0, atol=0)
    state = rng_state()
    loss, terms = training_loss(build_transport(family), model, x, y)
    restore_rng(state)
    expected = transport_module(family).create_transport(**cfg["transport"]).training_losses(official, x, {"y": y})
    total = expected["loss"].mean() + (expected["cos_loss"].mean() if "cos_loss" in expected else 0)
    torch.testing.assert_close(loss, total, rtol=0, atol=0)
    assert ("cos_loss" in terms) == (family == "lightning")


@pytest.mark.parametrize("family", ["sit", "lightning"])
@pytest.mark.parametrize("variant", ["dual", "e4", "e8"])
def test_adapter_gradients_backbone_init_and_time_only(family, variant):
    torch.manual_seed(103)
    state = torch.get_rng_state()
    baseline = build_model(family, tiny=True)
    model = build_model(family, variant, tiny=True)
    assert torch.equal(state, torch.get_rng_state())
    base_state = baseline.state_dict()
    for name, tensor in model.backbone.state_dict().items():
        torch.testing.assert_close(tensor, base_state[name], rtol=0, atol=0)
    nonzero(model)
    x, t, y = inputs(family)
    captured = []
    for reader in model.readers:
        if reader.update_geometry is not None:
            reader.update_geometry.register_forward_pre_hook(lambda m, args: captured.append(args[2].detach()))
    loss = model(x, t, y).square().mean()
    loss.backward()
    for name, value in model.named_parameters():
        if value.requires_grad:
            assert value.grad is not None, name
            assert torch.isfinite(value.grad).all(), name
    for value in captured:
        torch.testing.assert_close(value, model.backbone.t_embedder(t))
    if variant in ("e4", "e8"):
        assert any(r.update_geometry.control.grad.abs().sum() > 0 for r in model.readers[:-1])


def test_reader_writer_independent_formula_and_gradient():
    gr, geometry = gr_modules()
    reader = gr.GatedResidual(8, bottleneck_dim=3, read_multiplier=2.)
    reader.read_geometry = "direction"
    reader.update_geometry = geometry.UpdateGeometry(8, "tangent")
    with torch.no_grad():
        reader.update_geometry.control.fill_(.1)
    state = torch.randn(2, 3, 16, requires_grad=True)
    update = torch.randn(2, 3, 8, requires_grad=True)
    time = torch.randn(2, 8, requires_grad=True)
    mixed, cache = reader.mix(state)
    output = reader.combine(update, cache, time)
    h = state.reshape(2, 3, 2, 8)
    n = h / (h.square().mean(-1, keepdim=True) + 1e-6).sqrt() * reader.norm_weight
    nflat = n.flatten(-2)
    logits = reader.input_mix_weight_up(torch.nn.functional.silu(reader.input_mix_weight_down(nflat) / 2))
    z = (2 * logits.sigmoid().reshape_as(n) * n).mean(-2)
    ref = n.mean(-2)
    expected_read = z * (ref.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
                         / z.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt())
    u = update[..., None, :] * (2 * (reader.block_inject_weight(nflat) / 2).sigmoid())[..., None]
    tang = u - h * (h * u).sum(-1, keepdim=True) / h.square().sum(-1, keepdim=True).clamp_min(1e-12)
    delta = .25 * torch.tanh(torch.nn.functional.linear(torch.nn.functional.rms_norm(time, (8,)),
                           reader.update_geometry.control, reader.update_geometry.bias))
    expected_write = (h + u + delta[:, None, None] * tang).flatten(-2)
    torch.testing.assert_close(mixed, expected_read)
    torch.testing.assert_close(output, expected_write)
    variables = [state, update, time] + list(reader.parameters())
    a = torch.autograd.grad(mixed.sum() + output.sum(), variables, retain_graph=True)
    b = torch.autograd.grad(expected_read.sum() + expected_write.sum(), variables)
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("family", ["sit", "lightning"])
def test_checkpoint_reproduces_next_update(tmp_path, family):
    model = build_model(family, "e8", tiny=True).train()
    ema = make_ema(model)
    cfg = recipe(family, "e8")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=cfg["betas"], weight_decay=0)
    transport = build_transport(family)
    x, _, y = inputs(family)
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss, _ = training_loss(transport, model, x, y)
        loss.backward()
        optimizer.step()
        update_ema(ema, model)
        return loss.detach().clone()
    step()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, ema, optimizer, step=1, data_state={"epoch": 0, "cursor": 2}, contract=cfg)
    expected = step()
    expected_model, expected_ema = copy.deepcopy(model.state_dict()), copy.deepcopy(ema.state_dict())
    expected_opt = copy.deepcopy(optimizer.state_dict())
    at, data = restore_checkpoint(path, model, ema, optimizer, contract=cfg, min_step=1)
    assert at == 1 and data == {"epoch": 0, "cursor": 2}
    torch.testing.assert_close(step(), expected, rtol=0, atol=0)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, expected_model[name], rtol=0, atol=0)
    for name, tensor in ema.state_dict().items():
        torch.testing.assert_close(tensor, expected_ema[name], rtol=0, atol=0)
    for index, values in optimizer.state_dict()["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(value, expected_opt["state"][index][key], rtol=0, atol=0)
    save_checkpoint(tmp_path / "resumed.pt", model, ema, optimizer, step=2,
                    data_state={"epoch": 0, "cursor": 4}, contract=cfg)
    with pytest.raises(ValueError, match="mismatch"):
        restore_checkpoint(path, model, ema, optimizer, contract={**cfg, "ema": .9})


def test_fixed_posterior_partition_reorder_repeat():
    eps = fixed_epsilon([2, 9, 1], [False, True, False], (4, 3, 3))
    torch.testing.assert_close(eps[1:2], fixed_epsilon([9], [True], (4, 3, 3)), rtol=0, atol=0)
    assert not torch.equal(eps[1:2], fixed_epsilon([9], [False], (4, 3, 3)))
    assert not torch.equal(eps[1:2], fixed_epsilon([9], [True], (4, 3, 3), seed=1))


@pytest.mark.parametrize("family", ["sit", "lightning"])
def test_official_sampler_executes(family):
    sampler = build_sampler(family)
    x = torch.randn(2, 4, 2, 2)
    # Actual official solver, known constant velocity and analytic endpoint.
    result = sampler(x, lambda z, t, **kw: torch.ones_like(z))[-1]
    torch.testing.assert_close(result, x + 1, atol=2e-5, rtol=2e-5)


def test_resume_sampler_matches_official_order_and_ignores_prefetch():
    from latent_official.data import ResumeBatchSampler
    from torch.utils.data.distributed import DistributedSampler
    sampler = ResumeBatchSampler(111, 4, rank=1, world=8, seed=12)
    official = DistributedSampler(list(range(111)), num_replicas=8, rank=1, seed=12)
    actual = list(iter(sampler))
    assert [i for batch in actual for i, _ in batch] == list(official)[:12]
    assert sampler.state_dict() == {"epoch": 0, "cursor": 0}
    sampler.commit()
    restored = ResumeBatchSampler(111, 4, rank=1, world=8, seed=12, **sampler.state_dict())
    assert list(iter(restored)) == actual[1:]
    sampler.commit()
    sampler.commit()
    assert sampler.state_dict() == {"epoch": 1, "cursor": 0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only parity")
@pytest.mark.parametrize("family", ["sit", "lightning"])
def test_cuda_rng_isolation_and_official_amp(family):
    from accelerate.utils.operations import convert_outputs_to_fp32
    saved = torch.cuda.get_rng_state()
    for variant in ("baseline", "dual", "e4", "e8"):
        build_model(family, variant, tiny=True)
        assert torch.equal(saved, torch.cuda.get_rng_state())
    model = build_model(family, tiny=True).cuda().eval()
    nonzero(model)
    x, t, y = (value.cuda() for value in inputs(family))
    transport = build_transport(family)
    before = rng_state()
    a, _ = training_loss(transport, model, x, y, mixed_precision=family == "lightning")
    restore_rng(before)
    def official_forward(x, t, **kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=family == "lightning"):
            return model(x, t, **kwargs)
    wrapped = convert_outputs_to_fp32(official_forward)
    terms = transport.training_losses(wrapped, x, {"y": y})
    b = terms["loss"].mean() + (terms["cos_loss"].mean() if "cos_loss" in terms else 0)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_real_rgb_loader_preprocess_and_spawn(tmp_path):
    from PIL import Image
    from torchvision import transforms
    from torch.utils.data import DataLoader
    from latent_official.data import OnlineImageNet, ResumeBatchSampler, flip_for
    from latent_official.upstream import vae_module
    for label in range(2):
        folder = tmp_path / str(label)
        folder.mkdir()
        for i in range(2):
            pixels = np.random.default_rng(label * 2 + i).integers(0, 256, (400, 310, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{i}.png")
    dataset = OnlineImageNet(tmp_path, expected_size=4, expected_classes=2)
    pil, _ = dataset.dataset[0]
    official = transforms.Compose([
        transforms.Lambda(lambda x: vae_module().center_crop_arr(x, 256)),
        transforms.RandomHorizontalFlip(p=float(flip_for(0, 0, 0))),
        transforms.ToTensor(), transforms.Normalize([.5] * 3, [.5] * 3)])
    torch.testing.assert_close(dataset[(0, 0)]["images"], official(pil), rtol=0, atol=0)
    loader = DataLoader(dataset, batch_sampler=ResumeBatchSampler(4, 2), num_workers=2,
                        multiprocessing_context="spawn", prefetch_factor=2)
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0]["images"].shape == (2, 3, 256, 256)
    with pytest.raises(ValueError, match="1,281,167"):
        OnlineImageNet(tmp_path)
