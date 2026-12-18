"""Independent output/all-gradient audit for opt-in official E8 kernels.

No checkpoints are loaded or written. The oracle is the original PyTorch
GatedResidual path, including its autocast and tangent geometry. Nonzero gates,
geometry controllers and output heads prevent zero initialization hiding errors.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F


def error_metrics(actual, expected):
    if actual is None or expected is None:
        return {"same_unused": actual is None and expected is None,
                "finite": actual is None and expected is None}
    a, b = actual.detach().double(), expected.detach().double()
    difference = a - b
    reference_l2 = b.norm().item()
    return {"finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
            "max_abs": difference.abs().max().item(),
            "rms_abs": difference.square().mean().sqrt().item(),
            "relative_l2": difference.norm().item() / max(reference_l2, 1e-30),
            "reference_l2": reference_l2,
            "reference_max_abs": b.abs().max().item(),
            "numel": b.numel()}


def metric_passes(metric, precision, kind, background=None):
    """Explicit audit gates, with separately recorded compiler rounding floor.

    FP32 is the strict algorithm check. BF16 gates are 0.5% for outputs and 1%
    for individual gradients, or three times the observed same-tensor eager vs
    compiled reference error. Absolute RMS 1e-7 only handles near-zero tensors.
    Every raw error remains in the report; these bounds are not exact equality.
    """
    if not metric.get("finite", False):
        return False
    if "same_unused" in metric:
        return metric["same_unused"]
    floor = 0.0 if background is None else background.get("relative_l2", 0.0)
    relative = ((5e-5 if kind == "output" else 2e-4) if precision == "fp32"
                else (0.005 if kind == "output" else 0.01))
    relative = max(relative, 3 * floor) if precision == "bf16" else relative
    return metric["rms_abs"] <= 1e-7 or metric["relative_l2"] <= relative


def configure(model, backend):
    try:
        from lakonlab.ops.e8_backend import configure_e8_backend
    except ModuleNotFoundError as exc:
        if exc.name != "lakonlab.ops.e8_backend":
            raise
        if backend not in ("reference", "legacy_fast", "legacy_cached"):
            raise RuntimeError("New backend integration is not installed yet") from exc
        count = 0
        for module in model.modules():
            if hasattr(module, "input_mix_weight_down") and hasattr(module, "read_geometry"):
                module.fused_geometry = False
                module.joint_geometry = {"reference": False, "legacy_fast": "fast_backward",
                                         "legacy_cached": "cached_fast"}[backend]
                module.geometry_write_backend = "reference"
                count += 1
        return {"backend": backend, "reader_count": count, "fallback_configuration": True}
    return configure_e8_backend(model, backend)


def state_contract(model, backend):
    before = {name: (id(value), value.shape, value.dtype, value.requires_grad)
              for name, value in model.named_parameters()}
    keys = tuple(model.state_dict())
    original_values = {name: value.detach().clone() for name, value in model.state_dict().items()}
    configuration = configure(model, backend)
    after = {name: (id(value), value.shape, value.dtype, value.requires_grad)
             for name, value in model.named_parameters()}
    return {"parameter_identity_shape_dtype_unchanged": before == after,
            "state_dict_keys_unchanged": keys == tuple(model.state_dict()),
            "state_dict_values_unchanged": all(torch.equal(value, model.state_dict()[name])
                                               for name, value in original_values.items()),
            "configuration": configuration}


def activate_paths(model):
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and ("adaLN_modulation" in name or name.endswith("final_layer.linear")):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.normal_(module.bias, std=0.02)
            if hasattr(module, "component") and module.component == "tangent":
                nn.init.normal_(module.control, std=0.025)
                module.bias.fill_(0.125)


def strip_upstream_compile(model):
    for module in model.modules():
        if hasattr(module.forward, "__wrapped__"):
            module.forward = module.forward.__wrapped__.__get__(module, type(module))


class MixerProbe(nn.Module):
    def __init__(self, width):
        super().__init__()
        from paired_official.upstream import gr_modules
        gr, geometry = gr_modules()
        self.reader = gr.GatedResidual(width, bottleneck_dim=24, read_multiplier=2.0)
        self.reader.read_geometry = "direction"
        self.reader.update_geometry = geometry.UpdateGeometry(width, "tangent")

    def forward(self, x, time):
        read, cache = self.reader.mix(x)
        # This fixed differentiable branch makes both read and writer active,
        # without introducing a second custom implementation as an oracle.
        update = torch.tanh(read) + 0.1 * read.square()
        return self.reader.combine(update, cache, diffusion_cond=time)


def high_precision_mixer(model, x, time):
    """FP64 equations for diagnosing ill-conditioned FP32 edge cases only.

    This does not emulate BF16 or its rounding boundaries. RMSNorm's default
    epsilon in the FP32 time controller is retained explicitly.
    """
    reader = model.reader
    state = x.double().unflatten(-1, (2, reader.hidden_size))
    norm = state * torch.rsqrt(state.square().mean(-1, keepdim=True) + reader.eps)
    norm = norm * reader.norm_weight.double()
    flat = norm.flatten(-2)
    hidden = F.silu(F.linear(flat, reader.input_mix_weight_down.weight.double()) / 2)
    gate = reader.read_multiplier * F.linear(hidden, reader.input_mix_weight_up.weight.double()).sigmoid()
    weighted = (norm * gate.unflatten(-1, (2, reader.hidden_size))).mean(-2)
    average = norm.mean(-2)
    reference_rms = average.square().mean(-1, keepdim=True).clamp_min(reader.eps ** 2).sqrt()
    weighted_rms = weighted.square().mean(-1, keepdim=True).clamp_min(reader.eps ** 2).sqrt()
    read = weighted * (reference_rms / weighted_rms.clamp_min(reader.eps))
    output = torch.tanh(read) + 0.1 * read.square()
    injection = 2 * (F.linear(flat, reader.block_inject_weight.weight.double()) / 2).sigmoid()
    update = output.unsqueeze(-2) * injection.unsqueeze(-1)
    radial = state * ((state * update).sum(-1, keepdim=True)
                      / state.square().sum(-1, keepdim=True).clamp_min(1e-12))
    t = F.rms_norm(time.double(), (time.shape[-1],), eps=torch.finfo(torch.float32).eps)
    geometry = reader.update_geometry
    delta = 0.25 * torch.tanh(F.linear(t, geometry.control.double(), geometry.bias.double()))
    return (state + update + delta[:, None, None, :] * (update - radial)).flatten(-2)


class BlockProbe(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        from paired_official.models import E8Block
        from paired_official.upstream import jit_modules
        source, _ = jit_modules()
        self.block = E8Block(source.JiTBlock(768, 12), 768, "jit")
        self.rope = source.VisionRotaryEmbeddingFast(dim=32, pt_seq_len=16,
                                                     num_cls_token=tokens - 256)

    def forward(self, x, condition, time):
        from paired_official.models import E8Block
        return E8Block.flush_write(self.block(x, condition, time, self.rope),
            native_math=getattr(self.block.readers[0], 'e8_kernel_backend', 'reference')=='pipelined_native')


class TinyProbe(nn.Module):
    def __init__(self):
        super().__init__()
        from paired_official.models import build_model
        self.model = build_model("jit-b", "e8", tiny=True, seed=731)

    def forward(self, x, time):
        labels = torch.arange(x.shape[0], device=x.device, dtype=torch.long)
        return self.model(x, labels, t=time)


def make_case(scope, tokens, pattern, batch):
    torch.manual_seed(732 + tokens)
    if scope == "tiny":
        model = TinyProbe()
        inputs = {"image": torch.randn(batch, 3, 16, 16, device="cuda"),
                  "time": torch.linspace(0.1, 0.9, batch, device="cuda")}
    else:
        width = 768
        model = BlockProbe(tokens) if scope == "block" else MixerProbe(width)
        state = torch.randn(batch, tokens, 2 * width, device="cuda")
        if pattern == "zero":
            state.zero_()
        elif pattern == "tiny":
            state.mul_(1e-9)
        elif pattern == "antipodal":
            state[..., width:] = -state[..., :width]
        elif pattern == "near_antipodal":
            state[..., width:] = -state[..., :width] + 1e-5 * torch.randn_like(state[..., width:])
        inputs = {"state": state}
        if scope == "block":
            inputs["condition"] = torch.randn(batch, width, device="cuda")
        inputs["time_embedding"] = torch.randn(batch, width, device="cuda")
    model = model.cuda().eval()
    activate_paths(model)
    strip_upstream_compile(model)
    return model, inputs


def evaluate(model, inputs, precision, compiled=False, compile_mode="default", probe_dtype=None):
    local_inputs = {key: value.detach().clone().requires_grad_() for key, value in inputs.items()}
    named_parameters = {key: value for key, value in model.named_parameters() if value.requires_grad}
    target = torch.compile(model, fullgraph=True, dynamic=False,
                           mode=compile_mode) if compiled else model
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        output = target(*local_inputs.values())
    generator = torch.Generator(device="cuda").manual_seed(733)
    # A cross-precision oracle must use the same cotangent: randn's samples
    # differ by dtype, not merely by rounding the same FP32 sample.
    probe = torch.randn(output.shape, generator=generator, device="cuda",
                        dtype=output.dtype if probe_dtype is None else probe_dtype).to(output.dtype)
    gradients = torch.autograd.grad(output, (*local_inputs.values(), *named_parameters.values()),
                                    probe, allow_unused=True)
    names = [*(f"input/{name}" for name in local_inputs),
             *(f"parameter/{name}" for name in named_parameters)]
    result = {"output": output.detach(),
              **{name: None if gradient is None else gradient.detach()
                 for name, gradient in zip(names, gradients)}}
    return result


def compare(actual, expected, precision, background=None):
    tensors = {}
    for name, value in expected.items():
        metric = error_metrics(actual[name], value)
        metric["pass"] = metric_passes(metric, precision, "output" if name == "output" else "gradient",
                                        None if background is None else background["tensors"].get(name))
        tensors[name] = metric
    gradient_rows = [row for name, row in tensors.items() if name != "output" and "rms_abs" in row]
    aggregate_error = sum(row["rms_abs"] ** 2 * row["numel"] for row in gradient_rows) ** 0.5
    aggregate_reference = sum(row["reference_l2"] ** 2 for row in gradient_rows) ** 0.5
    return {"pass": all(row["pass"] for row in tensors.values()), "tensors": tensors,
            "aggregate_gradient_relative_l2": aggregate_error / max(aggregate_reference, 1e-30),
            "max_output_relative_l2": tensors["output"].get("relative_l2"),
            "max_gradient_relative_l2": max((row.get("relative_l2", 0.0)
                                               for name, row in tensors.items() if name != "output"), default=0),
            "failed_tensors": [name for name, row in tensors.items() if not row["pass"]]}


def run_case(scope, tokens, pattern, precision, backend, execution, batch, compile_mode="default", fp32_oracle=False):
    model, inputs = make_case(scope, tokens, pattern, batch)
    contract = state_contract(model, "reference")
    candidate = copy.deepcopy(model)
    candidate_contract = state_contract(candidate, backend)
    candidate.load_state_dict(model.state_dict(), strict=True)
    reference = evaluate(model, inputs, precision)
    result = {"scope": scope, "tokens": tokens, "pattern": pattern, "precision": precision,
              "backend": backend, "execution": execution, "reference_contract": contract,
              "candidate_contract": candidate_contract, "strict_state_dict_reload": True,
              "trainable_parameter_tensors": sum(p.requires_grad for p in model.parameters()),
              "reference_nonzero_gradient_tensors": sum(value is not None and bool(value.abs().max())
                                                        for name, value in reference.items() if name.startswith("parameter/"))}
    if execution in ("eager", "both"):
        eager_candidate = evaluate(candidate, inputs, precision)
        result["eager"] = compare(eager_candidate, reference, precision)
    if execution in ("compiled", "both"):
        compiled_reference = evaluate(model, inputs, precision, True, compile_mode)
        natural = compare(compiled_reference, reference, precision)
        result["reference_compiler_rounding"] = natural
        compiled_candidate = evaluate(candidate, inputs, precision, True, compile_mode)
        result["compiled_vs_compiled_reference"] = compare(compiled_candidate, compiled_reference, precision, natural)
        result["compiled_vs_eager_reference"] = compare(compiled_candidate, reference, precision, natural)
    if fp32_oracle and precision == "bf16":
        oracle = evaluate(model, inputs, "fp32", probe_dtype=reference["output"].dtype)
        diagnostic = {"same_output_cotangent_dtype": str(reference["output"].dtype),
                      "reference_eager_vs_fp32": compare(reference, oracle, "bf16")}
        if execution in ("compiled", "both"):
            diagnostic["reference_compiled_vs_fp32"] = compare(compiled_reference, oracle, "bf16")
            diagnostic["candidate_compiled_vs_fp32"] = compare(compiled_candidate, oracle, "bf16")
            diagnostic["controller_values"] = {
                name: {"fp32": value.item(), "reference_bf16_compiled": compiled_reference[name].item(),
                       "candidate_bf16_compiled": compiled_candidate[name].item()}
                for name, value in oracle.items()
                if "update_geometry.bias" in name and value is not None and value.numel() == 1}
        result["fp32_oracle_diagnostic"] = diagnostic
    # The primary compiled comparison has the same execution mode on both
    # sides. Eager-vs-compiled remains an explicit diagnostic: the native
    # compiler itself may change reduction order on near-antipodal inputs.
    decisive = [result[key] for key in ("eager", "compiled_vs_compiled_reference") if key in result]
    result["pass"] = all(value["pass"] for value in decisive)
    result["pass"] &= all(candidate_contract[key] for key in (
        "parameter_identity_shape_dtype_unchanged", "state_dict_keys_unchanged", "state_dict_values_unchanged"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=["writer", "fused"])
    parser.add_argument("--scopes", nargs="+", choices=["tiny", "block", "mixer"], default=["tiny", "block", "mixer"])
    parser.add_argument("--precisions", nargs="+", choices=["fp32", "bf16"], default=["fp32", "bf16"])
    parser.add_argument("--tokens", nargs="+", type=int, default=[256, 288])
    parser.add_argument("--patterns", nargs="+", choices=["random", "zero", "tiny", "antipodal", "near_antipodal"], default=["random", "zero", "tiny", "antipodal", "near_antipodal"])
    parser.add_argument("--execution", choices=["eager", "compiled", "both"], default="eager")
    parser.add_argument("--compile-mode", choices=["default", "max-autotune-no-cudagraphs"], default="default")
    parser.add_argument("--fp32-oracle", action="store_true", help="Diagnose BF16 errors against FP32 with the same output cotangent")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.cache_size_limit = 256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_paths = [ROOT / "paired_official/models.py", ROOT / "lakonlab/models/architectures/lightningdit/modules.py",
                    ROOT / "lakonlab/models/architectures/lightningdit/residual_geometry.py", Path(__file__),
                    *sorted((ROOT / "lakonlab/ops").glob("e8_*.py")), *sorted((ROOT / "lakonlab/ops").glob("gr_*.py"))]
    report = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(), "tf32": False,
              "rank": 24, "streams": 2, "nonzero_gates_and_head": True, "compile_mode": args.compile_mode,
              "emulate_precision_casts_env": os.environ.get("TORCHINDUCTOR_EMULATE_PRECISION_CASTS", "0"),
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
              "tolerance_policy": "FP32 output relative L2 <=5e-5, individual gradients <=2e-4; BF16 output <=0.005, gradients <=0.01, or 3x same-tensor reference compiler rounding; absolute RMS <=1e-7 accepted near zero. Raw errors retained.",
              "cases": []}
    for backend in args.backends:
        for scope in args.scopes:
            for tokens in ([16] if scope == "tiny" else args.tokens):
                for pattern in (args.patterns if scope == "mixer" else ["random"]):
                    for precision in args.precisions:
                        started = time.monotonic()
                        key = dict(scope=scope, tokens=tokens, pattern=pattern, precision=precision,
                                   backend=backend, execution=args.execution, batch=args.batch,
                                   compile_mode=args.compile_mode, fp32_oracle=args.fp32_oracle)
                        try:
                            result = run_case(**key)
                        except Exception:
                            result = {**key, "pass": False, "error": traceback.format_exc()}
                        result["seconds"] = time.monotonic() - started
                        report["cases"].append(result)
                        report["pass"] = all(case["pass"] for case in report["cases"])
                        args.output.write_text(json.dumps(report, indent=2) + "\n")
                        summary = {**key, "pass": result["pass"], "seconds": round(result["seconds"], 2),
                                   "errors": {name: value["failed_tensors"] for name, value in result.items()
                                              if isinstance(value, dict) and "failed_tensors" in value}}
                        if "error" in result:
                            summary["error"] = result["error"]
                        print(json.dumps(summary), flush=True)
                        torch.cuda.empty_cache()
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
