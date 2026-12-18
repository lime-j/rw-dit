"""Bounded local performance probe. Never loads/saves a training checkpoint."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
import torch
import torch.distributed as dist
from lakonlab.ops.e8_backend import BACKENDS


class HostMemory:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.stop = threading.Event()
        self.rows = []
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        proc = psutil.Process()
        while not self.stop.is_set():
            rss = pss = locked = 0
            for p in [proc, *proc.children(recursive=True)]:
                try:
                    info = p.memory_full_info()
                    rss += info.rss
                    pss += getattr(info, 'pss', 0)
                    for line in Path(f'/proc/{p.pid}/status').read_text().splitlines():
                        if line.startswith('VmLck:'):
                            locked += int(line.split()[1]) * 1024
                except (psutil.Error, OSError):
                    pass
            self.rows.append((rss, pss, locked))
            self.stop.wait(.2)

    def start(self):
        if self.enabled:
            self.thread.start()

    def finish(self):
        if not self.enabled:
            return {}
        self.stop.set()
        self.thread.join()
        return {name: max((r[i] for r in self.rows), default=0) / 2**30
                for i, name in enumerate(['peak_tree_rss_gib', 'peak_tree_pss_gib', 'peak_tree_vmlck_gib'])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--family', choices=['jit-b', 'jit', 'repa', 'sit', 'lightning'], required=True)
    p.add_argument('--variant', choices=['baseline', 'ours', 'ours-k4', 'ours-k6', 'ours-k8', 'e8', 'e8-4stream', 'e8-6stream', 'e8-8stream'], required=True)
    p.add_argument('--depth', type=int, default=None)
    p.add_argument('--mode', choices=['train', 'inference', 'sample'], required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--e8-backend', default='reference',
                   choices=BACKENDS)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--no-host-memory-polling', action='store_true', help='Disable Python process-tree memory polling for latency sensitivity measurement; CUDA allocator peak remains measured')
    p.add_argument('--activate-paths', action='store_true',
                   help='Use seeded nonzero AdaLN/head/geometry parameters for a performance-only probe')
    p.add_argument('--audit-nfe', action='store_true',
                   help='Count actual JiT backbone calls in one extra untimed sampling run')
    p.add_argument('--deterministic-aten', action='store_true',
                   help='Apply identical deterministic reductions and ATen GEMMs to every compared JiT-B model')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(20260920)
    local = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    torch.cuda.set_device(local)
    if world > 1:
        assert a.mode == 'train'
        dist.init_process_group('nccl', device_id=torch.device('cuda', local))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    paired = a.family in ('jit-b', 'jit', 'repa')
    jit = a.family in ('jit-b', 'jit')
    build_start = time.perf_counter()
    if paired:
        from paired_official.models import build_model, compile_blocks
        from paired_official.recipes import recipe
        from paired_official.losses import jit_loss, repa_loss
    else:
        from latent_official.model import build_model, build_transport, training_loss
        from latent_official.recipes import recipe
    cfg = recipe(a.family, a.variant)
    model = (build_model(a.family, a.variant, depth=a.depth) if paired else build_model(a.family, a.variant)).cuda()
    if a.activate_paths:
        if a.family != 'jit-b' or a.mode == 'train':
            raise ValueError('--activate-paths is a JiT-B inference/sample probe only')
        from tools.validate_e8_optimization import activate_paths
        activate_paths(model)
    if a.e8_backend != 'reference':
        if a.variant == 'baseline':
            raise ValueError('--e8-backend requires a multi-stream residual variant (--variant ours / e8)')
        from lakonlab.ops.e8_backend import configure_e8_backend
        print('E8_BACKEND', configure_e8_backend(model, a.e8_backend), flush=True)
    model.train(a.mode == 'train')
    if a.compile:
        torch._dynamo.config.optimize_ddp = False
        torch._dynamo.config.cache_size_limit = 256
        if a.deterministic_aten:
            if a.family != 'jit-b' or a.mode == 'train':
                raise ValueError('--deterministic-aten is a JiT-B inference/sample protocol')
            import torch._inductor.config as inductor_config
            inductor_config.max_autotune_gemm_backends = 'ATEN'
        if paired:
            compile_blocks(model, a.family, a.variant, deterministic_reductions=a.deterministic_aten)
        else:
            model.compile(mode='max-autotune-no-cudagraphs', fullgraph=True, dynamic=False)
    else:
        # Official JiT has a decorated forward: make eager explicit for BOTH variants.
        torch._dynamo.config.disable = True
    params = list(model.parameters())
    trainable = [v for v in params if v.requires_grad]
    dtype = torch.bfloat16 if jit or a.family == 'lightning' else (torch.float16 if a.family == 'repa' and a.mode == 'train' else torch.float32)
    shape = (3, 256, 256) if jit else ((32, 16, 16) if a.family == 'lightning' else (4, 32, 32))
    x = torch.randn(a.batch, *shape, device='cuda')
    y = torch.randint(0, 1000, (a.batch,), device='cuda')
    t = torch.full((a.batch,), .5, device='cuda')
    teacher = torch.randn(a.batch, 256, 768, device='cuda') if a.family == 'repa' else None
    transport = build_transport(a.family) if not paired else None
    ema = [v.detach().clone() for v in params] if a.mode == 'train' else []
    # Match the current official trainer's AdamW default, rather than silently fusing it.
    opt = torch.optim.AdamW(trainable, lr=cfg['lr'], betas=cfg['betas'], weight_decay=0.) if a.mode == 'train' else None
    scaler = torch.amp.GradScaler('cuda', enabled=a.family == 'repa' and a.mode == 'train')
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], static_graph=True,
            gradient_as_bucket_view=True, bucket_cap_mb=128) if world > 1 else model
    skipped_updates = 0
    nfe = 0
    last = None
    def autocast():
        return torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32)

    def forward(xx=x, tt=t, yy=y):
        with autocast():
            return model(xx, yy, t=tt) if jit else model(xx, tt, yy)

    sample_fn = None
    sample_cfg = None
    if a.mode == 'sample':
        if jit:
            sample_cfg = dict(method='official_heun', steps=50, actual_backbone_nfe=198,
                              cfg=model.cfg_scale, cfg_implementation='two sequential forwards every evaluation')
            def sample_fn():
                with autocast():
                    return model.generate(y)
        elif a.family == 'repa':
            from paired_official.upstream import repa_module
            sample_cfg = dict(method='official_euler_maruyama', steps=250, cfg=1.8)
            def repa_forward(xx, tt, **kw):
                nonlocal nfe
                nfe += 1
                return model(xx, tt, **kw)
            def sample_fn():
                return repa_module('samplers').euler_maruyama_sampler(repa_forward, x, y,
                    num_steps=250, cfg_scale=1.8, guidance_low=0., guidance_high=.7, path_type='linear')
        else:
            from tools.eval_official_latent_standalone import evaluation_recipe, build_evaluation_sampler, sample_latents
            sample_cfg = evaluation_recipe(cfg, 'sit-sde250-nocfg' if a.family == 'sit' else 'original')
            sampler = build_evaluation_sampler(a.family, sample_cfg)
            def sample_fn():
                nonlocal nfe
                out, count = sample_latents(model, sampler, sample_cfg, x, y)
                nfe += count
                return out

    def step():
        nonlocal last, skipped_updates
        if a.mode != 'train':
            # The frozen SiT drift/score reuse checks tensor version counters.
            # Its official evaluator uses no_grad; inference tensors have no counter.
            context = torch.no_grad if a.family == 'sit' and a.mode == 'sample' else torch.inference_mode
            with context():
                out = sample_fn() if sample_fn else forward()
                last = out[0] if isinstance(out, tuple) else out
            return
        opt.zero_grad(set_to_none=True)
        if jit:
            loss = jit_loss(ddp, x, y)[0]
        elif a.family == 'repa':
            loss = repa_loss(ddp, x, y, teacher)[0]
        else:
            loss = training_loss(transport, ddp, x, y, mixed_precision=a.family == 'lightning')[0]
        scaler.scale(loss).backward()
        if cfg.get('grad_clip') is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, cfg['grad_clip'])
        old_scale = scaler.get_scale() if scaler.is_enabled() else None
        scaler.step(opt)
        scaler.update()
        if old_scale is not None:
            skipped_updates += int(scaler.get_scale() < old_scale)
        with torch.no_grad():
            # foreach retains the usual FP32 EMA semantics; explicitly recorded below.
            torch._foreach_lerp_(ema, params, 1 - cfg['ema'])
        last = loss.detach()

    warm_host = HostMemory(enabled=not a.no_host_memory_polling); warm_host.start()
    warm_start = time.perf_counter()
    print('WARMUP_START', vars(a), flush=True)
    for i in range(a.warmup):
        step()
        if i == 0:
            torch.cuda.synchronize(); print('FIRST_STEP_SECONDS', time.perf_counter()-warm_start, flush=True)
    torch.cuda.synchronize()
    warm_seconds = time.perf_counter() - warm_start
    warm_mem = warm_host.finish()
    assert torch.isfinite(last).all().item(), 'nonfinite warmup output'
    if opt:
        assert len(opt.state) > 0, 'optimizer never initialized'
    print('WARMUP_DONE', warm_seconds, flush=True)
    start_allocated = torch.cuda.memory_allocated()
    start_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    steady_host = HostMemory(enabled=not a.no_host_memory_polling); steady_host.start()
    rows = []
    skipped_before = skipped_updates
    nfe = 0
    for repeat in range(a.repeats):
        if world > 1: dist.barrier()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(a.steps)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for before, after in events:
            before.record(); step(); after.record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if world > 1:
            maximum = torch.tensor(elapsed, device='cuda', dtype=torch.float64)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX); elapsed = maximum.item()
        times = [before.elapsed_time(after) for before, after in events]
        assert torch.isfinite(last).all().item(), 'nonfinite measured output'
        row = dict(repeat=repeat, times_ms=times, p50_ms=statistics.median(times),
                   p90_ms=sorted(times)[min(len(times)-1, int(.9*len(times)))],
                   wall_seconds=elapsed, images_s=a.batch*world*a.steps/elapsed)
        rows.append(row)
        print('REPEAT', repeat, row['p50_ms'], row['images_s'], flush=True)
    host = steady_host.finish()
    memory = dict(start_allocated_gib=start_allocated/2**30, start_reserved_gib=start_reserved/2**30,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, **host)
    memory['peak_increment_allocated_gib'] = memory['peak_allocated_gib']-memory['start_allocated_gib']
    source_paths = ['tools/benchmark_e8_local.py','paired_official/models.py','paired_official/recipes.py',
        'latent_official/model.py','latent_official/recipes.py','lakonlab/models/architectures/lightningdit/modules.py',
        'lakonlab/models/architectures/lightningdit/residual_geometry.py']
    source_paths += [str(s.relative_to(ROOT)) for s in sorted((ROOT/'lakonlab/ops').glob('e8_*.py'))]
    if a.activate_paths:
        source_paths.append('tools/validate_e8_optimization.py')
    loaded_sources = set()
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT) and path.suffix == '.py' and path.is_file():
                loaded_sources.add(str(path.relative_to(ROOT)))
    report = dict(args={**vars(a), 'output':str(a.output)}, recipe=cfg, rows=rows, memory=memory,
        torch=torch.__version__, python=sys.version, python_executable=sys.executable,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        gpu_uuid=str(torch.cuda.get_device_properties(local).uuid), world=world, rank=local,
        parameters=sum(v.numel() for v in params), trainable_parameters=sum(v.numel() for v in trainable),
        precision=str(dtype), tf32=True, checkpoint=('none: seeded random initialization with nonzero AdaLN/head/geometry paths, performance only'
            if a.activate_paths else 'none: seeded random initialization, performance only'),
        compile_protocol='deterministic reductions / ATen GEMM' if a.deterministic_aten else 'default max-autotune-no-cudagraphs',
        scope='resident synthetic input; excludes loader/H2D, VAE/teacher, decode and file I/O',
        optimizer='AdamW default foreach; FP32 state' if a.mode == 'train' else None,
        ema='single FP32 foreach lerp' if a.mode == 'train' else None,
        sampler=sample_cfg, measured_nfe=nfe, skipped_measured_updates=skipped_updates-skipped_before,
        initialization_and_warmup_seconds=time.perf_counter()-build_start-sum(r['wall_seconds'] for r in rows),
        warmup_seconds=warm_seconds, warmup_host_memory=warm_mem,
        host_memory_note=('disabled for timing sensitivity; no CPU memory estimate' if a.no_host_memory_polling else '200ms process-tree polling; RSS includes shared pages; PSS apportions shared pages; VmLck is NOT CUDA pinned allocator usage'),
        source_sha256={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in source_paths},
        loaded_source_sha256={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sorted(loaded_sources)})
    if world > 1:
        a.output = a.output.with_name(a.output.stem+f'-rank{local}.json')
    if a.audit_nfe:
        if not jit or a.mode != 'sample':
            raise ValueError('--audit-nfe requires JiT sampling')
        calls = [0]
        def count_backbone(module, inputs):
            calls[0] += 1
        handle = model.net.register_forward_pre_hook(count_backbone)
        try:
            step()
            torch.cuda.synchronize()
        finally:
            handle.remove()
        report['audited_backbone_nfe'] = calls[0]
        report['nfe_audit_scope'] = 'one extra untimed generate after memory and timing measurements'
        assert calls[0] == sample_cfg['actual_backbone_nfe'], calls[0]
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    if a.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                    profile_memory=True, record_shapes=True) as prof:
            step(); step(); step(); torch.cuda.synchronize()
        prof.export_chrome_trace(str(a.output.with_suffix('.trace.json')))
        a.output.with_suffix('.kernels.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=60))
    print('COMPLETE', str(a.output), flush=True)
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__':
    main()
