"""Reproducible, sequential single-GPU inference comparisons.

This driver refuses a busy GPU, records competing processes during measurement,
and saves immutable source copies before each subprocess. It does not change
GPU clocks or stop other jobs. The benchmark excludes cold compilation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def query(arguments):
    return subprocess.check_output(['nvidia-smi', *arguments], text=True).strip()


def gpu_processes(uuid):
    rows = query(['--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory',
                  '--format=csv,noheader,nounits'])
    return [r for r in rows.splitlines() if r.split(',')[0].strip() == uuid]


def sources():
    paths = set((ROOT / 'lakonlab/ops').glob('*.py'))
    paths.update((ROOT / 'paired_official').rglob('*.py'))
    paths.update((ROOT / 'lakonlab/models/architectures/lightningdit').glob('*.py'))
    paths.update([ROOT / 'latent_official/upstream.py', ROOT / 'latent_official/model.py',
                  ROOT / 'latent_official/recipes.py', ROOT / 'tools/benchmark_e8_local.py',
                  ROOT / 'tools/validate_e8_optimization.py',
                  Path(__file__).resolve()])
    return sorted(paths)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--cases', nargs='+', default=['baseline', 'reference',
                   'fused_inference'])
    p.add_argument('--mode', choices=['inference', 'sample'], default='inference')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--no-host-memory-polling', action='store_true')
    p.add_argument('--activate-paths', action='store_true')
    p.add_argument('--audit-nfe', action='store_true')
    p.add_argument('--deterministic-aten', action='store_true')
    p.add_argument('--cache-root', type=Path,
                   help='Shared cache for this comparison; defaults to a fresh cache below output')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    gpu = query(['-i', str(a.gpu), '--query-gpu=uuid', '--format=csv,noheader'])
    hardware = query(['-i', str(a.gpu), '--query-gpu=index,uuid,name,driver_version,power.limit,clocks.max.sm,clocks.max.memory', '--format=csv'])
    cache = (a.cache_root or (a.output / 'compiler_cache')).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), OMP_NUM_THREADS='2',
               TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
               TRITON_CACHE_DIR=str(cache / 'triton'),
               TORCHINDUCTOR_COMPILE_THREADS='2', TMPDIR=str(cache),
               PYTHONDONTWRITEBYTECODE='1')
    results = []
    suite_sources = {str(s.relative_to(ROOT)):digest(s) for s in sources()}
    (a.output / 'suite-source.json').write_text(json.dumps(suite_sources,indent=2)+'\n')
    for round_index in range(a.rounds):
        # Alternate order to reveal thermal/order effects without changing cases.
        for case in (a.cases if round_index % 2 == 0 else a.cases[::-1]):
            name = f'round{round_index}-{case}-{a.mode}'
            directory = a.output / name
            directory.mkdir(exist_ok=False)
            competing = gpu_processes(gpu)
            if competing:
                raise RuntimeError(f'GPU {a.gpu} is busy; no benchmark launched: {competing}')
            hashes = {}
            for source in sources():
                relative = source.relative_to(ROOT)
                destination = directory / 'source' / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                content = source.read_bytes()
                destination.write_bytes(content)
                hashes[str(relative)] = hashlib.sha256(content).hexdigest()
            output = directory / 'result.json'
            command = [sys.executable, str(ROOT / 'tools/benchmark_e8_local.py'),
                       '--family', 'jit-b', '--variant', 'baseline' if case == 'baseline' else 'e8',
                       '--e8-backend', 'reference' if case == 'baseline' else case,
                       '--mode', a.mode, '--batch', str(a.batch), '--compile',
                       '--warmup', str(a.warmup), '--steps', str(a.steps),
                       '--repeats', str(a.repeats), '--output', str(output)]
            if a.profile:
                command.append('--profile')
            if a.no_host_memory_polling:
                command.append('--no-host-memory-polling')
            if a.activate_paths:
                command.append('--activate-paths')
            if a.audit_nfe:
                command.append('--audit-nfe')
            if a.deterministic_aten:
                command.append('--deterministic-aten')
            record = dict(command=command, hardware=hardware, gpu_uuid=gpu,
                          start_time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                          source_before=hashes, gpu_observations=[],
                          environment={k: env[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
                          'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_COMPILE_THREADS',
                          'TMPDIR', 'PYTHONDONTWRITEBYTECODE', 'PYTHONPATH', 'CUTE_DSL_CACHE_DIR'] if k in env})
            def save():
                (directory / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
            save()
            print('START', name, flush=True)
            started = time.monotonic()
            with (directory / 'run.log').open('w') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                while process.poll() is None:
                    record['gpu_observations'].append(dict(elapsed=time.monotonic() - started,
                                                           processes=gpu_processes(gpu)))
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                record['returncode'] = process.returncode
                record['pid'] = process.pid
            record['elapsed_seconds'] = time.monotonic() - started
            record['source_after'] = {s: digest(ROOT / s) for s in hashes}
            record['changed_sources'] = [s for s in hashes if hashes[s] != record['source_after'][s]]
            loaded = json.loads(output.read_text()).get('loaded_source_sha256', {}) if output.exists() else {}
            record['changed_loaded_sources'] = [s for s in record['changed_sources'] if s in loaded]
            record['loaded_source_drift_from_suite'] = [s for s,h in loaded.items()
                if s in suite_sources and (hashes.get(s) != suite_sources[s] or h != suite_sources[s])]
            record['competing_processes'] = sorted({row for obs in record['gpu_observations']
                for row in obs['processes'] if int(row.split(',')[1]) != process.pid})
            record['valid'] = (record['returncode'] == 0 and bool(loaded) and not record['changed_loaded_sources']
                               and not record['loaded_source_drift_from_suite']
                               and not record['competing_processes'])
            save()
            results.append(dict(case=case, round=round_index, valid=record['valid'],
                                result=str(output), seconds=record['elapsed_seconds']))
            (a.output / 'completion.json').write_text(json.dumps(results, indent=2) + '\n')
            print('FINISH', name, results[-1], flush=True)
            if not record['valid']:
                raise RuntimeError(f'Invalid measurement; see {directory / "manifest.json"}')


if __name__ == '__main__':
    main()
