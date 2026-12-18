"""Real ImageNet + compiled official JiT + FP32 DDP bounded train benchmark."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from itertools import islice

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# multiprocessing's Unix socket paths must fit sockaddr_un (108 bytes on Linux).
# Keep IPC short; Inductor and Triton caches still use explicit disk-backed paths.
ipc=Path('/tmp/e8ddp-ipc');ipc.mkdir(exist_ok=True)
os.environ['TMPDIR']=str(ipc)
# Give each rank one visible GPU so cached device-0 compiled graphs are reusable.
# Global rank still controls DDP/data sharding; only the local CUDA ordinal changes.
if int(os.environ.get('WORLD_SIZE',1)) > 1:
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    if len(visible)>1:
        os.environ['CUDA_VISIBLE_DEVICES']=visible[int(os.environ['LOCAL_RANK'])]
import torch
import torch.distributed as dist
from paired_official.models import build_model,compile_blocks
from paired_official.recipes import recipe
from paired_official.losses import jit_loss
from paired_official.data import ImageNet,ResumeBatchSampler
from tools.benchmark_e8_local import HostMemory
from lakonlab.ops.e8_backend import BACKENDS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--family',choices=['jit-b','jit'],default='jit-b')
    p.add_argument('--variant',choices=['baseline','ours','e8'],required=True)
    p.add_argument('--e8-backend',default='reference',
        choices=BACKENDS)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    torch.cuda.set_device(0);torch.set_num_threads(2)
    torch.manual_seed(20260920)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    if world>1:dist.init_process_group('nccl',device_id=torch.device('cuda',0))
    cfg=recipe(a.family,a.variant)
    model=build_model(a.family,a.variant).cuda().train()
    if a.e8_backend != 'reference':
        if a.variant not in ('ours', 'e8'):raise ValueError('--e8-backend requires --variant ours (or e8)')
        from lakonlab.ops.e8_backend import configure_e8_backend
        configure_e8_backend(model,a.e8_backend)
    params=list(model.parameters());ema=[v.detach().clone() for v in params]
    opt=torch.optim.AdamW(params,lr=cfg['lr'],betas=cfg['betas'],weight_decay=0.)
    compile_blocks(model,a.family,a.variant)
    ddp=torch.nn.parallel.DistributedDataParallel(model,device_ids=[0],static_graph=True,
        gradient_as_bucket_view=True,bucket_cap_mb=128) if world>1 else model
    root=os.environ.get('IMAGENET_TRAIN_DIR', './data/imagenet/train')
    dataset=ImageNet(root,a.family)
    sampler=ResumeBatchSampler(len(dataset),a.batch,rank,world)
    # Retain a full prefetch window throughout timing, then drain before shutdown.
    # Stopping workers with tensor IPC still queued can abort in this runtime.
    batches=list(islice(sampler,a.warmup+a.steps*a.repeats+5*a.workers))
    loader=torch.utils.data.DataLoader(dataset,batch_sampler=batches,num_workers=a.workers,
        pin_memory=True,persistent_workers=False,prefetch_factor=4,multiprocessing_context='spawn')
    iterator=iter(loader)
    last=None
    def step():
        nonlocal last
        start=time.perf_counter();batch=next(iterator);wait=time.perf_counter()-start
        opt.zero_grad(set_to_none=True)
        x=batch['raw'].cuda(non_blocking=True).float().div(255).mul(2).sub(1)
        y=batch['labels'].cuda(non_blocking=True)
        loss=jit_loss(ddp,x,y)[0];loss.backward();opt.step()
        with torch.no_grad():torch._foreach_lerp_(ema,params,1-cfg['ema'])
        last=loss.detach()
        return wait*1000
    print('WARMUP',rank,flush=True)
    for _ in range(a.warmup):step()
    torch.cuda.synchronize()
    assert torch.isfinite(last)
    torch.cuda.reset_peak_memory_stats()
    host=HostMemory();host.start();rows=[]
    for repeat in range(a.repeats):
        if world>1:dist.barrier()
        torch.cuda.synchronize();start=time.perf_counter();waits=[]
        for _ in range(a.steps):waits.append(step())
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        maximum=torch.tensor(elapsed,device='cuda',dtype=torch.float64)
        if world>1:dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
        assert torch.isfinite(last)
        rows.append(dict(wall_seconds=maximum.item(),images_s=world*a.batch*a.steps/maximum.item(),
            mean_step_ms=maximum.item()*1000/a.steps,loader_wait_mean_ms=statistics.mean(waits),
            loader_wait_p90_ms=sorted(waits)[int(.9*len(waits))],loader_wait_samples_ms=waits))
        print('REPEAT',rank,repeat,rows[-1]['mean_step_ms'],flush=True)
    result=dict(args={**vars(a),'output':str(a.output)},recipe=cfg,rank=rank,world=world,rows=rows,
        memory=dict(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,**host.finish()),
        scope='real ImageFolder crop/flip + pinned H2D + official loss/backward + AdamW default foreach + FP32 foreach EMA + normal FP32 DDP',
        data_root=root,checkpoint='none: random initialization, no checkpoints saved',
        compile='per-block max-autotune-no-cudagraphs, optimize_ddp=False',
        communication='FP32, bucket_cap_mb=128',torch=torch.__version__,
        python=sys.version,python_executable=sys.executable,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
    if hasattr(torch.cuda.memory,'host_memory_stats'):result['pinned_allocator']=torch.cuda.memory.host_memory_stats()
    for _ in iterator:
        pass
    if world>1:
        rows=[None]*world;dist.all_gather_object(rows,result)
    else:rows=[result]
    if rank==0:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2)+'\n')
        print('COMPLETE',a.output,flush=True)
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
