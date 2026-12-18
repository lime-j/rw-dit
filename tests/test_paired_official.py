"""Independent upstream parity, E8 readout gradients and exact-state recovery."""
import copy
import os
os.environ.setdefault('TORCHDYNAMO_DISABLE','1')
import pytest
import torch
from paired_official.models import build_model,E8Adapter
from paired_official.upstream import jit_modules,repa_module
from paired_official.losses import jit_loss,repa_loss
from paired_official.recipes import recipe
from paired_official.state import save,restore,make_ema,update_ema,rng_state
from latent_official.state import restore_rng
from latent_official.data import ResumeBatchSampler

torch.set_num_threads(2)
gpu=pytest.mark.skipif(not torch.cuda.is_available(),reason='Upstream JiT creates CUDA RoPE tables')

@pytest.fixture(autouse=True)
def eager_oracle(monkeypatch):
    monkeypatch.setenv('TORCHDYNAMO_DISABLE','1')
    monkeypatch.setattr(torch._dynamo.config,'disable',True)

def nonzero(model,family):
    net=model.net if family=='jit' else model
    base=getattr(net,'backbone',net)
    blocks=net.blocks
    with torch.no_grad():
        base.final_layer.linear.weight.normal_(std=.01)
        for b in blocks:
            b=getattr(b,'block',b)
            b.adaLN_modulation[-1].weight.normal_(std=.01)

def gradients_equal(a,b,rtol=1e-5,atol=1e-6):
    for (n,p),(m,q) in zip(a.named_parameters(),b.named_parameters()):
        assert n==m
        if p.requires_grad:
            assert p.grad is not None and q.grad is not None,n
            torch.testing.assert_close(p.grad,q.grad,rtol=rtol,atol=atol,msg=n)

@gpu
def test_jit_official_loss_gradients_and_rng():
    m=build_model('jit','baseline',tiny=True).cuda();nonzero(m,'jit');ref=copy.deepcopy(m)
    x=torch.randn(2,3,16,16,device='cuda');y=torch.tensor([2,3],device='cuda');state=rng_state()
    loss,*_=jit_loss(m,x,y);after=rng_state();restore_rng(state)
    with torch.autocast('cuda',dtype=torch.bfloat16):expected=jit_modules()[1].Denoiser.forward(ref,x,y)
    torch.testing.assert_close(loss,expected,rtol=0,atol=0)
    assert torch.equal(after['cuda'],rng_state()['cuda'])
    loss.backward();expected.backward();gradients_equal(m,ref,rtol=0,atol=0)

@gpu
def test_repa_official_loss_gradients_and_rng():
    m=build_model('repa','baseline',tiny=True).cuda();nonzero(m,'repa');ref=copy.deepcopy(m)
    x=torch.randn(2,4,8,8,device='cuda');y=torch.tensor([2,3],device='cuda');z=torch.randn(2,16,768,device='cuda')
    state=rng_state();loss,*_=repa_loss(m,x,y,z);after=rng_state();restore_rng(state)
    def forward(x,t,**kw):
        with torch.autocast('cuda',dtype=torch.float16):out,zs=ref(x,t,**kw)
        return out.float(),[v.float() for v in zs]
    a,b=repa_module('loss').SILoss()(forward,x,{'y':y},[z]);expected=a.mean()+.5*b
    torch.testing.assert_close(loss,expected,rtol=0,atol=0)
    assert torch.equal(after['cuda'],rng_state()['cuda'])
    loss.backward();expected.backward();gradients_equal(m,ref,rtol=0,atol=0)

@gpu
@pytest.mark.parametrize('family',['jit','repa'])
def test_e8_all_gradients_and_time_only(family):
    m=build_model(family,'e8',tiny=True).cuda();nonzero(m,family)
    net=m.net if family=='jit' else m
    captures=[]
    for block in net.blocks:
        for reader in block.readers:
            reader.update_geometry.register_forward_pre_hook(lambda mod,args:captures.append(args[2]))
    x=torch.randn(2,3,16,16,device='cuda') if family=='jit' else torch.randn(2,4,8,8,device='cuda')
    t=torch.tensor([.2,.8],device='cuda');y=torch.tensor([2,3],device='cuda')
    out=m(x,y,t=t) if family=='jit' else m(x,t,y)
    loss=out.square().mean() if family=='jit' else out[0].square().mean()+out[1][0].square().mean()
    loss.backward()
    for n,p in m.named_parameters():
        if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),n
    expected=net.backbone.t_embedder(t)
    for value in captures:torch.testing.assert_close(value,expected)
    assert any(block.readers[0].update_geometry.control.grad.abs().sum()>0 for block in net.blocks)

def test_repa_branch_readout_independent_gradient():
    a=torch.randn(2,16,12,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    x=torch.cat([a,b],-1);out=E8Adapter.repa_readout(x)
    torch.testing.assert_close(out,(a+b)/2)
    out.square().sum().backward()
    torch.testing.assert_close(a.grad,out.detach());torch.testing.assert_close(b.grad,out.detach())

@gpu
@pytest.mark.parametrize('family',['jit','repa'])
def test_pair_initialization_preserves_backbone_and_rng(family):
    before=torch.get_rng_state();base=build_model(family,'baseline',tiny=True);e8=build_model(family,'e8',tiny=True)
    assert torch.equal(before,torch.get_rng_state())
    b=base.net if family=='jit' else base;e=e8.net if family=='jit' else e8
    for key,value in e.backbone.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
    for index,block in enumerate(e.blocks):
        for key,value in block.block.state_dict().items():torch.testing.assert_close(value,b.blocks[index].state_dict()[key],rtol=0,atol=0)

@gpu
def test_full_state_next_step_resume(tmp_path):
    cfg=recipe('repa','e8');m=build_model('repa','e8',tiny=True).cuda();nonzero(m,'repa')
    ema=make_ema(m);opt=torch.optim.AdamW(m.parameters(),lr=1e-4);scale=torch.amp.GradScaler('cuda',init_scale=128)
    x=torch.randn(2,4,8,8,device='cuda');y=torch.tensor([2,3],device='cuda');z=torch.randn(2,16,768,device='cuda')
    def step(model,em,opt,sc):
        opt.zero_grad(set_to_none=True);loss,*_=repa_loss(model,x,y,z);sc.scale(loss).backward();sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);sc.step(opt);sc.update();update_ema(em,model);return loss.detach()
    step(m,ema,opt,scale);contract={'recipe':cfg};path=tmp_path/'1.pt'
    save(path,m,ema,opt,scale,step=1,data_state={'epoch':0,'cursor':1},contract=contract,rank_rng=[rng_state()])
    expected=step(m,ema,opt,scale)
    b=build_model('repa','e8',tiny=True).cuda();be=make_ema(b);bo=torch.optim.AdamW(b.parameters());bs=torch.amp.GradScaler('cuda')
    n,pos=restore(path,b,be,bo,bs,contract=contract)
    assert n==1 and pos=={'epoch':0,'cursor':1}
    actual=step(b,be,bo,bs);torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for k,v in m.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    for k,v in ema.state_dict().items():torch.testing.assert_close(v,be.state_dict()[k],rtol=0,atol=0)
    assert bs.state_dict()==scale.state_dict()
    with pytest.raises(ValueError):restore(path,b,be,bo,bs,contract={'recipe':recipe('repa','baseline')})

def test_epoch_batch_and_recipe_contracts():
    for family,batch in [('jit',32),('repa',8)]:
        c=recipe(family,'e8');s=ResumeBatchSampler(1281167,batch,rank=0,world=32)
        assert s.batch_count==c['steps_per_epoch']
        assert c['epochs']*s.batch_count==c['max_steps']
        assert batch*32==c['global_batch']
        assert c['gradient_checkpointing'] is False and c['communication_dtype']=='float32'
    assert recipe('jit','e8')['in_context_start']==10
    assert recipe('jit','e8')['t_eps']==.05
    assert recipe('repa','baseline')['vae']=='stabilityai/sd-vae-ft-mse'
    assert not recipe('repa','baseline')['flip']
