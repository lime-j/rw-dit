"""Independent gate/write/read equations and every input/parameter VJP."""
import pytest
import torch
import torch.nn.functional as F

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def make_args(b,t,d,r,dtype,case='random'):
    torch.manual_seed(337)
    h=torch.randn(b,t,2,d,device='cuda')
    value=torch.randn(b,t,d,device='cuda',dtype=dtype)
    gain=1+torch.randn(2,d,device='cuda')*.1
    if case=='zero':h.zero_()
    elif case=='tiny':h*=1e-9
    elif case=='near_antipodal':
        h[...,1,:]=-h[...,0,:]+1e-5*torch.randn_like(h[...,0,:]);value.zero_();gain[1]=gain[0]
    matrices=[torch.empty(r,2*d,device='cuda'),torch.empty(2*d,r,device='cuda'),torch.empty(2,2*d,device='cuda')]
    for w in matrices:torch.nn.init.xavier_uniform_(w)
    xs=[h.flatten(-2),value,torch.randn(b,d,device='cuda',dtype=dtype),
        torch.randn(b,t,2,device='cuda',dtype=dtype),
        torch.linspace(-.24,.24,b,device='cuda',dtype=dtype).reshape(b,1),gain,*matrices,
        torch.randn(b,d,device='cuda',dtype=dtype),torch.randn(b,d,device='cuda',dtype=dtype)]
    return [x.requires_grad_() for x in xs]


def reference(h,value,gate,logits,delta,gain,down,up,write,scale,shift,mult=2.,eps=1e-6):
    u=value*gate[:,None,:]
    state=h.unflatten(-1,(2,u.shape[-1]))
    update=u.unsqueeze(-2)*(2*logits.sigmoid()).unsqueeze(-1)
    vf=update.float()
    radial=state*((state*vf).sum(-1,keepdim=True)/state.square().sum(-1,keepdim=True).clamp_min(1e-12))
    y=state+(vf+delta[:,None,None,:]*(vf-radial)).to(update.dtype)
    n=(y*torch.rsqrt(y.square().mean(-1,keepdim=True)+eps))*gain
    hidden=F.silu(F.linear(n.flatten(-2),down)/2)
    gates=(mult*F.linear(hidden,up).sigmoid()).unflatten(-1,gain.shape)
    mixed=(n*gates).mean(-2);baseline=n.mean(-2)
    mrms=mixed.square().mean(-1,True).clamp_min(eps**2).sqrt()
    brms=baseline.square().mean(-1,True).clamp_min(eps**2).sqrt()
    read=mixed*(brms/mrms.clamp_min(eps))
    control=F.linear(n.flatten(-2),write)/2
    return y.flatten(-2),(read*(1+scale[:,None])+shift[:,None]).to(control.dtype),control


def errors(got,want):
    a,b=got.detach().float(),want.detach().float();diff=a-b
    return float(diff.norm()/b.norm().clamp_min(1e-30)),float(diff.abs().max()/b.abs().max().clamp_min(1e-30))


def check(b,t,d,r,amp,case='random',compiled=False,consumer=None):
    from lakonlab.ops.e8_write_read_gated_v3 import e8_gated_write_modulated_read_joint
    torch.backends.cuda.matmul.allow_tf32=False
    xs=make_args(b,t,d,r,torch.bfloat16 if amp else torch.float32,case)
    rs=[x.detach().clone().requires_grad_() for x in xs]
    fn=e8_gated_write_modulated_read_joint
    if compiled:fn=torch.compile(fn,fullgraph=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
        got=fn(*xs);want=reference(*rs)
    if consumer is not None:got,want=(got[consumer],),(want[consumer],)
    gs=[torch.randn_like(y) for y in got]
    gg=torch.autograd.grad(got,xs,gs,allow_unused=True)
    wg=torch.autograd.grad(want,rs,gs,allow_unused=True)
    for index,(a,b) in enumerate(zip(got,want)):
        assert torch.isfinite(a).all(),index
        rel,_=errors(a,b)
        assert rel<(.002 if amp else 3e-5),('output',index,rel)
    for index,(a,b) in enumerate(zip(gg,wg)):
        a=torch.zeros_like(xs[index]) if a is None else a
        b=torch.zeros_like(rs[index]) if b is None else b
        assert torch.isfinite(a).all(),index
        rel,_=errors(a,b)
        assert rel<(.002 if amp else 3e-5),('grad',index,rel)


@pytest.mark.parametrize('shape',[(2,17,31,4),(2,17,768,24)])
@pytest.mark.parametrize('amp',[False,True])
@pytest.mark.parametrize('case',['random','zero','tiny','near_antipodal'])
def test_independent_oracle(shape,amp,case):check(*shape,amp,case)


@pytest.mark.parametrize('tokens',[256,288])
@pytest.mark.parametrize('amp',[False,True])
def test_actual_shapes(tokens,amp):check(128,tokens,768,24,amp)


@pytest.mark.parametrize('consumer',[0,1,2])
def test_independent_consumers(consumer):check(32,256,768,24,True,consumer=consumer)


@pytest.mark.parametrize('amp',[False,True])
def test_compiled(amp):check(32,256,768,24,amp,compiled=True)
