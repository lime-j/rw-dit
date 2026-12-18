"""Independent tangent-writer oracle, including the AdaLN multiply VJP."""
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def reference(h,value,gate,logits,delta):
    u=value*gate[:,None,:]
    state=h.unflatten(-1,(2,u.shape[-1]))
    update=u.unsqueeze(-2)*(2*logits.sigmoid()).unsqueeze(-1)
    vf=update.float()
    radial=state*((state*vf).sum(-1,keepdim=True)/state.square().sum(-1,keepdim=True).clamp_min(1e-12))
    return (state+(vf+delta[:,None,None,:]*(vf-radial)).to(update.dtype)).flatten(-2)


def make_args(b,t,d,dtype,case='random'):
    torch.manual_seed(337)
    h=torch.randn(b,t,2,d,device='cuda')
    value=torch.randn(b,t,d,device='cuda',dtype=dtype)
    gate=torch.randn(b,d,device='cuda',dtype=dtype)
    if case=='zero':h.zero_()
    elif case=='tiny':h*=1e-9
    elif case=='near_antipodal':h[...,1,:]=-h[...,0,:]+1e-5*torch.randn_like(h[...,0,:])
    elif case=='zero_gate':gate.zero_()
    elif case=='zero_value':value.zero_()
    xs=[h.flatten(-2),value,gate,torch.randn(b,t,2,device='cuda',dtype=dtype),
        torch.linspace(-.24,.24,b,device='cuda',dtype=dtype).reshape(b,1)]
    return [x.requires_grad_() for x in xs]


def errors(got,want):
    a,b=got.detach().float(),want.detach().float();diff=a-b
    return float(diff.norm()/b.norm().clamp_min(1e-30)),float(diff.abs().max()/b.abs().max().clamp_min(1e-30))


def compare(xs,row_tile=4,compiled=False,upstream='random'):
    from functools import partial
    from lakonlab.ops.e8_gated_writer_v3 import e8_gated_write
    rs=[x.detach().clone().requires_grad_() for x in xs]
    fn=partial(e8_gated_write,row_tile=row_tile)
    if compiled:fn=torch.compile(fn,fullgraph=True)
    y=fn(*xs);expected=reference(*rs)
    if upstream=='zero':g=torch.zeros_like(y)
    elif upstream=='branch0':
        g=torch.randn_like(y);g[...,y.shape[-1]//2:]=0
    else:g=torch.randn_like(y)
    gg=torch.autograd.grad(y,xs,g);wg=torch.autograd.grad(expected,rs,g)
    bf16=any(x.dtype==torch.bfloat16 for x in xs)
    for name,a,b in zip(('output','dh','dvalue','dgate','dlogits','ddelta'),(y,*gg),(expected,*wg)):
        assert torch.isfinite(a).all(),name
        rel,mx=errors(a,b)
        if bf16:
            assert rel<(1e-5 if name=='output' else .002) and mx<.008,(name,rel,mx)
        else:
            assert rel<2e-6 and mx<2e-6,(name,rel,mx)
    assert y.dtype==torch.float32


@pytest.mark.parametrize('shape',[(1,1,31),(2,17,768),(3,5,769)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('case',['random','zero','tiny','near_antipodal','zero_gate','zero_value'])
def test_oracle(shape,dtype,case):compare(make_args(*shape,dtype,case))


@pytest.mark.parametrize('tokens',[256,288])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('tile',[4,8])
def test_real_shapes(tokens,dtype,tile):compare(make_args(128,tokens,768,dtype),tile)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('upstream',['zero','branch0'])
def test_upstream_gradients(dtype,upstream):compare(make_args(2,17,768,dtype),upstream=upstream)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_compiled(dtype):compare(make_args(2,17,768,dtype),compiled=True)


@pytest.mark.parametrize('index',[1,2,3,4])
def test_mixed_dtype(index):
    xs=make_args(2,17,768,torch.bfloat16)
    xs[index]=xs[index].detach().float().requires_grad_()
    compare(xs)


def test_noncontiguous():
    xs=make_args(2,17,768,torch.bfloat16)
    xs=[x.detach().transpose(-1,-2).contiguous().transpose(-1,-2).requires_grad_() for x in xs]
    compare(xs)


def test_native_gate_round_boundary():
    # With a zero carrier and delta, the writer leaves only BF16 injection
    # and its sigmoid/branch-sum casts. This catches an unrounded gate VJP.
    from lakonlab.ops.e8_gated_writer_v3 import e8_gated_write
    xs=make_args(32,1,768,torch.bfloat16,'zero')
    xs[3].data.zero_();xs[4].data.zero_()
    rs=[x.detach().clone().requires_grad_() for x in xs]
    a=e8_gated_write(*xs);b=reference(*rs);g=torch.randn_like(a)
    ag=torch.autograd.grad(a,xs,g);bg=torch.autograd.grad(b,rs,g)
    assert torch.equal(a,b)
    assert torch.equal(ag[1],bg[1])
    assert torch.equal(ag[2],bg[2])
