"""Final-reader native equations, including outer-compiled near antipodes."""
import pytest
import torch
import torch.nn.functional as F

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def reference(x,gain,down,up,mult=2.,eps=1e-6):
    branches=x.unflatten(-1,gain.shape)
    n=branches*torch.rsqrt(branches.square().mean(-1,keepdim=True)+eps)
    n=n*gain
    hidden=F.silu(F.linear(n.flatten(-2),down)/2)
    gate=(mult*F.linear(hidden,up).sigmoid()).unflatten(-1,gain.shape)
    mixed=(n*gate).mean(-2)
    baseline=n.mean(-2)
    ref_rms=baseline.square().mean(-1,True).clamp_min(eps**2).sqrt()
    rms=mixed.square().mean(-1,True).clamp_min(eps**2).sqrt()
    return mixed*(ref_rms/rms.clamp_min(eps))


def make_args(b,t,d,r,case='random'):
    torch.manual_seed(712)
    x=torch.randn(b,t,2,d,device='cuda')
    if case=='zero':x.zero_()
    elif case=='tiny':x*=1e-10
    elif 'antipodal' in case:
        x[...,1,:]=-x[...,0,:]
        if case!='antipodal':
            noise=1e-5 if case.endswith('unclamped') else 1e-6
            x[...,1,:]+=noise*torch.randn_like(x[...,1,:])
    gain=1+torch.randn(2,d,device='cuda')*.1
    if 'antipodal' in case:gain[1]=gain[0]
    down=torch.empty(r,2*d,device='cuda');up=torch.empty(2*d,r,device='cuda')
    for w in (down,up):torch.nn.init.xavier_uniform_(w)
    return [z.requires_grad_() for z in (x.flatten(-2),gain,down,up)]


def errors(a,b):
    a,b=a.detach().float(),b.detach().float();diff=a-b
    return dict(relative_l2=float(diff.norm()/b.norm().clamp_min(1e-8)),
        max_abs=float(diff.abs().max()),scaled_max=float(diff.abs().max()/b.abs().max().clamp_min(1e-8)))


def check(shape,amp,case,compiled,record_property,noncontiguous=False):
    from lakonlab.ops.e8_final_reader_v3 import final_read
    torch.backends.cuda.matmul.allow_tf32=False
    xs=make_args(*shape,case)
    if noncontiguous:
        xs=[z.detach().transpose(-1,-2).contiguous().transpose(-1,-2).requires_grad_() for z in xs]
    rs=[z.detach().clone().requires_grad_() for z in xs]
    if compiled:torch._dynamo.reset()
    fn=torch.compile(final_read,fullgraph=True) if compiled else final_read
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
        y=fn(*xs);want=reference(*rs)
    g=torch.randn_like(y)
    gg=torch.autograd.grad(y,xs,g);wg=torch.autograd.grad(want,rs,g)
    result={}
    for name,a,b in zip(('output','dx','dgain','ddown','dup'),(y,*gg),(want,*wg)):
        assert torch.isfinite(a).all(),name
        err=errors(a,b);result[name]=err
        limit=.002 if amp else (1e-5 if name=='output' else 3e-5)
        assert err['relative_l2']<limit,(name,err)
    assert y.dtype==torch.float32
    record_property('errors',result)


@pytest.mark.parametrize('shape',[(2,17,32,4),(2,257,768,24)])
@pytest.mark.parametrize('amp',[False,True])
@pytest.mark.parametrize('case',['random','zero','tiny','antipodal','near_antipodal','near_antipodal_unclamped'])
@pytest.mark.parametrize('compiled',[False,True])
def test_oracle(shape,amp,case,compiled,record_property):check(shape,amp,case,compiled,record_property)


@pytest.mark.parametrize('tokens',[256,288])
@pytest.mark.parametrize('amp',[False,True])
@pytest.mark.parametrize('compiled',[False,True])
def test_real_shapes(tokens,amp,compiled,record_property):check((128,tokens,768,24),amp,'random',compiled,record_property)


@pytest.mark.parametrize('amp',[False,True])
@pytest.mark.parametrize('compiled',[False,True])
def test_noncontiguous(amp,compiled,record_property):check((2,17,768,24),amp,'random',compiled,record_property,True)


def test_native_stats_bitwise_under_compile():
    from lakonlab.ops.e8_final_reader_v3 import _forward
    torch._dynamo.reset()
    xs=make_args(2,288,768,24,'near_antipodal_unclamped')
    fn=torch.compile(_forward,fullgraph=True)
    cached=fn(*xs,2.,1e-6,True)
    branches=xs[0].unflatten(-1,(2,768))
    inv=torch.rsqrt(branches.square().mean(-1,True)+1e-6)
    assert torch.equal(cached[1],inv.flatten())
    assert torch.equal(cached[2],(branches*inv*xs[1]).flatten(-2).bfloat16())
