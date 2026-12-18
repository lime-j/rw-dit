"""Independent eager oracle for reader/modulation/autocast boundary fusion."""
import pytest
import torch
from test_e8_reader import reference_read_control
from lakonlab.ops.e8_modulated_reader import e8_modulated_read_control

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

@pytest.mark.parametrize('width,rank,tokens',[(32,4,1),(127,13,17),(768,24,257)])
@pytest.mark.parametrize('case',['random','zero','tiny','near_antipodal','saturated'])
@pytest.mark.parametrize('amp',[False,True])
def test_modulated_reader(width,rank,tokens,case,amp):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(917)
    dtype=torch.bfloat16 if amp else torch.float32
    x=torch.randn(2,tokens,2,width,device='cuda')
    gain=1+.1*torch.randn(2,width,device='cuda')
    if case=='zero': x.zero_()
    elif case=='tiny': x.mul_(1e-10)
    elif case=='near_antipodal':
        x[:,:,1]=-x[:,:,0]+1e-5*torch.randn_like(x[:,:,0])
        gain[1]=gain[0]
    args=[x.flatten(-2).requires_grad_(),gain.requires_grad_(),
          torch.empty(rank,2*width,device='cuda',requires_grad=True),
          torch.empty(2*width,rank,device='cuda',requires_grad=True),
          torch.empty(2,2*width,device='cuda',requires_grad=True),
          torch.randn(2,width,device='cuda',dtype=dtype,requires_grad=True),
          torch.randn(2,width,device='cuda',dtype=dtype,requires_grad=True)]
    for a in args[2:5]: torch.nn.init.xavier_uniform_(a)
    if case=='saturated':
        with torch.no_grad(): args[3].mul_(32)
    refs=[a.detach().clone().requires_grad_() for a in args]
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
        got=e8_modulated_read_control(*args)
        read,control=reference_read_control(*refs[:5],mult=2.)
        want=((read*(1+refs[5][:,None])+refs[6][:,None]).to(dtype),control)
    grad=[torch.randn_like(y) for y in want]
    gg=torch.autograd.grad(got,args,grad)
    wg=torch.autograd.grad(want,refs,grad)
    for name,a,b in zip(['output','control','dx','dgain','ddown','dup','dwrite','dscale','dshift'],[*got,*gg],[*want,*wg]):
        err=((a-b).float().norm()/b.float().norm().clamp_min(1e-8)).item()
        assert torch.isfinite(a).all(),name
        assert err < (.002 if amp else 3e-5),(name,err)

@pytest.mark.parametrize('tokens',[256,288])
@pytest.mark.parametrize('batch',[32,128])
def test_actual_projection_fusion(tokens,batch):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(923)
    b,d,r=batch,768,24
    args=[torch.randn(b,tokens,2*d,device='cuda',requires_grad=True),
          torch.ones(2,d,device='cuda',requires_grad=True),
          torch.empty(r,2*d,device='cuda',requires_grad=True),
          torch.empty(2*d,r,device='cuda',requires_grad=True),
          torch.empty(2,2*d,device='cuda',requires_grad=True),
          torch.randn(b,d,device='cuda',dtype=torch.bfloat16,requires_grad=True),
          torch.randn(b,d,device='cuda',dtype=torch.bfloat16,requires_grad=True)]
    for a in args[2:5]: torch.nn.init.xavier_uniform_(a)
    refs=[a.detach().clone().requires_grad_() for a in args]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        got=e8_modulated_read_control(*args,projection=True)
        read,control=reference_read_control(*refs[:5],mult=2.)
        want=((read*(1+refs[5][:,None])+refs[6][:,None]).to(torch.bfloat16),control)
    grad=[torch.randn_like(y) for y in want]
    gg=torch.autograd.grad(got,args,grad)
    wg=torch.autograd.grad(want,refs,grad)
    for name,a,b in zip(['output','control','dx','dgain','ddown','dup','dwrite','dscale','dshift'],[*got,*gg],[*want,*wg]):
        err=((a-b).float().norm()/b.float().norm().clamp_min(1e-8)).item()
        assert torch.isfinite(a).all(),name
        assert err < .002,(name,err)

@pytest.mark.parametrize('tokens',[256,288])
def test_carrier_identity_gradient_fusion(tokens):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(928)
    b,d,r=32,768,24
    args=[torch.randn(b,tokens,2*d,device='cuda',requires_grad=True),
          torch.ones(2,d,device='cuda',requires_grad=True),
          torch.empty(r,2*d,device='cuda',requires_grad=True),
          torch.empty(2*d,r,device='cuda',requires_grad=True),
          torch.empty(2,2*d,device='cuda',requires_grad=True),
          torch.randn(b,d,device='cuda',dtype=torch.bfloat16,requires_grad=True),
          torch.randn(b,d,device='cuda',dtype=torch.bfloat16,requires_grad=True)]
    for a in args[2:5]:torch.nn.init.xavier_uniform_(a)
    refs=[a.detach().clone().requires_grad_() for a in args]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        got=e8_modulated_read_control(*args,projection=True,carry=True)
        read,control=reference_read_control(*refs[:5],mult=2.)
        want=((read*(1+refs[5][:,None])+refs[6][:,None]).to(torch.bfloat16),control,refs[0])
    assert got[2].data_ptr()==args[0].data_ptr()
    grad=[torch.randn_like(y) for y in want]
    gg=torch.autograd.grad(got,args,grad)
    wg=torch.autograd.grad(want,refs,grad)
    for name,a,b in zip(['output','control','carrier','dx','dgain','ddown','dup','dwrite','dscale','dshift'],[*got,*gg],[*want,*wg]):
        err=((a-b).float().norm()/b.float().norm().clamp_min(1e-8)).item()
        assert torch.isfinite(a).all(),name
        assert err < .002,(name,err)
