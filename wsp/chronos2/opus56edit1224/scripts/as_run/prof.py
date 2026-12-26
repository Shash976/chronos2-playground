import sys; sys.path.insert(0,'/tmp/claude-1000/s/441771237188/scratchpad')
from lib import *
torch.set_float32_matmul_precision('high'); m=base_model(); print('attention',m.config._attn_implementation); B=load('val'); T=load('train_1')[:12]; tok=sum(b['x'].numel()/16 for b in B)
import contextlib
for name,ctx in(('fp32',contextlib.nullcontext()),('fp16',torch.autocast('cuda',torch.float16)),('bf16',torch.autocast('cuda',torch.bfloat16))):
    torch.cuda.synchronize(); t=time.time()
    with torch.no_grad(),ctx:
        e=[]
        for b in B[::2]: 
            o=out(m,b)[0].float(); t0=b['t'].cuda().float(); e.append(((o-t0).abs().mean((1,2,3))/(t0[:,:,18]-t0[:,:,2]).mean((1,2)).clamp_min(1e-3)).cpu())
    torch.cuda.synchronize(); print(name,'val half: %.1fs'%(time.time()-t),'noise mean %.5f max %.4f'%(torch.cat(e).mean(),torch.cat(e).max()),flush=True)
ls=linears(m)
for l in ls.values(): l.weight.requires_grad_(True)
for name,ctx in(('fp32',contextlib.nullcontext()),('fp16',torch.autocast('cuda',torch.float16))):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t=time.time()
    for b in T[:6]:
        with ctx: o=out(m,b)[0]
        ((o.float()-b['t'].cuda().float()*1.01).abs().mean()*64).backward()
        for l in ls.values(): l.weight.grad=None
    torch.cuda.synchronize(); print(name,'training step %.2fs'%((time.time()-t)/6),'peak GB %.2f'%(torch.cuda.max_memory_allocated()/1e9),'tokens',[len(b['x'])*(math.ceil(b['x'].shape[1]/16)+1+b['n']) for b in T[:6]],flush=True)
