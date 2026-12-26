import sys,json,collections
sys.path.insert(0,'/home/x-sgoel6/ba/tsfm-quantization/playground')
import torch, play
m=play.Model(False,8); net=m.pipe.model
print(type(m.pipe).__name__,type(net).__name__)
print(net)
c=net.config
print(json.dumps({k:v for k,v in c.to_dict().items() if k in('d_model','d_ff','d_kv','num_layers','num_heads','dropout_rate','feed_forward_proj','dense_act_fn','reg_token_id','vocab_size','chronos_config','rope_theta','layer_norm_epsilon','is_gated_act','use_reg_token')},indent=1,default=str))
files=set(json.loads((play.HERE/'weights/gptq/manifest.json').read_text())['files'])
print('linear layers',len(m.layers),'same set as gptq files',set(m.layers)==files)
tot=0;q=0;other=[]
for n,p in net.named_parameters():
    tot+=p.numel()
    if n.endswith('.weight') and n[:-7] in files: q+=p.numel()
    else: other.append((n,tuple(p.shape),p.numel()))
print('params',tot,'quantized',q,'left at full precision',tot-q)
g=collections.Counter()
for n,s,k in other:
    t=n.split('.'); key='.'.join('N' if x.isdigit() and t[i-1]=='block' else x for i,x in enumerate(t)); g[(key,s)]+=k
for k,v in g.items(): print('  ',k,v)
print('biased linears',[n for n,l in m.layers.items() if l.bias is not None])
print('buffers',[(n,tuple(b.shape)) for n,b in net.named_buffers()][:6])
print('original dtype on load',{str(p.dtype) for p in net.parameters()})
