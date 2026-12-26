import sys,collections; sys.path.insert(0,'.')
import numpy as np
from safetensors import safe_open
f=safe_open('weights/gptq-packed/model.safetensors','np'); K=list(f.keys())
print('tensors',len(K),collections.Counter((k.split('::')[1] if '::' in k else 'plain',str(f.get_slice(k).get_dtype())) for k in K))
def kind(k):
    if 'patch' in k: return k
    p=k.split('.'); return {'0':'time ','1':'group ','2':'mlp '}[p[4]]+p[-1]
L=[k[:-7] for k in K if k.endswith('::codes')]; H=np.zeros(15,np.int64); by=collections.OrderedDict(); alls=[]; tiny=[]; lowuse=collections.Counter(); G=0; spread=[]
ent=lambda h:-(h[h>0]/h.sum()*np.log2(h[h>0]/h.sum())).sum()
per=[]
for k in L:
    b=f.get_tensor(k+'::codes'); s=f.get_tensor(k+'::scales'); r,c=map(int,f.get_tensor(k+'::shape'))
    u=np.empty(r*c,np.int8); u[0::2]=b&15; u[1::2]=b>>4; u-=7; q=u.reshape(len(s),-1)
    h=np.bincount(u+7,minlength=15); H+=h; z=(q==0).mean(1); G+=len(s)
    dist=np.stack([(q==v).any(1) for v in range(-7,8)],1).sum(1)
    lowuse['groups with >50% zeros']+=int((z>.5).sum()); lowuse['groups with >80% zeros']+=int((z>.8).sum()); lowuse['groups using all 15 levels']+=int((dist==15).sum()); lowuse['groups using <=7 levels']+=int((dist<=7).sum())
    S_=s.reshape(r,-1); dead=(S_.max(1)<1e-4); alls.append(s)
    if S_.shape[1]>1: spread.append(np.median(S_.max(1)/np.maximum(S_.min(1),1e-12)))
    tiny.append((k,int((s<1e-4).sum()),int(dead.sum()),r))
    per.append((k,h[7]/h.sum(),ent(h),np.median(s),s.max(),(z>.8).mean()))
    by.setdefault(kind(k),[]).append(per[-1][1:])
    if k=='encoder.block.0.layer.0.self_attention.q':
        print('example',k,'row 0, first bytes',[f'{x:02x}' for x in b[:6]],'codes',u[:12].tolist(),'scale %.8f'%s[0],'weights',np.round(u[:12]*s[0],5).tolist())
print('codes -7..7 %',np.round(100*H/H.sum(),1).tolist(),'entropy %.2f'%ent(H)); print('groups',G,{a:f'{v} ({v/G:.1%})' for a,v in lowuse.items()})
s=np.concatenate(alls); print('scale percentiles 0,1,25,50,75,99,100',['%.2e'%x for x in np.percentile(s,[0,1,25,50,75,99,100])],'median spread in a row %.2f'%np.median(spread))
print('%-40s zero%%  entropy med.scale max.scale groups>80%%zero'%'kind')
for t,v in by.items(): v=np.array(v); print('%-40s %5.1f %6.2f %9.5f %8.4f %7.1f%%'%(t,100*v[:,0].mean(),v[:,1].mean(),v[:,2].mean(),v[:,3].max(),100*v[:,4].mean()))
print('lowest entropy',[(k,round(e,2),f'{z:.0%} zero') for k,z,e,*_ in sorted(per,key=lambda x:x[2])[:6]])
print('scales < 1e-4: groups, whole rows'); [print('  ',*x) for x in tiny if x[2]]
