import json,numpy as np,collections,csv
d='weights/gptq/'
J=json.load(open(d+'manifest.json')); L=J['meta']['layers']
print("unexercised inputs vs all-zero input columns in the stored weights")
T=0
for k,v in L.items():
    a=np.load(d+k+'__b4.npy'); z=int((np.abs(a).max(0)==0).sum()); u=v['4']['unexercised_inputs']; T+=u
    if u or z: print(f"  {k:<44} inputs {a.shape[1]:<5} unexercised {u:<5} zero columns {z}")
print('total',T)
print("\nscale precision")
fr={}
for k in L:
    a=np.load(d+k+'__b4.npy'); c=a.shape[1]; g=128 if c%128==0 else c
    mx=np.abs(a.reshape(-1,g)).max(1); s=mx/np.float32(7)
    fr[k]=np.mean(s.astype(np.float16).astype(np.float32)*np.float32(7)==mx)
v=np.array(list(fr.values())); print(' share of groups with max == 7*float16: median %.4f min %.4f'%(np.median(v),v.min())); print(sorted(fr.items(),key=lambda x:x[1])[:5])
print("\nby attention type (sub-layer 0 / 1)")
for s in '01':
    for p in 'qkvo':
        x=[(v['4']['gptq_output_error']/v['4']['rtn_output_error'],v['4']['holdout_gptq_output_error']/v['4']['holdout_rtn_output_error'],v['4']['rtn_output_error']/v['4']['rows']) for k,v in L.items() if f'layer.{s}.self_attention.{p}' in k]
        print(' ',s,p,'fit %.3f holdout %.3f'%tuple(np.median(np.array(x)[:,:2],0)))
print("\nscore change from original, same device")
R={(r['model'],r['dataset'],r['term'],r['device']):r for r in csv.DictReader(open('results/scores.csv')) if r['model']!='gptq-edit'}
for (m,ds,t,dev),r in R.items():
    if m=='original': continue
    o=R[('original',ds,t,dev)]
    print(f"  {m:<6}{ds:<10}{t:<8}{dev:<5} MASE {float(r['MASE'])/float(o['MASE'])-1:+.2%}  WQL {float(r['WQL'])/float(o['WQL'])-1:+.2%}  windows {r['windows']}")
print("\nforecast.csv: mean |difference from original|, relative")
F=collections.defaultdict(list)
for r in csv.DictReader(open('results/forecast.csv')):
    if r['model']!='gptq-edit': F[r['model']].append([float(r[f'q{q/10}']) for q in range(1,10)])
o=np.array(F['original'])
for m in F:
    a=np.array(F[m]); print(f"  {m:<9} median {np.mean(np.abs(a[:,4]-o[:,4])/np.abs(o[:,4])):.2%}  all quantiles {np.mean(np.abs(a-o)/np.abs(o)):.2%}  mean 10-90 width {np.mean(a[:,8]-a[:,0]):.0f}")
