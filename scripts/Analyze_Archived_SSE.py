"""CPU-only retrospective analysis from archived per-patch sufficient statistics.
Usage: python Analyze_Archived_SSE.py Adaptive-SRCNN-CARN.zip output.json
No model inference, image downloads, or rule fitting on the final set.
"""
import json, zipfile, sys, re
from collections import defaultdict
import numpy as np

def opt(a):
    s,c,k=a.T; d=s+c-2*k
    w=np.clip(np.divide(c-k,d,out=np.zeros_like(c),where=d>0),0,1)
    e=w*w*s+(1-w)**2*c+2*w*(1-w)*k
    return w,e

def metrics(rows):
    x=np.asarray(rows); rng=np.random.default_rng(20261123)
    b=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),median=float(np.median(x)),ci=np.quantile(b,[.025,.975]).tolist(),positive=int((x>1e-10).sum()),at_target=int((x>=.05).sum()),trim_top2=float(np.sort(x)[:-2].mean()),maximum=float(x.max()))

def analyze(z,border):
    paths=sorted(p for p in z.namelist() if re.search(r'/border_'+border+r'/\d{4}\.json$',p) and not p.startswith('__MACOSX'))
    assert len(paths)==60, len(paths)
    data=[]; patchwin=[]; weights=[]; ratios=[]; maxdiff=0; maxpsnr=0; maxfixed=0; neg=0
    for p in paths:
        r=json.loads(z.read(p)); patches=r['patches']; a=np.array([[q['srcnn_sse'],q['carn_sse'],q['error_cross_sum']] for q in patches]); s,c,k=a.T
        n=r['valid_pixels']; assert sum(q['valid_pixels'] for q in patches)==n
        assert np.allclose(a[:,:2].sum(axis=0),[r['sse']['srcnn'],r['sse']['carn']],rtol=1e-10,atol=1e-10)
        assert np.all(k*k<=s*c+1e-9)
        neg+=int((k<0).sum()); w,e=opt(a); weights.extend(w.tolist()); patchwin.extend((s<c).tolist()); ratios.extend(((c[s<c]-s[s<c])/c[s<c]).tolist())
        base=c.sum(); gain=lambda E:float(10*np.log10(base/E))
        binary=np.minimum(s,c).sum(); fixed=(.03**2*s+.97**2*c+2*.03*.97*k).sum()
        maxdiff=max(maxdiff,abs(binary-r['sse']['patch_oracle']));maxfixed=max(maxfixed,abs(fixed-r['sse']['fixed_blend']))
        maxpsnr=max(maxpsnr,max(abs(10*np.log10(n/v)-r['psnr_db'][name]) for name,v in r['sse'].items()))
        row={'image':r['image_id'],'fixed':gain(fixed),'binary32':gain(binary),'convex32':gain(e.sum()),'image_binary':gain(min(s.sum(),c.sum())),'image_convex':gain(opt(a.sum(axis=0,keepdims=True))[1].sum())}
        for size in [64,128]:
            groups=defaultdict(lambda:np.zeros(3))
            for q,v in zip(patches,a):
                y,x,*_=q['lr_box']; groups[(y//size,x//size)]+=v
            g=np.array(list(groups.values()));row[f'binary{size}']=gain(np.minimum(g[:,0],g[:,1]).sum());row[f'convex{size}']=gain(opt(g)[1].sum())
        data.append(row)
    keys=list(data[0])[1:]; w=np.array(weights); pw=np.array(patchwin)
    return {'metrics':{key:metrics([r[key] for r in data]) for key in keys},'rows':data,'patch_count':len(w),'srcnn_wins':int(pw.sum()),'interior':int(((w>0)&(w<1)).sum()),'interior_non_srcnn_wins':int(((w>0)&(w<1)&~pw).sum()),'zero':int((w==0).sum()),'one':int((w==1).sum()),'negative_K':neg,'winning_relative_reduction_quartiles':np.quantile(ratios,[.25,.5,.75]).tolist(),'max_binary_sse_discrepancy':maxdiff,'max_fixed_sse_discrepancy':maxfixed,'max_psnr_discrepancy':maxpsnr}
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as z: out={b:analyze(z,b) for b in ['006','096']}
    with open(sys.argv[2],'w') as f:json.dump(out,f,indent=2)
    for b,v in out.items():
        print(b, {k:round(x['mean'],6) for k,x in v['metrics'].items()}, {k:v[k] for k in ['max_binary_sse_discrepancy','max_fixed_sse_discrepancy','max_psnr_discrepancy']})
