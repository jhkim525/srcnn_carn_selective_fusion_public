"""Retrospective association analysis for the archived final 60 DIV2K images.
No checkpoint, GPU or HR images needed. Requires numpy, scipy, pillow, torch, matplotlib.
Usage: python Analyze_Sobel_Error_Association.py Adaptive-SRCNN-CARN.zip /path/to/DIV2K_valid_LR_bicubic/X4 --out sobel_analysis
The second argument may also be the official LR X4 zip file. Input PNG bytes must
match the hashes in the frozen final split. Results are descriptive, not a new
held-out test of a rule. Positive error difference favors CARN.
"""
import argparse, csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
from PIL import Image
import torch
import torch.nn.functional as F


def pick(names, suffix):
    suffix = suffix.lstrip('/')
    matches = [
        name for name in names
        if not name.startswith('__MACOSX/') and '/._' not in name
        and (name == suffix or name.endswith('/' + suffix))
    ]
    if len(matches) != 1:
        raise ValueError(f'Expected one member ending {suffix}; got {matches}')
    return matches[0]


def gradient(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode != 'RGB':
            raise ValueError(f'Expected RGB PNG, got {im.mode}')
        a = np.array(im, dtype=np.float32)/255
    t = torch.from_numpy(a).permute(2,0,1).unsqueeze(0)
    y = (16+65.481*t[:,0:1]+128.553*t[:,1:2]+24.966*t[:,2:3])/255
    k = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32).view(1,1,3,3)/8
    z = F.pad(y,(1,1,1,1),mode='reflect')
    return torch.sqrt(F.conv2d(z,k).square()+F.conv2d(z,k.transpose(-1,-2)).square())[0,0]


def read_lr(root, ident, archive=None):
    name = f'{ident}x4.png'
    if archive is not None:
        return archive.read(pick(archive.namelist(), '/'+name))
    candidates = list(root.rglob(name))
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one {name} in {root}, got {len(candidates)}')
    return candidates[0].read_bytes()


def correlations(a):
    g, d, rel = a[:,0], a[:,1], a[:,2]
    out = {}
    for name, y in [('mse_difference', d), ('normalized_sse_difference', rel)]:
        out[name] = [float(pearsonr(g,y).statistic),float(spearmanr(g,y).statistic)]
    return out


def analyze(rows, out, n_boot):
    # Grouped by image, because patches within an image are dependent.
    groups = {}
    for row in rows:
        groups.setdefault(row['image_id'],[]).append(row)
    blocks = [np.array([[r['sobel'],r['mse_difference'],r['normalized_sse_difference']] for r in g]) for g in groups.values()]
    a = np.concatenate(blocks)
    point = correlations(a)
    rng = np.random.default_rng(20261201)
    b = {k:[] for k in point}
    for _ in range(n_boot):
        sample = np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        for k,v in correlations(sample).items(): b[k].append(v)
    summary = {'scope':'Retrospective descriptive final-set analysis; no new rule fitting or confirmatory test', 'images':len(blocks),'patches':len(rows),'bootstrap_image_draws':n_boot,'bootstrap_seed':20261201,'correlations':{}}
    for k,v in point.items():
        summary['correlations'][k] = {'pearson':v[0], 'spearman':v[1], 'pearson_95ci':np.percentile(np.array(b[k])[:,0],[2.5,97.5]).tolist(), 'spearman_95ci':np.percentile(np.array(b[k])[:,1],[2.5,97.5]).tolist()}
    # Equal-frequency bins; repeated thresholds may collapse bins. No threshold is fitted.
    g = np.array([r['sobel'] for r in rows]); edges = np.unique(np.quantile(g,np.arange(1,10)/10)); bins = np.searchsorted(edges,g,side='left')
    binrows=[]
    for k in range(len(edges)+1):
        members=[r for r,j in zip(rows,bins) if j==k]
        if not members: continue
        e=np.array([r['srcnn_sse']-r['carn_sse'] for r in members]); gs=[r['sobel'] for r in members]
        binrows.append({'bin':k+1,'n':len(e),'sobel_min':min(gs),'sobel_max':max(gs),'srcnn_win_fraction':float(np.mean(e<0)), 'median_mse_difference':float(np.median([r['mse_difference'] for r in members])), 'potential_pooled_sse_saving':float(np.maximum(-e,0).sum()), 'potential_pooled_sse_penalty':float(np.maximum(e,0).sum())})
    summary['feature_bins']=binrows
    # No hypothesis-test p-values at patch level: within-image dependence.
    # The following optional plots describe the full patch distribution and bins.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.4)); ax.scatter(a[:,0],a[:,2],s=5,alpha=.18);ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='Mean LR Sobel gradient magnitude',ylabel='Normalized SSE difference (positive: CARN better)');fig.tight_layout();fig.savefig(out/'sobel_relative_error.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.4)); ax.bar([r['bin'] for r in binrows],[100*r['srcnn_win_fraction'] for r in binrows]);ax.set(xlabel='Sobel quantile bin (low to high)',ylabel='SRCNN-winning patches (%)');fig.tight_layout();fig.savefig(out/'sobel_bin_win_rate.png',dpi=200);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    for file,records in [('patches.csv',rows),('feature_bins.csv',binrows)]:
        with (out/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps(summary['correlations'],indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('evidence_zip',type=Path);p.add_argument('lr_path',type=Path);p.add_argument('--out',type=Path,default=Path('sobel_analysis'));p.add_argument('--bootstrap',type=int,default=2000);args=p.parse_args()
    if args.bootstrap<1: p.error('--bootstrap must be positive')
    torch.set_num_threads(1)
    lrzip=zipfile.ZipFile(args.lr_path) if args.lr_path.is_file() else None
    rows=[]
    try:
        with zipfile.ZipFile(args.evidence_zip) as z:
            names=z.namelist(); split=json.loads(z.read(pick(names,'/data/final_split_stability_v1.json')))
            expected=[f'{i:04d}' for i in range(841,901)]
            assert [e['image_id'] for e in split['images']]==expected
            for e in split['images']:
                ident=e['image_id'];raw=read_lr(args.lr_path,ident,lrzip)
                if hashlib.sha256(raw).hexdigest()!=e['lr_sha256']:
                    raise ValueError(f'{ident}: input hash mismatch; use exact original LR PNG')
                grad=gradient(raw); assert list(grad.shape[::-1])==e['lr_size_wh']
                rec=json.loads(z.read(pick(names,f'/final_stability_v1/border_006/{ident}.json')))
                assert rec['image_id']==ident and rec['border_hr']==6 and rec['provenance']['config_sha256']==split['config_sha256']
                assert sum(p['valid_pixels'] for p in rec['patches'])==rec['valid_pixels']
                for patch in rec['patches']:
                    y,x,y1,x1=patch['lr_box']; n=patch['valid_pixels'];s=patch['srcnn_sse'];c=patch['carn_sse']; assert 0<=y<y1<=grad.shape[0] and 0<=x<x1<=grad.shape[1] and n>0
                    rows.append({'image_id':ident,'y':y,'x':x,'y1':y1,'x1':x1,'valid_pixels':n,'sobel':float(grad[y:y1,x:x1].mean()),'srcnn_sse':s,'carn_sse':c,'mse_difference':(s-c)/n,'normalized_sse_difference':(s-c)/(s+c) if s+c>0 else 0.0})
    finally:
        if lrzip: lrzip.close()
    assert len(rows)==10736 and sum(r['mse_difference']<0 for r in rows)==611
    args.out.mkdir(parents=True,exist_ok=True);analyze(rows,args.out,args.bootstrap)

if __name__=='__main__': main()
