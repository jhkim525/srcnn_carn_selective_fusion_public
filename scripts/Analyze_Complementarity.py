"""Reproduce the descriptive pixel counts and patch error asymmetry added in the feedback revision, using archived evidence only. Reconstructed as a standalone script from the original calculations.
Usage: python Analyze_Complementarity.py Adaptive-SRCNN-CARN.zip complementarity.json
"""
import json, zipfile, argparse, re
import numpy as np
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('archive',type=Path);p.add_argument('output',type=Path); a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        paths=[n for n in z.namelist() if not n.startswith('__MACOSX') and '/._' not in n]
        pix=[n for n in paths if n.endswith('/stability_epoch7_lr1e4_v1/pixel_oracle/summary.json')]; assert len(pix)==1
        r=json.loads(z.read(pix[0]))['masks']['6']['images']; assert [v['image_id'] for v in r]==[f'{i:04d}' for i in range(801,841)]
        n=sum(v['valid_pixels'] for v in r); s=sum(v['srcnn_strict_win_pixels'] for v in r);c=sum(v['carn_strict_win_pixels'] for v in r);t=sum(v['tied_pixels'] for v in r);assert s+c+t==n
        gains=np.array([v['pixel_oracle_psnr']-v['carn_psnr'] for v in r])
        pixel=dict(images=len(r),valid_pixels=n,srcnn_wins=s,carn_wins=c,ties=t,srcnn_win_fraction=s/n,carn_win_fraction=c/n,tie_fraction=t/n,mean_gain_db=float(gains.mean()),min_gain_db=float(gains.min()),max_gain_db=float(gains.max()),positive_images=int((gains>0).sum()),mean_image_sse_reduction=float(np.mean(1-10**(-gains/10))))
        pp=sorted(n for n in paths if re.search(r'/final_stability_v1/border_006/\d{4}\.json$',n));assert len(pp)==60
        data=[]
        for path in pp:
            row=json.loads(z.read(path));assert row['border_hr']==6;assert sum(q['valid_pixels'] for q in row['patches'])==row['valid_pixels'];data.extend((q['srcnn_sse'],q['carn_sse'],q['valid_pixels']) for q in row['patches'])
        s,c,n=np.array(data).T;d=s-c;win=d<0;lose=d>0
        patch=dict(images=len(pp),patches=len(d),srcnn_wins=int(win.sum()),carn_wins=int(lose.sum()),ties=int((d==0).sum()),median_srcnn_winning_mse_advantage=float(np.median(-d[win]/n[win])),median_carn_winning_mse_advantage=float(np.median(d[lose]/n[lose])),pooled_potential_sse_saving=float(-d[win].sum()),pooled_potential_sse_penalty=float(d[lose].sum()))
    out={'pixel_oracle_rule_search_border6':pixel,'patch_asymmetry_final_border6':patch};a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__': main()
