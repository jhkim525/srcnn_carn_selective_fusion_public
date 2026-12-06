from pathlib import Path
import csv
import json
from zipfile import ZipFile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'generated'
out.mkdir(exist_ok=True)
with ZipFile(root/'evidence/Sobel_Error_Association_Results.zip') as z:
    rows=list(csv.DictReader(z.read('patches.csv').decode().splitlines()))
    sobel=json.loads(z.read('summary.json'))
g=np.array([float(r['sobel']) for r in rows])
rel=np.array([float(r['normalized_sse_difference']) for r in rows])
bins=sobel['feature_bins']
assert all(b['potential_pooled_sse_penalty']>b['potential_pooled_sse_saving'] for b in bins)
delta=bins[0]['potential_pooled_sse_penalty']-bins[0]['potential_pooled_sse_saving']
assert abs(delta-5.04694494297)<1e-10
ids=sorted({r['image_id'] for r in rows})
assert ids==[f'{i:04}' for i in range(841,901)]

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.width':.65,'ytick.major.width':.65,'savefig.facecolor':'white'})
fig,(ax0,ax1)=plt.subplots(2,1,figsize=(4.35,4.0),gridspec_kw={'height_ratios':[1.2,1]})
ax0.scatter(g,rel,s=4,alpha=.22,color='#20567c',edgecolors='none',rasterized=True)
ax0.axhline(0,color='#525c63',linewidth=.75,linestyle='--',zorder=0)
ax0.set(xlim=(-.003,.143),ylim=(-1.035,1.035),yticks=[-1,-.5,0,.5,1],
        xticks=np.arange(0,.141,.02),xlabel='Mean LR Sobel magnitude',
        ylabel='Normalized SSE difference')
ax0.text(.04,.91,'(a)',transform=ax0.transAxes,fontweight='bold')
ax1.bar(range(1,11),[100*b['srcnn_win_fraction'] for b in bins],color='#295b7e',width=.72,zorder=2)
ax1.set(xlim=(.4,10.6),ylim=(0,37),xticks=range(1,11),yticks=[0,10,20,30],
        xlabel='Sobel decile (low to high)',ylabel='SRCNN wins (%)')
ax1.yaxis.grid(True,color='#e4e9ee',linewidth=.6)
ax1.text(.17,.91,'(b)',transform=ax1.transAxes,fontweight='bold')
fig.subplots_adjust(left=.18,right=.97,top=.955,bottom=.11,hspace=.57)
fig.savefig(out/'sobel_figure_4.png',dpi=450)
plt.close(fig)
