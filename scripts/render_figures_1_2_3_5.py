from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

BASE=Path(__file__).resolve().parents[1]/'evidence'
RESULTS=BASE/'outputs/final_stability_v1'
DEV=BASE/'outputs/development/stability_epoch7_lr1e4_v1'
PLOTS=Path(__file__).resolve().parents[1]/'generated'
PLOTS.mkdir(exist_ok=True)
INK='#172e40'
BLUE='#356784'
AMBER='#a45c30'
GOLD='#ffb12b'
GRID='#e1e7eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.width':.65,'ytick.major.width':.65,'text.color':INK,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'savefig.facecolor':'white'})

def load(path):
    return json.loads(path.read_text())

def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(PLOTS/f'{name}.{ext}',dpi=540 if ext=='png' else 300)
    plt.close(fig)

def method_figure():
    width,height=246,361
    fig=plt.figure(figsize=(width/72,height/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,width),ylim=(height,0))
    ax.axis('off')
    def label(x,y,text,*,size=8.1,bold=False,ha='center',color=INK):
        ax.text(x,y,text,va='center',ha=ha,fontsize=size,color=color,
                fontweight='semibold' if bold else 'regular',zorder=5)
    def box(x,y,w,h,text='',*,fill='#f4f7f9',edge='#7390a3',size=8.2,bold=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=2.8',
                     facecolor=fill,edgecolor=edge,linewidth=.75,zorder=3))
        if text:
            label(x+w/2,y+h/2,text,size=size,bold=bold)
    def flow(points,arrow=True,weight=False):
        color='#765338' if weight else '#355367'
        ls=(0,(3.0,2.3)) if weight else '-'
        if len(points)>2 or not arrow:
            upto=points[:-1] if arrow else points
            xp,yp=zip(*upto)
            ax.plot(xp,yp,color=color,linewidth=.85,ls=ls,zorder=2)
        if arrow:
            ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                mutation_scale=6.4,shrinkA=0,shrinkB=0,linewidth=.85,linestyle=ls,
                edgecolor=color,facecolor=color,zorder=4))
    def dot(x,y):
        ax.plot(x,y,'o',markersize=2.4,color='#355367',zorder=4)
    label(19,8,'Whole-image reconstruction ×4',ha='left',size=9.0,bold=True)
    box(74,18,98,19,'LR RGB image',fill='#eaf1f5',bold=True)
    flow([(123,37),(123,43),(67,43),(67,51)])
    flow([(123,43),(175,43),(175,51)])
    dot(123,43)
    box(20,51,94,17,'LR Y')
    box(128,51,94,17,'Native LR RGB')
    box(20,77,94,17,'Bicubic ×4')
    flow([(67,68),(67,77)])
    flow([(67,94),(67,105)])
    flow([(175,68),(175,105)])
    box(20,105,94,26,'SRCNN\nStudy-trained',fill='#dfedf4',bold=True)
    box(128,105,94,26,fill='#dfedf4')
    label(175,113,'CARN (pretrained)',size=8.1,bold=True)
    label(175,123,'Learned ×4 upsampling',size=7.0)
    flow([(67,131),(67,143)])
    flow([(175,131),(175,143)])
    box(20,143,94,17,'Clipped Y output S')
    box(128,143,94,17,'RGB → clipped Y (C)')
    flow([(20,59.5),(9,59.5),(9,235),(20,235)])
    flow([(67,160),(67,171),(230,171),(230,310),(209,310)])
    flow([(175,160),(175,171)],arrow=False)
    dot(175,171)
    flow([(230,233),(222,233)])
    dot(230,233)
    label(20,186,'Weight determination',ha='left',size=9.0,bold=True)
    label(20,201,'LR32   32 × 32 LR → 128 × 128 HR',ha='left',size=7.7)
    box(161,186,61,20,'HR Y reference',fill='#fcf6ef',edge='#b67b51',size=7.1)
    flow([(195,206),(195,216)])
    box(20,216,100,59,fill='#edf5f9')
    label(70,227,'Practical fusion',bold=True)
    label(70,241,'Mean LR Sobel → rule',size=7.7)
    label(70,253,'or',size=7.2)
    label(70,264,'Frozen fixed w = 0.03',size=7.7)
    box(128,216,94,59,fill='#fbf1e6',edge='#b67b51')
    label(175,227,'HR-informed oracle',size=7.9,bold=True)
    label(175,241,'S, C and HR Y → SSE',size=7.5)
    label(175,253,'Binary: lower SSE',size=7.6)
    label(175,264,'Convex: min. blend SSE',size=7.35)
    flow([(70,275),(70,286),(122,286),(122,297)],weight=True)
    flow([(175,275),(175,286),(122,286)],arrow=False,weight=True)
    label(130,291,'w',size=7.8,bold=True,color='#765338')
    box(33,297,176,29,fill='#dfedf4')
    label(121,307,'F = wS + (1 − w)C',size=9.0,bold=True)
    label(121,319,'Binary  w ∈ {0, 1}    |    Convex  0 ≤ w ≤ 1',size=7.5)
    label(216,303,'S, C',size=6.8)
    box(34,337,76,19,'HR Y reference',fill='#fcf6ef',edge='#b67b51')
    box(128,337,81,19,'Compute Y-PSNR',bold=True,size=7.7)
    flow([(168,326),(168,337)])
    flow([(110,346.5),(128,346.5)])
    save(fig,'method_workflow')

def development_figure():
    case=load(DEV/'oracle_lr32/summary.json')['masks']['6']
    gains=[case['mean_psnr_db']['image_oracle']-case['mean_psnr_db']['carn'],
           case['patch_gain_vs_strong_db'],
           load(DEV/'oracle_lr16/summary.json')['masks']['6']['gain_vs_strong_db']]
    pixel=load(DEV/'pixel_oracle/summary.json')['masks']['6']['gain_vs_strong_db']
    assert [f'{x:.6f}' for x in [*gains,pixel]]==['0.000000','0.002412','0.007213','0.898430']
    fig=plt.figure(figsize=(3.26,2.02))
    ax=fig.add_axes([.168,.382,.784,.49])
    ax.barh(range(3),gains,color=BLUE,height=.43,zorder=3)
    ax.set(yticks=range(3),yticklabels=('Image','LR32','LR16'),xlim=(0,.0099),ylim=(2.6,-.57))
    ax.set_xticks([0,.002,.004,.006,.008])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.xaxis.grid(True,color=GRID,linewidth=.68)
    ax.tick_params(axis='y',length=0)
    for j,gain in enumerate(gains):
        ax.text(gain+.00017,j,f'{gain:+.6f}' if gain else '0',ha='left',va='center',fontsize=7.7)
    ax.set_xlabel('Mean Y-PSNR gain over CARN (dB)',labelpad=2.5)
    fig.text(.018,.942,'(a) Image and patch selection',fontweight='semibold',fontsize=8.1)
    fig.text(.97,.944,'Target +0.05 dB',ha='right',fontsize=7.1,color='#575f68')
    fig.add_artist(Rectangle((.013,.035),.972,.143,transform=fig.transFigure,
                   facecolor='#eaf2f7',edgecolor='#b9cad5',linewidth=.72))
    fig.text(.035,.105,'(b) HR-pixel oracle',va='center',fontweight='semibold',fontsize=8.7)
    fig.text(.955,.105,f'{pixel:+.6f} dB',va='center',ha='right',fontweight='semibold',color=BLUE,fontsize=10)
    save(fig,'binary_oracle_by_scale')

def local_figure():
    """Numerical-only replacement for Figure 3, without source image pixels."""
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
    from matplotlib.cm import ScalarMappable
    record=load(RESULTS/'border_006/0843.json')
    diag=load(RESULTS/'figures/final_diagnostics.json')
    archived=load(BASE/'Archived_SSE_Analysis.json')['006']['rows']
    assert max(archived,key=lambda r:r['binary32'])['image']=='0843'
    patches=record['patches']
    chosen=diag['selected_patch']
    assert chosen in patches and chosen==max(patches,key=lambda p:p['carn_sse']-p['srcnn_sse'])
    y,x,y1,x1=chosen['lr_box']
    h=max(p['lr_box'][2] for p in patches)
    w=max(p['lr_box'][3] for p in patches)
    assert (h,w)==(339,510)
    cmap=LinearSegmentedColormap.from_list('model_advantage',[AMBER,'#ffffff',BLUE])
    norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1)
    fig=plt.figure(figsize=(3.27,3.10))
    def panel(left,title,heat=False):
        fig.text(left,.945,title,fontsize=7.6,fontweight='semibold')
        ax=fig.add_axes([left,.59,.45,.34])
        for p in patches:
            ly,lx,by,bx=p['lr_box']
            a,b=p['srcnn_sse'],p['carn_sse']
            delta=(a-b)/(a+b) if a+b else 0
            color=cmap(norm(delta)) if heat else (AMBER if a<b else BLUE)
            ax.add_patch(Rectangle((lx,ly),bx-lx,by-ly,facecolor=color,
                                   edgecolor='#eeeeee',linewidth=.28))
        ax.set(xlim=(0,w),ylim=(h,0),aspect='equal')
        ax.add_patch(Rectangle((x,y),x1-x,y1-y,fill=False,edgecolor=INK,linewidth=1.6,zorder=5))
        ax.add_patch(Rectangle((x,y),x1-x,y1-y,fill=False,edgecolor=GOLD,linewidth=.85,zorder=6))
        ax.axis('off')
    panel(.025,'(a) Binary oracle')
    panel(.525,'(b) Relative SSE',True)
    fig.legend(handles=[Patch(facecolor=AMBER,label='SRCNN'),Patch(facecolor=BLUE,label='CARN'),
                        Patch(facecolor='none',edgecolor=GOLD,label='Selected')],
               ncol=2,loc='center',bbox_to_anchor=(.25,.545),frameon=False,fontsize=6,
               handlelength=.85,columnspacing=.6,handletextpad=.3)
    cax=fig.add_axes([.56,.555,.39,.025])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[-1,0,1])
    cb.set_ticklabels(['−1','0','+1']);cb.ax.tick_params(labelsize=6,length=2,pad=1)
    cb.outline.set_linewidth(.4)
    fig.text(.755,.475,'SRCNN  ←  →  CARN',ha='center',fontsize=6.4)
    fig.text(.025,.42,'(c) Selected patch: squared error',fontsize=7.6,fontweight='semibold')
    ax=fig.add_axes([.235,.175,.70,.21])
    a,b=chosen['srcnn_sse'],chosen['carn_sse']
    ax.barh([0,1],[b,a],color=[BLUE,AMBER],height=.50,zorder=3)
    ax.set(yticks=[0,1],yticklabels=['CARN','SRCNN'],ylim=(1.55,-.55),xlim=(0,.057))
    ax.set_xticks([0,.02,.04]);ax.set_xlabel('Patch SSE',labelpad=1)
    ax.xaxis.grid(True,color=GRID,linewidth=.6);ax.tick_params(labelsize=7)
    for j,v in enumerate([b,a]):
        ax.text(v+.001,j,f'{v:.6f}',va='center',fontsize=6.7)
    fig.text(.50,.025,f'SSE reduction vs. CARN: {100*(1-a/b):.2f}%',ha='center',fontsize=7.3,fontweight='semibold')
    save(fig,'local_complementarity_0843')

def final_oracles_figure():
    rows=load(BASE/'Archived_SSE_Analysis.json')['006']['rows']
    rows=sorted(rows,key=lambda r:(-r['binary32'],r['image']))
    n=np.arange(1,len(rows)+1)
    assert len(n)==60
    fig=plt.figure(figsize=(3.26,1.66))
    ax=fig.add_axes([.184,.29,.77,.63])
    ax.plot(n,[r['binary32'] for r in rows],color=BLUE,label='LR32 binary',linewidth=1.3)
    ax.plot(n,[r['convex32'] for r in rows],color=AMBER,label='LR32 convex',linewidth=1.15)
    ax.axhline(.05,color='#606c73',ls=(0,(4,3)),linewidth=.9,label='Study target')
    ax.set(ylabel='Gain (dB)',xlim=(1,60),ylim=(0,.205),xticks=[1,10,20,30,40,50,60],
           xlabel='Image rank (descending binary-oracle gain)')
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.grid(True,color=GRID,linewidth=.65)
    ax.legend(loc='upper right',frameon=False,fontsize=7.2,labelspacing=.26)
    save(fig,'final_image_oracles')

if __name__ == '__main__':
    method_figure()
    development_figure()
    local_figure()
    final_oracles_figure()
