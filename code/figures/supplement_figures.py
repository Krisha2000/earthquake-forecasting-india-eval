import os
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':9.5,'axes.titlesize':11.,'axes.titleweight':'bold','axes.labelsize':9.8,'axes.labelcolor':'#1E293B','axes.edgecolor':'#475569','axes.linewidth':.85,'xtick.color':'#334155','ytick.color':'#334155','xtick.labelsize':8.8,'ytick.labelsize':8.8,'grid.color':'#E2E8F0','grid.linewidth':.7,'legend.frameon':True,'legend.facecolor':'#FFFFFF','legend.edgecolor':'#CBD5E1','legend.framealpha':.95,'text.color':'#0F172A','pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('UNIFIED_FIGURE_OUTPUT', '/tmp/test_figs')); OUT.mkdir(parents=True, exist_ok=True)
rec=json.loads((ROOT/'saved_results/four_class/PER_SEED_ANALYSIS.json').read_text())
C=['#2E6B9E','#6BAED6','#D95F02','#1B9E77','#88419D','#CE1256'];M=['E0','E1','E2','E3','SA','ST']
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.10,facecolor='white')
 plt.close(fig)
# four-class per-seed dot plot
fig,ax=plt.subplots(figsize=(8.2,3.8),layout='constrained')
for i,(m,c) in enumerate(zip(M,C)):
 vals=np.array([r['macro4'] for r in rec if r['model']==m]); ax.scatter(np.full(5,i)+np.linspace(-.12,.12,5),vals,c=c,s=22,zorder=3);ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),color='#193047',fmt='_',capsize=4,lw=1,markersize=14)
ax.axvline(3.5,ls='--',lw=.8,color='#64748B');ax.text(1.5,.455,'Daily E-family',ha='center',fontsize=8);ax.text(4.5,.455,'Annual / global',ha='center',fontsize=8);ax.set_xticks(range(6),M);ax.set(ylabel='Four-class macro-F1',ylim=(.30,.46));ax.grid(axis='y',color='#E2E8F0');save(fig,'03_all_models')
fig,axs=plt.subplots(1,2,figsize=(8.5,4),sharey=True,layout='constrained')
for ax,(a1,b1,title) in zip(axs,[('E3','E2','a   Weighted architecture'),('SA','ST','b   Initialization')]):
 for j,seed in enumerate([42,101,202,303,404]):
  vals=[next(r['macro4'] for r in rec if r['model']==m and r['seed']==seed) for m in (a1,b1)];ax.plot([0,1],vals,'o-',color=['#2E6B9E','#D95F02','#1B9E77','#CE1256','#88419D'][j],lw=1.3,ms=4,label=str(seed))
 ax.set_xticks([0,1],[a1,b1]);ax.set_title(title,loc='left',weight='bold');ax.grid(axis='y',color='#E2E8F0')
axs[0].set_ylabel('Four-class macro-F1');axs[0].set_title('a   E3 → E2  |  Δ = +0.004385, p = 0.875',loc='left',fontsize=9);axs[1].set_title('b   SA → ST  |  Δ = −0.003786, p = 0.75',loc='left',fontsize=9);fig.legend(*axs[1].get_legend_handles_labels(),title='Seed',fontsize=8,loc='outside lower center',ncol=5);save(fig,'04_paired_comparisons')
fig,ax=plt.subplots(figsize=(7.8,4),layout='constrained')
for m,c in zip(M,C):
 rr=[r for r in rec if r['model']==m];x=np.array([r['C2_FP'] for r in rr]);y=np.array([r['C2_recall'] for r in rr]);ax.scatter(x,y,s=22,color=c,alpha=.45);ax.scatter(x.mean(),y.mean(),s=55,marker='D',color=c,label=m)
ax.set(xlabel='C2 false-positive region-day windows',ylabel='C2 (6 ≤ M < 7) recall');ax.grid(color='#E2E8F0');ax.legend(ncol=3);save(fig,'05_recall_false_positives')
# Comparison schematic is regenerated from the same architecture descriptions as the archived figure.
fig,axs=plt.subplots(2,1,figsize=(10,4.3),layout='constrained')
for ax,title,groups,col in [(axs[0],'a   E-family: E0–E3  |  8,051,150 / 1,742,789 parameters',['10 daily frames\n110 local cells','Map CNN + catalog MLP\nlocal LSTM','E0/E2: 3 FARA blocks\nE1/E3: no stack','Dense 256 → 4 classes'],C[0]),(axs[1],'b   Annual/global family: SA and ST  |  8,277,316 parameters; 216 transferred tensors in ST',['10 annual frames\n110 cells + global token','Map CNN + catalog MLP\nlocal + global LSTM','Positional pathway\n3 source-style blocks','Dense 4 → local outputs'],C[2])]:
 ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.text(.01,.90,title,weight='bold',fontsize=10,color='#193047')
 for i,t in enumerate(groups):
  x=.01+i*.25;ax.add_patch(FancyBboxPatch((x,.18),.215,.50,boxstyle='round,pad=0.0,rounding_size=0.016',ec=col,fc='white'));ax.text(x+.107,.43,t,ha='center',va='center',fontsize=8,linespacing=1.6)
  if i<3:ax.annotate('',xy=(x+.245,.43),xytext=(x+.22,.43),arrowprops={'arrowstyle':'->','color':'#6f8190'})
save(fig,'02_architectures')
