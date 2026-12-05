import os
from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(os.environ.get('UNIFIED_FIGURE_OUTPUT', '/tmp/test_figs')); OUT.mkdir(parents=True, exist_ok=True); read=[]
def load(p):
 p=Path(p);read.append(p);return json.loads(p.read_text())
def arr(p):
 p=Path(p);read.append(p);return np.load(p,mmap_mode='r',allow_pickle=False)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':9.5,'axes.titlesize':11.,'axes.titleweight':'bold','axes.labelsize':9.8,'axes.labelcolor':'#1E293B','axes.edgecolor':'#475569','axes.linewidth':.85,'xtick.color':'#334155','ytick.color':'#334155','xtick.labelsize':8.8,'ytick.labelsize':8.8,'grid.color':'#E2E8F0','grid.linewidth':.7,'legend.frameon':True,'legend.facecolor':'#FFFFFF','legend.edgecolor':'#CBD5E1','pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
colors={'E0':'#2E6B9E','E1':'#6BAED6','E2':'#D95F02','E3':'#1B9E77','SA':'#88419D','ST':'#CE1256','cell climatology':'#1D4ED8','ETAS':'#334155'}
def save(fig,name):
 for e in ['png','pdf']:fig.savefig(OUT/(name+'.'+e),dpi=300,bbox_inches='tight',pad_inches=.10,facecolor='white')
 plt.close(fig)
# Exactly the same ten fixed reliability bins and per-seed pooled sums as original plotter.
rec=load(ROOT/'saved_results/four_class/PER_SEED_ANALYSIS.json'); models=['E0','E1','E2','E3','SA','ST'];fig=plt.figure(figsize=(11.6,5.6),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[3,1.25],width_ratios=[1.35,1]);ax=fig.add_subplot(gs[0,0]);heat=fig.add_subplot(gs[1,0]);q=fig.add_subplot(gs[:,1]);counts=[]
for m in models:
 runs=[r for r in rec if r['model']==m];bins=[r['probability']['C2']['bins'] for r in runs];n=np.sum([[b['count'] for b in run] for run in bins],axis=0);p=np.sum([[b['probability_sum'] for b in run] for run in bins],axis=0);y=np.sum([[b['positive_count'] for b in run] for run in bins],axis=0);v=n>0;ax.plot(p[v]/n[v],y[v]/n[v],'-o',color=colors[m],label=m,ms=3.3,lw=1.3);counts.append(n)
 bx=np.mean([r['probability']['C2']['brier'] for r in runs]);ap=np.mean([r['probability']['C2']['average_precision'] for r in runs]);q.scatter(bx,ap,color=colors[m],s=45);q.annotate(m,(bx,ap),xytext=(-7,5) if m=='ST' else (5,5),ha='right' if m=='ST' else 'left',textcoords='offset points',fontsize=8.5)
ax.plot([0,1],[0,1],':',color='#64748B',label='Perfect calibration');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted C2 probability',ylabel='Observed C2 fraction',title='a   Reliability (five seeds pooled)');ax.grid();ax.legend(ncol=3,fontsize=7.6,loc='upper left');counts=np.array(counts);hm=heat.imshow(np.ma.masked_equal(counts,0),aspect='auto',cmap='Blues',norm=LogNorm(vmin=1,vmax=counts.max()));heat.set_yticks(range(6),models);heat.set_xticks(range(10),[f'{i/10:.1f}–{(i+1)/10:.1f}' for i in range(10)],fontsize=7);heat.set_xlabel('Predicted probability bin');heat.set_title('Pooled observation counts',fontsize=9)
for i in range(6):
 for j in range(10):
  n=counts[i,j];rgba=plt.colormaps['Blues'](LogNorm(vmin=1,vmax=counts.max())(max(n,1)));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2];heat.text(j,i,f'{n:,}',ha='center',va='center',fontsize=6.1,color='white' if n and lum<.53 else '#0F172A')
q.set(xlim=(.017,.035),xlabel='C2 Brier score (lower is better)',ylabel='C2 average precision (higher is better)',title='b   Probability error and ranking');q.grid();save(fig,'07_probability_quality')
# Saved mean confusion matrices and frozen ETAS matrix.
s=load(ROOT/'saved_results/three_class/THREE_CLASS_ETAS_RESULTS_20261021.json');fig,axs=plt.subplots(2,3,figsize=(9,6.5),layout='constrained');ticks=['<5','5–<6','≥6']
for ax,m in zip(axs.flat,['E0','E1','E2','E3','SA','ETAS']):
 cm=np.array(s['ETAS_saved_array_recomputed']['confusion_matrix_true_rows_predicted_columns'] if m=='ETAS' else s['model_summaries'][m]['summary']['confusion_matrix_mean']);z=cm/cm.sum(axis=1,keepdims=True);ax.imshow(z,vmin=0,vmax=1,cmap='Blues')
 for i in range(3):
  for j in range(3):ax.text(j,i,f'{100*z[i,j]:.1f}%',ha='center',va='center',fontsize=9,color='white' if z[i,j]>.55 else '#0F172A')
 ax.set_title(m,color=colors[m]);ax.set_xticks(range(3),ticks);ax.set_yticks(range(3),ticks);ax.set_xlabel('Predicted magnitude');ax.set_ylabel('Observed magnitude');ax.spines[['top','right','bottom','left']].set_visible(False)
save(fig,'13_three_class_confusion_matrices')
print('Generated figures 07 and 13 from included summaries.')
