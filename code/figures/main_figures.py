import os
from pathlib import Path
import json
import datetime as dt
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.dates import date2num, YearLocator, DateFormatter

root=Path(__file__).resolve().parents[2]; out=Path(os.environ.get('UNIFIED_FIGURE_OUTPUT', '/tmp/test_figs'))
out.mkdir(parents=True, exist_ok=True)
data=root/'saved_results/three_class/THREE_CLASS_ETAS_RESULTS_20261021.json'
summ=json.loads(data.read_text())['model_summaries']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':9.5,'axes.titlesize':11.,'axes.titleweight':'bold','axes.labelsize':9.8,'axes.labelcolor':'#1E293B','axes.edgecolor':'#475569','axes.linewidth':.85,'xtick.color':'#334155','ytick.color':'#334155','xtick.labelsize':8.8,'ytick.labelsize':8.8,'grid.color':'#E2E8F0','grid.linewidth':.7,'legend.frameon':True,'legend.facecolor':'#FFFFFF','legend.edgecolor':'#CBD5E1','legend.framealpha':.95,'text.color':'#0F172A','pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
blue='#2E6B9E'; teal='#1B9E77'; gold='#D95F02'; purple='#88419D'; ink='#1E293B'; grey='#64748B'
def save(fig,name):
 fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.10,facecolor='white')
 fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.10,facecolor='white')
 plt.close(fig)
def box(ax,x,y,w,h,title,lines,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.0,rounding_size=0.016',lw=.9,ec=color,fc='white'))
 ax.add_patch(Rectangle((x,y+h-.08),w,.08,color=color,ec='none'))
 ax.text(x+w/2,y+h-.04,title,ha='center',va='center',color='white',weight='bold',fontsize=9)
 ax.text(x+w/2,y+(h-.08)/2,'\n'.join(lines),ha='center',va='center',fontsize=8,linespacing=1.45,color=ink)
def arrow(ax,x,y,x2,y2):
 ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=10,lw=1.1,color=grey,connectionstyle='angle3,angleA=0,angleB=90' if y!=y2 else 'arc3'))
fig,ax=plt.subplots(figsize=(11.6,5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.03,.95,'SAFENET-INSPIRED  |  E-FAMILY MODEL',fontsize=10,weight='bold',color=blue)
ax.text(.03,.89,'Regional maximum-magnitude classification',fontsize=15,weight='bold',color=ink)
ax.text(.03,.835,'110 cells   ·   10 historical frames   ·   365-day forecast horizon',fontsize=9,color=grey)
# vertically separated modalities, with categorical channel swatches
box(ax,.035,.54,.17,.19,'MAP INPUT',['50 × 50 × 5 channels','geology · fault · seismicity'],blue)
box(ax,.035,.25,.17,.19,'CATALOG INPUT',['282 past-event features','one vector per cell'],teal)
box(ax,.255,.54,.16,.19,'MAP ENCODER',['residual CNN','32-d embedding'],blue)
box(ax,.255,.25,.16,.19,'CATALOG ENCODER',['dense 128 → dense 128','128-d embedding'],teal)
box(ax,.46,.395,.14,.19,'FUSION',['32 + 128 features','160 per frame'],gold)
box(ax,.645,.395,.14,.19,'TIME ENCODER',['shared local LSTM','512 features per cell'],purple)
box(ax,.83,.395,.145,.19,'REGION OUTPUT',['FARA or no stack','dense 256 → softmax'],blue)
for v in [(.205,.635,.255,.635),(.205,.345,.255,.345),(.415,.635,.46,.49),(.415,.345,.46,.49),(.60,.49,.645,.49),(.785,.49,.83,.49)]:arrow(ax,*v)
ax.text(.903,.35,'E0/E2: 3 FARA blocks; E1/E3: no stack',ha='center',va='top',fontsize=7,color=ink)
box(ax,.83,.12,.145,.12,'FARA BIAS',['distance + shared fault'],purple)
ax.add_patch(FancyArrowPatch((.903,.24),(.903,.392),arrowstyle='-|>',mutation_scale=10,lw=1.1,linestyle='--',color=purple))
ax.text(.03,.09,'Separate 3-class and 4-class output heads; see supplementary architecture overview for SA/ST.',fontsize=8,color=grey)
save(fig,'11_three_class_architecture')
# Forecast origins and the final target extension; fresh windows begin 7 Jan 2025.
fig,ax=plt.subplots(figsize=(10.5,4.0),layout='constrained')
parse=dt.date.fromisoformat
rows=[('Training (3,645 origins)','2004-01-10','2014-01-01',blue),('Validation (1,462 origins)','2015-01-01','2019-01-01',teal),('Original test (1,468 origins)','2020-01-01','2024-01-07',gold),('Later extension (657 origins)','2024-01-08','2025-10-25',purple)]
for i,(label,start,end,col) in enumerate(rows):
 y=3-i;a=date2num(parse(start));b=date2num(parse(end));ax.barh(y,b-a,left=a,height=.31,color=col,zorder=3);ax.barh(y,365,left=b,height=.13,color=col,alpha=.25,zorder=2)
 if i==3:
  split=date2num(parse('2025-01-07'));ax.barh(y,split-a,left=a,height=.31,color='#B794C8',zorder=4)
 ax.text(a if i<3 else date2num(parse('2023-06-01')),y+.23,label,fontsize=9,color=ink,weight='bold',ha='left' if i<3 else 'right');ax.text(a if i<3 else date2num(parse('2023-06-01')),y-.25,parse(start).strftime('%d %b %Y')+' – '+parse(end).strftime('%d %b %Y'),fontsize=8,color=grey,ha='left' if i<3 else 'right')
cut=date2num(parse('2025-01-06'));ax.axvline(cut,color='#64748B',ls='--',lw=.8);ax.text(cut-.08*365,3.58,'Historical catalog end: 6 Jan 2025',fontsize=8,color=grey,ha='right')
ax.text(date2num(parse('2023-10-01')),-.53,'Fresh targets: 292 origins, 7 Jan – 25 Oct 2025',fontsize=8,color=purple,ha='right')
ax.set_yticks([]);ax.set_ylim(-.8,3.75);ax.set_xlim(parse('2003-01-01'),parse('2027-01-10'));ax.xaxis.set_major_locator(YearLocator(2));ax.xaxis.set_major_formatter(DateFormatter('%Y'));ax.grid(axis='x',color='#E2E8F0');ax.spines[['left','right','top']].set_visible(False);ax.set_xlabel('Forecast-origin date  |  pale extension: final 365-day target');save(fig,'01_temporal_protocol')
# Matched test summaries: plots directly use archived summary means and SDs.
models=['E0','E1','E2','E3','SA','Cell climatology','ETAS'];cols=['#2E6B9E','#6BAED6','#D95F02','#1B9E77','#88419D','#1D4ED8','#334155']
def metric(m,k):
 if m=='Cell climatology':return {'macro_f1_three':(.49004,None),'Mge6_recall':(.05642,None),'Mge6_false_positives':(1291,None)}[k]
 x=summ[m]['summary'][k];return x['mean'],x['sample_sd']
from matplotlib.lines import Line2D
fig,axs=plt.subplots(2,1,figsize=(8.7,7.4),layout='constrained',sharey=True)
for ax,key,title,xlim in zip(axs,['macro_f1_three','Mge6_recall'],['a   Task macro-F1 (truncated axis)','b   M ≥ 6 recall'],[(.40,.59),(-.03,.76)]):
 for i,(m,c) in enumerate(zip(models,cols)):
  val,sd=metric(m,key); y=6-i
  if sd is None:ax.scatter(val,y,marker='D',s=34,color=c,zorder=3)
  else:ax.errorbar(val,y,xerr=sd,fmt='o',color=c,capsize=3,markersize=5,lw=1.3,zorder=3)
  ax.annotate(f'{val:.3f}',(val,y),xytext=(6,6),textcoords='offset points',fontsize=7.5,color=ink)
 ax.set_title(title,loc='left');ax.set_xlim(*xlim);ax.set_yticks(range(7),models[::-1]);ax.grid(axis='x');ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_xlabel('Score')
handles=[axs[0].errorbar([],[],xerr=[],fmt='o',color='#64748B',capsize=3,label='Neural mean ± sample SD'),Line2D([],[],marker='D',ls='',color='#1D4ED8',label='Cell climatology'),Line2D([],[],marker='D',ls='',color='#334155',label='ETAS')]
axs[0].legend(handles=handles,loc='lower right',fontsize=8);save(fig,'12_three_class_test_metrics')
fig,ax=plt.subplots(figsize=(8.7,3.6),layout='constrained')
for i,(m,c) in enumerate(zip(models,cols)):
 val,sd=metric(m,'Mge6_false_positives');y=6-i
 if sd is None:ax.scatter(val,y,marker='D',s=34,color=c,zorder=3)
 else:ax.errorbar(val,y,xerr=sd,fmt='o',color=c,capsize=3,markersize=5,lw=1.3,zorder=3)
 ax.annotate(f'{val:,.0f}',(val,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8,color=ink)
ax.set(yticks=range(7),yticklabels=models[::-1],xlim=(-350,14000),xlabel='M ≥ 6 false-positive region-day windows');ax.grid(axis='x',color='#E2E8F0');ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.text(.99,1.01,'Neural: mean ± SD   |   ◆ single forecast',transform=ax.transAxes,ha='right',fontsize=8,color=grey)
from matplotlib.ticker import FuncFormatter
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:,.0f}'))
save(fig,'14_three_class_false_positives')
print('Generated four main-paper vector figures from archived summaries.')
