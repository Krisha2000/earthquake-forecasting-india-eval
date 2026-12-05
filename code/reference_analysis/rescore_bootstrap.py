from pathlib import Path
import csv, json, hashlib, argparse
import numpy as np
from sklearn.metrics import average_precision_score
parser=argparse.ArgumentParser(description='Rescore saved extension forecasts and paired bootstrap intervals.')
parser.add_argument('--bundle',type=Path,default=Path('data_bundle'))
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
ROOT=args.bundle
if not (ROOT/'new_forecast_extension_20261026T201300Z_execution/origins_utc.npy').is_file(): parser.error('Missing extension origins array in --bundle; see README for required layout')
if not args.output_dir.is_dir(): parser.error('--output-dir must be an existing, empty directory')
EXT=ROOT/'new_forecast_extension_20261026T201300Z_execution'
REL=EXT/'final_release_20261027T020800Z'
CPU=ROOT/'taskD_cpu_extension_20261028T093000Z'
OUT=args.output_dir
if any((OUT/name).exists() for name in ('fresh_subset_point_metrics.csv','paired_block_bootstrap.csv','RESCORE_MANIFEST.json')): parser.error('Output files already exist')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
orig=np.load(EXT/'origins_utc.npy').astype('datetime64[D]')
yall=np.load(EXT/'labels_three_class.npy')
assert orig.shape==(657,) and yall.shape==(657,110)
submask=(orig>=np.datetime64('2025-01-07'))&(orig<=np.datetime64('2025-10-25'))
assert submask.sum()==292
TH={'E2':.4,'E3':.45,'Cell climatology':.429550439119339,'Spatially smoothed cell climatology':.20308952033519745,'Raw ETAS':.18,'Temperature-calibrated ETAS':.18,'Spatial-background ETAS':.18}
models={}
for model in ('E2','E3'):
 arr=[]
 for seed in (42,101,202,303,404):
  arr.append(np.load(REL/f'predictions_3class_E0_E3/{model}_seed_{seed}_probabilities.npy',mmap_mode='r'))
 for seed in (505,606,707,808,909):
  hits=list(CPU.glob(f'{model}_seed_{seed}/extension_probabilities.npy'))
  if len(hits)!=1:
   hits=list(CPU.glob(f'{model}_seed_{seed}_attempt*/extension_probabilities.npy'))
  assert len(hits)==1,(model,seed,hits)
  arr.append(np.load(hits[0],mmap_mode='r'))
 assert all(a.shape==(657,110,3) for a in arr)
 models[model]=arr
models['Cell climatology']=[np.load(REL/'baselines_taskC/cell_climatology_test.npy',mmap_mode='r')]
models['Spatially smoothed cell climatology']=[np.load(REL/'baselines_taskC/smoothed_seismicity_test.npy',mmap_mode='r')]
models['Raw ETAS']=[np.load(REL/'etas_extension_frozen_500_v2/probabilities.npy',mmap_mode='r')]
models['Temperature-calibrated ETAS']=[np.load(REL/'etas_temperature_calibration_20261027T002100Z/temperature_scaled_probabilities.npy',mmap_mode='r')]
models['Spatial-background ETAS']=[np.load(EXT/'etas_spatial_background_tuning_20261030T100100Z/test_probabilities_selected_scale.npy',mmap_mode='r')]
for name,aa in models.items():
 for a in aa: assert a.shape==(657,110,3),(name,a.shape)

def binary_scores(p,y,weights,threshold,ref_ll=None):
 p=np.asarray(p,dtype=np.float64).reshape(-1); y=np.asarray(y,dtype=np.uint8).reshape(-1); w=np.asarray(weights,dtype=np.float64).reshape(-1)
 q=np.clip(p,1e-15,1-1e-15); den=w.sum(); pos=np.sum(w*y)
 ll=float(-np.sum(w*(y*np.log(q)+(1-y)*np.log1p(-q)))/den)
 ap=float(average_precision_score(y,p,sample_weight=w)) if pos>0 else float('nan')
 alarm=p>=threshold
 return {'brier':float(np.sum(w*(p-y)**2)/den),'log_loss':ll,'average_precision':ap,
 'corrected_information_gain':float(ref_ll-ll) if ref_ll is not None else 0.,
 'threshold_recall':float(np.sum(w*alarm*y)/pos) if pos>0 else float('nan'),
 'alarm_fraction':float(np.sum(w*alarm)/den)}

def get_probs(arrs,ix):
 if len(arrs)==10:return np.mean(np.stack([np.asarray(a[ix,:,2],dtype=np.float32) for a in arrs]),axis=0)
 return np.asarray(arrs[0][ix,:,2],dtype=np.float32)

def point_rows(ix,tag):
 y=(yall[ix]==2).astype(np.uint8); w=np.ones(y.shape)
 cp=get_probs(models['Cell climatology'],ix)
 cs=binary_scores(cp,y,w,TH['Cell climatology'])
 ref=cs['log_loss']; rows=[]
 for name,arrs in models.items():
  if name in ('E2','E3'):
   for kind in ('ten-seed mean','ten-seed ensemble'):
    if kind=='ten-seed mean':
     ss=[binary_scores(np.asarray(a[ix,:,2]),y,w,TH[name],ref) for a in arrs]
     s={m:float(np.nanmean([x[m] for x in ss])) for m in ss[0]}
    else:s=binary_scores(get_probs(arrs,ix),y,w,TH[name],ref)
    rows.append({'subset':tag,'forecast':f'{name} {kind}','threshold':TH[name],**s})
  else:
   s=binary_scores(get_probs(arrs,ix),y,w,TH[name],ref)
   rows.append({'subset':tag,'forecast':name,'threshold':TH[name],**s})
 return rows

def tiles():
 return [np.array([10*i+j for i in range(r,min(r+3,11)) for j in range(c,min(c+3,10))],dtype=int)
  for r in range(0,11,3) for c in range(0,10,3)]
TILES=tiles()
def draw_cells(rng):
 cc=[]
 while len(cc)<110: cc.extend(TILES[int(rng.integers(len(TILES)))].tolist())
 return np.asarray(cc[:110],dtype=int)
def draw_time(rng,n,L):
 if L>=n:
  # Explicitly reproduce the prior whole-subset circular block: random start, then every origin once.
  s=int(rng.integers(n)); return (s+np.arange(n))%n
 out=[]
 while len(out)<n:
  s=int(rng.integers(n)); out.extend(((s+np.arange(L))%n).tolist())
 return np.asarray(out[:n],dtype=int)

def bootstrap(ix,tag,L,seed):
 rng=np.random.default_rng(seed); n=len(ix)
 # forecast arrays for ensemble and ETAS, subset-specific
 yall_sub=(yall[ix]==2).astype(np.uint8)
 ps={k:get_probs(v,ix) for k,v in models.items() if k in ('E2','E3','Cell climatology','Raw ETAS','Temperature-calibrated ETAS','Spatial-background ETAS')}
 cl=ps['Cell climatology']; thresholds={'E2':TH['E2'],'E3':TH['E3'],'Raw ETAS':.18,'Temperature-calibrated ETAS':.18,'Spatial-background ETAS':.18}
 # point differences computed on same subset
 one=np.ones(yall_sub.shape)
 ref=binary_scores(cl,yall_sub,one,TH['Cell climatology'])
 out=[]
 for name,p in ps.items():
  if name=='Cell climatology':continue
  threshold=thresholds.get(name,TH[name])
  pr=binary_scores(p,yall_sub,one,threshold,ref['log_loss'])
  if name=='E2' or name=='E3': disp=f'{name} ensemble'
  else:disp=name
  point={m:pr[m]-ref[m] for m in pr}
  # corrected IG row versus climatology is forecast-specific IG, rather than IG difference.
  point['corrected_information_gain']=pr['corrected_information_gain']
  samples={m:[] for m in pr}; undef={m:0 for m in pr}
  for b in range(2000):
   ti=draw_time(rng,n,L); ci=draw_cells(rng)
   # Weight multiplicity for spatial resampling. Temporal resample is explicit index sequence.
   cm=np.bincount(ci,minlength=110).astype(float)
   wt=np.broadcast_to(cm,(n,110)).copy()
   yy=yall_sub[ti]
   # Common paired sample and cell weighting.
   cscore=binary_scores(cl[ti],yy,wt,TH['Cell climatology'])
   fscore=binary_scores(p[ti],yy,wt,threshold,cscore['log_loss'])
   for m in pr:
    d=(fscore[m]-cscore[m]) if m!='corrected_information_gain' else fscore[m]
    if np.isfinite(d):samples[m].append(float(d))
    else:undef[m]+=1
  for m,vs in samples.items():
   out.append({'subset':tag,'block_origins':L,'forecast':disp,'metric':m,'point_difference':point[m],
   'ci95_low':float(np.quantile(vs,.025)) if vs else None,'ci95_high':float(np.quantile(vs,.975)) if vs else None,
   'valid_replicates':len(vs),'undefined_replicates':undef[m],'replicates':2000,'spatial_tiles':'3x3 cells'})
 return out

sub_ix=np.flatnonzero(submask); full_ix=np.arange(657)
points=point_rows(sub_ix,'fresh_292')
# Full-extension matching bootstrap forecasts use same saved probability arrays.
boot=[]
for L in (30,60,90,292):boot += bootstrap(sub_ix,'fresh_292',L,20261031+L)
for L in (60,365):boot += bootstrap(full_ix,'full_657',L,20262000+L)
with (OUT/'fresh_subset_point_metrics.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
with (OUT/'paired_block_bootstrap.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(boot[0]));w.writeheader();w.writerows(boot)
# validation of target and labels
assert yall[sub_ix].shape==(292,110)
# Input file hash manifest; include all scored source arrays.
files=[EXT/'origins_utc.npy',EXT/'labels_three_class.npy',REL/'baselines_taskC/cell_climatology_test.npy',REL/'baselines_taskC/smoothed_seismicity_test.npy',REL/'etas_extension_frozen_500_v2/probabilities.npy',REL/'etas_temperature_calibration_20261027T002100Z/temperature_scaled_probabilities.npy',EXT/'etas_spatial_background_tuning_20261030T100100Z/test_probabilities_selected_scale.npy']
for model in ('E2','E3'):
 for s in (42,101,202,303,404):files.append(REL/f'predictions_3class_E0_E3/{model}_seed_{s}_probabilities.npy')
 for s in (505,606,707,808,909):files.append(next(CPU.glob(f'{model}_seed_{s}/extension_probabilities.npy')))
manifest={'status':'complete','n_full_origins':657,'n_fresh_origins':292,'n_cells':110,'n_fresh_region_days':int(yall[sub_ix].size),'fresh_positive_windows':int((yall[sub_ix]==2).sum()),'subset_dates':[str(orig[sub_ix[0]]),str(orig[sub_ix[-1]])],'bootstrap_seed_rule':'20261031+block length for subset; 20262000+block length for full','inputs':{str(p.resolve()):sha(p) for p in files},'outputs':{}}
for p in [OUT/'fresh_subset_point_metrics.csv',OUT/'paired_block_bootstrap.csv']:manifest['outputs'][p.name]=sha(p)
with (OUT/'RESCORE_MANIFEST.json').open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
print('fresh points',len(points),'bootstrap rows',len(boot))
for r in points: print(r)
print('PRIMARY 60 fresh')
for r in boot:
 if r['subset']=='fresh_292' and r['block_origins']==60: print(r)
print('FULL 60')
for r in boot:
 if r['subset']=='full_657' and r['block_origins']==60: print(r)
