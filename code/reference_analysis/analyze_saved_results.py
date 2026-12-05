"""Recompute four-class scores from a portable saved-forecast bundle."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

def classification(y,p):
    cm=np.bincount((4*y+p.argmax(-1)).ravel(),minlength=16).reshape(4,4)
    tp=cm.diagonal();support=cm.sum(1);pred=cm.sum(0)
    precision=np.divide(tp,pred,out=np.zeros(4),where=pred>0)
    recall=np.divide(tp,support,out=np.zeros(4),where=support>0)
    f1=np.divide(2*tp,support+pred,out=np.zeros(4),where=support+pred>0)
    return {'macro4':float(f1.mean()),'macro3':float(f1[:3].mean()),'accuracy':float(tp.sum()/cm.sum()),
        'C2_precision':float(precision[2]),'C2_recall':float(recall[2]),'C2_f1':float(f1[2]),
        'C2_TP':int(tp[2]),'C2_FP':int(pred[2]-tp[2]),'C3_predictions':int(pred[3]),
        'confusion_matrix':cm.tolist(),'support':support.tolist()}

def probability_metrics(y,p):
    endpoints={'C2':(y==2,p[...,2]),'M_ge_5':(y>=1,p[...,1:].sum(-1)),'M_ge_6':(y>=2,p[...,2:].sum(-1))}
    result={}
    for name,(truth,prob) in endpoints.items():
        truth=truth.ravel();prob=prob.ravel().astype(float)
        ix=np.minimum((prob*10).astype(int),9)
        bins=[]
        for k in range(10):
            mask=ix==k
            bins.append({'bin':k,'count':int(mask.sum()),'probability_sum':float(prob[mask].sum()),'positive_count':int(truth[mask].sum())})
        result[name]={'brier':float(np.mean((prob-truth)**2)),'average_precision':float(average_precision_score(truth,prob)),
            'prevalence':float(truth.mean()),'mean_probability':float(prob.mean()),'bins':bins}
        assert sum(x['count'] for x in bins)==161480
    return result

def paired(a,b):
    d=np.array(a)-np.array(b);observed=abs(float(d.mean()))
    perm=[abs(float((d*np.array(s)).mean())) for s in itertools.product([-1,1],repeat=5)]
    return {'differences':d.tolist(),'mean':float(d.mean()),'sample_sd':float(d.std(ddof=1)),
        'exact_sign_flip_p':sum(v>=observed-1e-14 for v in perm)/32,'positive_pairs':int((d>0).sum())}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path('data_bundle'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    label_path = args.bundle / 'four_class/labels.npy'
    if not label_path.is_file(): parser.error('Missing four_class/labels.npy in bundle; see README')
    if args.output.exists(): parser.error('Output already exists')
    y = np.load(label_path, allow_pickle=False)
    if y.shape != (1468, 110) or np.bincount(y.ravel(), minlength=4).tolist() != [131879, 26464, 3137, 0]:
        parser.error('Labels do not match original four-class test support')
    rows=[]
    for model in ('E0','E1','E2','E3','SA','ST'):
        for seed in (42,101,202,303,404):
            path=args.bundle / 'four_class/predictions' / model / f'seed_{seed}.npy'
            if not path.is_file(): parser.error(f'Missing prediction array: {path}')
            p=np.load(path, mmap_mode='r', allow_pickle=False)
            if p.shape != (1468,110,4) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(axis=-1),1,atol=1e-6):
                parser.error(f'Invalid probabilities: {path}')
            rows.append({'model':model,'seed':seed, **classification(y,p), 'probability':probability_metrics(y,p)})
    with args.output.open('x',encoding='utf-8') as out: json.dump(rows,out,indent=2,allow_nan=False)
    print(f'Scored {len(rows)} saved four-class arrays: {args.output}')

if __name__=='__main__': main()
