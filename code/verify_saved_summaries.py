#!/usr/bin/env python3
"""Read-only consistency checks of the included summaries; no model or bootstrap execution."""
import csv, json, math, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))
with (ROOT/'saved_results/four_class/PER_SEED_ANALYSIS.json').open() as f: seeds=json.load(f)
with (ROOT/'saved_results/three_class/THREE_CLASS_ETAS_RESULTS_20261021.json').open() as f: three=json.load(f)
expected={'E0':.382466,'E1':.375634,'E2':.392549,'E3':.388164,'SA':.367752,'ST':.363966}
assert len(seeds)==30
for model,value in expected.items():
    rows=[r for r in seeds if r['model']==model]
    assert len(rows)==5 and abs(statistics.mean(r['macro4'] for r in rows)-value)<0.00000051, model
for model,value in [('E2',.51729),('E3',.53925)]:
    assert abs(three['model_summaries'][model]['summary']['macro_f1_three']['mean']-value)<.0000051
points=csv_rows(ROOT/'saved_results/extension/fresh_subset_point_metrics.csv')
intervals=csv_rows(ROOT/'saved_results/extension/paired_block_bootstrap.csv')
get=lambda name:next(r for r in points if r['subset']=='fresh_292' and r['forecast']==name)
ref=get('Cell climatology')
for name in ('E2','E3'):
    point=get(name+' ten-seed ensemble')
    for metric in ('brier','log_loss','average_precision'):
        row=next(r for r in intervals if r['subset']=='fresh_292' and r['block_origins']=='60' and r['forecast']==name+' ensemble' and r['metric']==metric)
        assert math.isclose(float(point[metric])-float(ref[metric]),float(row['point_difference']),abs_tol=1e-12), (name,metric)
        assert float(row['ci95_low']) <= float(row['ci95_high'])
        assert int(row['valid_replicates'])+int(row['undefined_replicates'])==int(row['replicates'])==2000
        print(name,metric,'difference',row['point_difference'],'95% interval',[row['ci95_low'],row['ci95_high']])
for file in ROOT.rglob('*.json'):
    with file.open(encoding='utf-8') as f: json.load(f)
print('PASS: six four-class seed means, two three-class means, six saved point differences, interval order/counts, and JSON parsing.')
print('NOT TESTED: raw forecast scoring, figure reproduction, and bootstrap resampling; their arrays are not included.')
