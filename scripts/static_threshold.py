"""Calibrated static thresholds from out-of-fold validation errors, compared with the dynamic threshold.

For each channel the threshold is a quantile (0.99, 0.999) or the maximum of the smoothed errors on
the clean validation folds. Fixed in advance; the test split is used only for reporting.
Usage: python scripts/static_threshold.py ewma forecast-ridge
"""
import sys
import warnings

warnings.filterwarnings('ignore')


from pathlib import Path

import numpy as np

from telwatch.data import list_channels, load_channel
from telwatch.detectors import ewma, make_detector
from telwatch.metrics import Counts, event_counts
from telwatch.pipeline import FOLD_CUTS
from telwatch.thresholding import ThresholdConfig, _runs, detect

D=Path('data');cfg=ThresholdConfig()
names=sys.argv[1:]
res={n:{q:Counts() for q in (0.99,0.999,1.0)} for n in names}
base={n:Counts() for n in names}
for cid in list_channels(D):
    ch=load_channel(cid,D);n=len(ch.train_values);cuts=[int(n*c) for c in FOLD_CUTS]+[n]
    for name in names:
        oof=[]
        for k in range(2):
            lo,hi=cuts[k],cuts[k+1]
            if hi-lo<40: continue
            d=make_detector(name).fit(ch.train_values[:lo],ch.train_cmds[:lo])
            ctx=min(200,lo);s=d.score(ch.train_values[lo-ctx:hi],ch.train_cmds[lo-ctx:hi])[ctx:]
            oof.append(ewma(s,cfg.smooth_span))
        oof=np.concatenate(oof)
        d=make_detector(name).fit(ch.train_values,ch.train_cmds)
        e=ewma(d.score(ch.test_values,ch.test_cmds),cfg.smooth_span)
        base[name]=base[name]+event_counts(detect(d.score(ch.test_values,ch.test_cmds),cfg)[2],ch.anomalies)
        for q in res[name]:
            thr=np.quantile(oof,q) if q<1 else oof.max()
            runs=[(s,t) for s,t in _runs(e>thr) if t-s+1>=cfg.min_run]
            res[name][q]=res[name][q]+event_counts(runs,ch.anomalies)
for n in names:
    print(n,'dynamic',base[n].as_dict())
    for q,c in res[n].items(): print('  q',q,c.as_dict())
import json

Path('reports/static_threshold.json').write_text(json.dumps({n:{'dynamic':base[n].as_dict(),**{f'q{q}':c.as_dict() for q,c in res[n].items()}} for n in names},indent=1))
