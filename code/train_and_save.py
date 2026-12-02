"""Train the baseline detector (seed 0) on the extracted EMBER2024 features and
save the LightGBM booster to models/model_seed0.txt.

Mirrors code/run.py exactly (same split, same hyperparameters); only adds
booster persistence. Expects ./feat/ produced by code/extract.py.
"""
import glob, json, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score

tf = sorted(glob.glob('feat/Win32_train__*.npz'))
Mtr, Wtr = [], []
n = sum(np.load(f)['X'].shape[0] for f in tf)
Xtr = np.empty((n, 2568), np.float32); i = 0
for f in tf:
    d = np.load(f); X = d['X']; Xtr[i:i+len(X)] = X; i += len(X)
    Mtr += json.loads(str(d['meta'])); Wtr += [f.split('__')[1][:10]] * len(json.loads(str(d['meta'])))
Wtr = np.array(Wtr); ytr = np.array([m['label'] for m in Mtr])
wk = sorted(set(Wtr)); val_w = set(wk[46:]); vm = np.array([w in val_w for w in Wtr])

clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=128,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                         max_bin=63, random_state=0, verbose=-1, n_jobs=1)
ntr = int((~vm).sum())
clf.fit(Xtr[:ntr], ytr[:ntr], eval_set=[(Xtr[ntr:], ytr[ntr:])],
        callbacks=[lgb.early_stopping(40, verbose=False)])
import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'model_seed0.txt')
clf.booster_.save_model(out)

# quick self-check against the recorded seed-0 metrics
pv = clf.predict_proba(Xtr[ntr:])[:, 1]
thr = np.quantile(pv[ytr[vm] == 0], 0.99)
pt, yt = [], []
for f in sorted(glob.glob('feat/Win32_test__*.npz')):
    d = np.load(f); pt.append(clf.predict_proba(d['X'])[:, 1])
    yt += [m['label'] for m in json.loads(str(d['meta']))]
pt = np.concatenate(pt); yt = np.array(yt)
pc = []
for f in sorted(glob.glob('feat/challenge__*.npz')):
    d = np.load(f); pc.append(clf.predict_proba(d['X'])[:, 1])
pc = np.concatenate(pc)
print(json.dumps({'test_auc': float(roc_auc_score(yt, pt)),
                  'test_tpr@0.01': float((pt[yt == 1] >= thr).mean()),
                  'test_fpr@0.01': float((pt[yt == 0] >= thr).mean()),
                  'challenge_recall@0.01': float((pc >= thr).mean()),
                  'best_iter': int(clf.best_iteration_ or 500)}))
