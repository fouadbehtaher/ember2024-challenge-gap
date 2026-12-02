import sys,glob,json,numpy as np,lightgbm as lgb
from sklearn.metrics import roc_auc_score
def meta(f):
    d=np.load(f);return json.loads(str(d['meta']))
tf=sorted(glob.glob('feat/Win32_train__*.npz'))
Mtr=[];Wtr=[]
n=sum(np.load(f)['X'].shape[0] for f in tf)
Xtr=np.empty((n,2568),np.float32);i=0
for f in tf:
    d=np.load(f);X=d['X'];Xtr[i:i+len(X)]=X;i+=len(X);m=json.loads(str(d['meta']));Mtr+=m;Wtr+=[f.split('__')[1][:10]]*len(m)
Wtr=np.array(Wtr);ytr=np.array([m['label'] for m in Mtr])
cap=600;idx=[];cnt={}
for j,w in enumerate(Wtr):
    cnt[w]=cnt.get(w,0)+1
    if cnt[w]<=cap: idx.append(j)
idx=np.array(idx);Xtr=Xtr[idx];Wtr=Wtr[idx];ytr=ytr[idx]
wk=sorted(set(Wtr));val_w=set(wk[46:]);vm=np.array([w in val_w for w in Wtr])
# challenge set: load once, fixed split
Xcs=[];Mch=[]
for f in sorted(glob.glob('feat/challenge__*.npz')):
    d=np.load(f);Xcs.append(d['X']);Mch+=json.loads(str(d['meta']))
Xc=np.concatenate(Xcs)
frac=float(sys.argv[1]);seed=int(sys.argv[2]) if len(sys.argv)>2 else 0;k=int(frac*len(Xc))
rs=np.random.RandomState(42+seed);perm=rs.permutation(len(Xc))
add,hold=perm[:k],perm[k:]
Xa=np.concatenate([Xtr,Xc[add]]);ya=np.concatenate([ytr,np.ones(k,int)])
vm2=np.concatenate([vm,np.zeros(k,bool)])
clf=lgb.LGBMClassifier(n_estimators=500,learning_rate=0.05,num_leaves=128,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,max_bin=63,random_state=seed,verbose=-1,n_jobs=1)
ntr=int((~vm2).sum())
clf.fit(Xa[:ntr],ya[:ntr],eval_set=[(Xa[ntr:],ya[ntr:])],callbacks=[lgb.early_stopping(40,verbose=False)])
pv=clf.predict_proba(Xa[ntr:])[:,1];yv=ya[ntr:]
thr=np.quantile(pv[yv==0],0.99)
pt=[];yt=[]
for f in sorted(glob.glob('feat/Win32_test__*.npz')):
    d=np.load(f);M=json.loads(str(d['meta']))
    pt.append(clf.predict_proba(d['X'])[:,1]);yt+=[m['label'] for m in M]
pt=np.concatenate(pt);yt=np.array(yt)
ph=clf.predict_proba(Xc[hold])[:,1]
print(json.dumps({'frac_added':frac,'k_added':int(k),'held_out':int(len(hold)),
 'challenge_recall_holdout@0.01':float((ph>=thr).mean()),
 'test_tpr@0.01':float((pt[yt==1]>=thr).mean()),
 'test_fpr@0.01':float((pt[yt==0]>=thr).mean()),
 'test_auc':float(roc_auc_score(yt,pt)),'best_iter':int(clf.best_iteration_ or 500)}),flush=True)
