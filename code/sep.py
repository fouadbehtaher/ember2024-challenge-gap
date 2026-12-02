import glob,json,numpy as np,lightgbm as lgb
from sklearn.metrics import roc_auc_score
def load(pat, malware_only=False):
    Xs,ys,ws=[],[],[]
    for f in sorted(glob.glob(pat)):
        d=np.load(f);M=json.loads(str(d['meta']))
        y=np.array([m['label'] for m in M])
        if malware_only:
            k=y==1;X,y=X if False else d['X'][k],y[k]
        else:
            X=d['X']
        Xs.append(X);ys.append(y);ws+=[f.split('__')[1][:10]]*len(y)
    return np.concatenate(Xs),np.concatenate(ys),np.array(ws)
Xc,_,_=load('feat/challenge__*.npz')            # challenge set, all malware
Xt,yt,wt=load('feat/Win32_test__*.npz',True)   # ordinary test-period malware only
print('challenge',Xc.shape,'ordinary',Xt.shape,flush=True)
res=[]
rng=np.random.RandomState(7)
for rep in range(3):
    idx=rng.choice(len(Xt),len(Xc),replace=False)
    X=np.concatenate([Xc,Xt[idx]]);y=np.array([1]*len(Xc)+[0]*len(Xc))
    g=np.random.RandomState(rep).permutation(len(X))
    ntr=int(0.8*len(X));tr,te=g[:ntr],g[ntr:]
    clf=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=64,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,max_bin=63,random_state=rep,verbose=-1,n_jobs=1)
    clf.fit(X[tr],y[tr])
    p=clf.predict_proba(X[te])[:,1]
    a=roc_auc_score(y[te],p);res.append(a)
    acc=((p>=0.5).astype(int)==y[te]).mean()
    print(f'rep{rep} AUC={a:.4f} acc={acc:.4f}',flush=True)
print('MEAN_AUC',round(float(np.mean(res)),4),'SD',round(float(np.std(res)),4))
json.dump({'aucs':res,'mean':float(np.mean(res)),'sd':float(np.std(res)),'n_challenge':int(len(Xc)),'n_ordinary_pool':int(len(Xt))},open('sep_challenge_vs_ordinary.json','w'),indent=1)
