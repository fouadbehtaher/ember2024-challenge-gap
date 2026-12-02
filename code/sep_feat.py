import glob,json,numpy as np,lightgbm as lgb
def load(pat, malware_only=False):
    Xs,ys=[],[],
    for f in sorted(glob.glob(pat)):
        d=np.load(f);M=json.loads(str(d['meta']));y=np.array([m['label'] for m in M])
        if malware_only: k=y==1;X,y=d['X'][k],y[k]
        else: X=d['X']
        Xs.append(X);ys.append(y)
    return np.concatenate(Xs),np.concatenate(ys)
Xc,_=load('feat/challenge__*.npz');Xt,_=load('feat/Win32_test__*.npz',True)
rng=np.random.RandomState(7);idx=rng.choice(len(Xt),len(Xc),replace=False)
X=np.concatenate([Xc,Xt[idx]]);y=np.array([1]*len(Xc)+[0]*len(Xc))
clf=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=64,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,max_bin=63,random_state=0,verbose=-1,n_jobs=1)
clf.fit(X,y)
imp=clf.booster_.feature_importance('gain')
groups=[('meta',0,7),('bytehist',7,263),('byteentropy',263,519),('strings',519,696),('general',696,770),('section',770,994),('imports',994,2276),('exports',2276,2405),('data_directories',2405,2439),('rich',2439,2472),('authenticode',2472,2480),('pe_header_tail',2480,2568)]
tot=imp.sum()
print('group importance (% of total gain):')
for name,a,b in sorted(groups,key=lambda g:-imp[g[1]:g[2]].sum()):
    print(f'  {name:16s} {100*imp[a:b].sum()/tot:5.1f}%')
top=np.argsort(-imp)[:10]
print('top single features (idx, group, gain%):')
for i in top:
    g=[n for n,a,b in groups if a<=i<b][0]
    print(f'  {i} {g} {100*imp[i]/tot:.2f}%')
