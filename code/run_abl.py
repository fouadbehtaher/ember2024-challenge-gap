import sys,glob,json,numpy as np,lightgbm as lgb
from sklearn.metrics import roc_auc_score
def meta(f):
    d=np.load(f);return json.loads(str(d['meta']))
def stream(pat):
    for f in sorted(glob.glob(pat)):
        d=np.load(f);yield f.split('__')[1][:10],d['X'],json.loads(str(d['meta']))
tf=sorted(glob.glob('feat/Win32_train__*.npz'))
Mtr=[];Wtr=[]
n=sum(np.load(f)['X'].shape[0] for f in tf)
Xtr=np.empty((n,2568),np.float32);i=0
for f in tf:
    d=np.load(f);X=d['X'];Xtr[i:i+len(X)]=X;i+=len(X);m=json.loads(str(d['meta']));Mtr+=m;Wtr+=[f.split('__')[1][:10]]*len(m)
Wtr=np.array(Wtr);ytr=np.array([m['label'] for m in Mtr])
cap=int(sys.argv[2]);idx=[];cnt={}
for j,w in enumerate(Wtr):
    cnt[w]=cnt.get(w,0)+1
    if cnt[w]<=cap: idx.append(j)
idx=np.array(idx);Xtr=Xtr[idx];Wtr=Wtr[idx];ytr=ytr[idx];Mtr=[Mtr[j] for j in idx]
wk=sorted(set(Wtr));val_w=set(wk[46:]);vm=np.array([w in val_w for w in Wtr])
shas={m['sha'] for m in Mtr}
overlap=sum(m['sha'] in shas for _,_,M in stream('feat/challenge__*.npz') for m in M)
print('train',(~vm).sum(),'val',vm.sum(),'chal overlap',overlap,flush=True)
res={'train_n':int((~vm).sum()),'val_n':int(vm.sum()),'challenge_train_overlap':overlap,'seeds':[]}
def predict(clf):
    pt=[];yt=[];Wt=[];pc=[];Mc=[]
    for w,X,M in stream('feat/Win32_test__*.npz'):
        pt.append(clf.predict_proba(X)[:,1]);yt+=[m['label'] for m in M];Wt+=[w]*len(M)
    for w,X,M in stream('feat/challenge__*.npz'):
        pc.append(clf.predict_proba(X)[:,1]);Mc+=M
    return np.concatenate(pt),np.array(yt),np.array(Wt),np.concatenate(pc),Mc
import sys
G={'meta':[(0,7),(696,770),(2405,2439),(2439,2472),(2472,2480),(2480,2568)],'bytehist':[(7,263)],'byteentropy':[(263,519)],'strings':[(519,696)],'section':[(770,994)],'imports':[(994,2276)],'exports':[(2276,2405)],'none':[]}
drop=sys.argv[3];mask=np.ones(2568,bool)
for a,b in G[drop]: mask[a:b]=False
Xtr=np.ascontiguousarray(Xtr[:,mask])
class W:
    def __init__(s,c):s.c=c
    def predict_proba(s,X):return s.c.predict_proba(X[:,mask])
for seed in (int(sys.argv[1]),):
    clf=lgb.LGBMClassifier(n_estimators=500,learning_rate=0.05,num_leaves=128,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,max_bin=63,random_state=seed,verbose=-1,n_jobs=1)
    ntr=int((~vm).sum());clf.fit(Xtr[:ntr],ytr[:ntr],eval_set=[(Xtr[ntr:],ytr[ntr:])],callbacks=[lgb.early_stopping(40,verbose=False)])
    pv=clf.predict_proba(Xtr[ntr:])[:,1];pt,yte,Wte,pc,Mch=predict(W(clf))
    r={'dropped':drop,'seed':seed,'best_iter':int(clf.best_iteration_ or 600),'test_auc':float(roc_auc_score(yte,pt))}
    for fpr in (0.01,0.001):
        thr=np.quantile(pv[ytr[vm]==0],1-fpr)
        r[f'thr@{fpr}']=float(thr)
        r[f'test_fpr@{fpr}']=float((pt[yte==0]>=thr).mean())
        r[f'test_tpr@{fpr}']=float((pt[yte==1]>=thr).mean())
        r[f'challenge_recall@{fpr}']=float((pc>=thr).mean())
        r[f'weekly_tpr@{fpr}']={w:float((pt[(Wte==w)&(yte==1)]>=thr).mean()) for w in sorted(set(Wte))}
        r[f'weekly_fpr@{fpr}']={w:float((pt[(Wte==w)&(yte==0)]>=thr).mean()) for w in sorted(set(Wte))}
    # challenge by week and by packer
    thr=r['thr@0.01'];pk={}
    for p,s in zip([m['packer'] for m in Mch],pc>=thr):
        pk.setdefault((','.join(sorted(p)) if isinstance(p,list) else p) or 'none',[]).append(bool(s))
    r['challenge_by_packer@0.01']={k:[len(v),float(np.mean(v))] for k,v in sorted(pk.items(),key=lambda kv:-len(kv[1]))[:12]}
    fam={}
    for m,s in zip(Mch,pc>=thr): fam.setdefault(str(m['family'] or 'none'),[]).append(bool(s))
    r['challenge_by_family@0.01']={k:[len(v),float(np.mean(v))] for k,v in sorted(fam.items(),key=lambda kv:-len(kv[1]))[:12]}
    r['challenge_mean_score']=float(pc.mean())
    res['seeds'].append(r);print(seed,{k:v for k,v in r.items() if not isinstance(v,dict)},flush=True)
    if seed==0:
        imp=clf.booster_.feature_importance('gain');res['top_feature_idx']=[int(i) for i in np.argsort(-imp)[:15]]
json.dump(res,open(f'abl_{drop}.json','w'),indent=1)
