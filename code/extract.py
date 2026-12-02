import sys,json,os,numpy as np,thrember
from remotezip import RemoteZip
BASE="https://huggingface.co/datasets/joyce8/EMBER2024/resolve/main/"
N={"Win32_train":1150,"Win32_test":3000,"challenge":None}
ex=thrember.PEFeatureExtractor()
for part,n in N.items():
    z=RemoteZip(BASE+part+".zip")
    for info in z.infolist():
        out=f"feat/{part}__{info.filename.split('_')[0]}.npz"
        if os.path.exists(out): continue
        X=[];meta=[]
        with z.open(info) as f:
            for i,line in enumerate(f):
                if n and i>=n: break
                r=json.loads(line)
                X.append(ex.process_raw_features(r).astype(np.float32))
                meta.append(dict(sha=r['sha256'],label=r['label'],family=r.get('family'),packer=r.get('packer'),fsd=r['first_submission_date'],week=r.get('week_id'),dr=r.get('detection_ratio')))
        np.savez_compressed(out,X=np.stack(X),meta=json.dumps(meta))
        print(out,len(X),flush=True)
