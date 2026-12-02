"""Score a Windows PE file with the released baseline model.

Usage: python predict.py path/to/sample.exe [path/to/model.txt]

Static analysis only: the file is parsed with pefile, never executed.
The threshold shipped below is the seed-0 operating point calibrated on the
held-out validation weeks at 1% FPR (thr = 0.8298434, see results/results_seed0.json).
Files scoring >= threshold are flagged malicious by this research detector.

This is a research artifact, not a production AV engine: it misses ~58% of the
EMBER2024 challenge-set malware at this threshold (see README).
"""
import sys, json
import numpy as np
import lightgbm as lgb
import thrember

THR_1PCT_FPR = 0.8298434  # seed-0 validation-calibrated threshold at 1% FPR

def main():
    path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'models/model_seed0.txt'
    bytez = open(path, 'rb').read()
    ex = thrember.PEFeatureExtractor()
    raw = ex.raw_features(bytez)
    X = ex.process_raw_features(raw).astype(np.float32).reshape(1, -1)
    booster = lgb.Booster(model_file=model_path)
    score = float(booster.predict(X)[0])
    print(json.dumps({
        'file': path,
        'sha256': raw['sha256'],
        'score': score,
        'flagged_at_1pct_fpr': bool(score >= THR_1PCT_FPR),
        'threshold': THR_1PCT_FPR,
    }, indent=1))

if __name__ == '__main__':
    main()
