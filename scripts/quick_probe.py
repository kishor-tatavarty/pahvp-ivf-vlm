"""Quick linear probe on the cached frozen features (both compressed to 256 numbers with PCA, so the comparison is fair).
Usage: python quick_probe.py      (needs goldcv/feats_*.npy from linear_probe.py)
"""
import os
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

B = os.environ.get('PAHVP_IVF_ROOT', '/workspace/pahvp-ivf')
d = pd.read_csv(B + '/splits/B_seed0.csv', dtype=str, keep_default_na=False)
d = d[d.role.isin(['train', 'val', 'test'])].reset_index(drop=True)

def lab(v, k):
    v = str(v).strip()
    if v == 'ND': return 3
    try: x = int(float(v))
    except ValueError: return -1
    return x if 0 <= x < k else -1

def qwk(y, p, k):
    O = np.zeros((k, k))
    for a, b in zip(y, p): O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-9)

rows = []
for name, f in [('ConvNeXt eye', 'feats_convnext_imagenet.npy'), ('Qwen eye', 'feats_qwen7b_vision.npy')]:
    X = np.load(B + '/goldcv/' + f)
    for h, k in [('EXP', 5), ('ICM', 4), ('TE', 4)]:
        y = np.array([lab(v, k) for v in d[h]]); ok = y >= 0
        tr, va, te = [(d.role == r).values & ok for r in ['train', 'val', 'test']]
        sc = StandardScaler().fit(X[tr]); pca = PCA(256, random_state=0).fit(sc.transform(X[tr]))
        Z = lambda m: pca.transform(sc.transform(X[m]))
        best = None
        for C in [0.001, 0.01, 0.1, 1]:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(Z(tr), y[tr])
            s = f1_score(y[va], clf.predict(Z(va)), average='macro')
            if best is None or s > best[0]: best = (s, C, clf)
        p, g = best[2].predict(Z(te)), y[te]
        r = dict(eye=name, head=h, C=best[1], acc=round((p == g).mean(), 3))
        if h == 'EXP':
            r['qwk'] = round(qwk(g, p, 5), 3)
        else:
            abc = np.isin(g, [0, 1, 2]); both = abc & np.isin(p, [0, 1, 2])
            r['qwk'] = round(qwk(g[both], p[both], 3), 3); r['Arate'] = round((p[abc] == 0).mean(), 2)
        print(r, flush=True); rows.append(r)

pd.DataFrame(rows).to_csv(B + '/goldcv/quick_probe_results.csv', index=False)
print('\nsaved goldcv/quick_probe_results.csv')
