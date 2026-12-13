from pathlib import Path
import json
import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             f1_score, recall_score, precision_score)
from train import load, CAT, NUM
from model import NetworkDefender

ROOT = Path(__file__).resolve().parent

def probabilities(model, data):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(data))).numpy()

def main():
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x, y = load(ROOT / 'data/KDDTrain.txt')
    xt, yt = load(ROOT / 'data/KDDTest.txt')
    xtr, xv, ytr, yv = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    prep = ColumnTransformer([('num', StandardScaler(), NUM), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])
    a = prep.fit_transform(xtr).astype(np.float32)
    b = prep.transform(xv).astype(np.float32)
    c = prep.transform(xt).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(a), torch.from_numpy(ytr)), batch_size=512, shuffle=True)
    model = NetworkDefender(a.shape[1])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.5 * float((ytr == 0).sum()) / float((ytr == 1).sum())))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=.5, patience=3)
    out = ROOT / 'artifacts_v2'; out.mkdir(exist_ok=True)
    best = float('inf'); stale = 0
    for epoch in range(1, 51):
        model.train(); total = 0.
        for xb, yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(torch.from_numpy(b)), torch.from_numpy(yv)).item()
        scheduler.step(val)
        print(f'Epoch {epoch:02d}/50 | Train loss: {total/len(a):.4f} | Validation loss: {val:.4f}', flush=True)
        if val < best - 1e-5:
            best = val; stale = 0
            torch.save({'input_dim': a.shape[1], 'state_dict': model.state_dict()}, out/'model.pt')
        else:
            stale += 1
            if stale >= 10:
                print('Early stopping'); break
    saved = torch.load(out/'model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict'])
    pv = probabilities(model, b)
    # Choose threshold on validation only; F2 prioritizes recall over precision.
    candidates = []
    for t in np.linspace(.05, .95, 91):
        pred = pv >= t
        p = precision_score(yv, pred, zero_division=0)
        r = recall_score(yv, pred, zero_division=0)
        f2 = 5*p*r/(4*p+r) if 4*p+r else 0.
        candidates.append((f2, p, float(t)))
    _, _, threshold = max(candidates)
    saved['threshold'] = threshold
    torch.save(saved, out/'model.pt')
    pred = (probabilities(model, c) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0,1]).ravel()
    metrics = {'accuracy': accuracy_score(yt,pred), 'f1_attack': f1_score(yt,pred,zero_division=0), 'recall_attack': recall_score(yt,pred,zero_division=0), 'precision_attack': precision_score(yt,pred,zero_division=0), 'false_positive_rate': float(fp/max(1,fp+tn)), 'threshold': threshold, 'confusion_matrix': [[int(tn),int(fp)],[int(fn),int(tp)]]}
    print('\nTEST RESULTS\n'+classification_report(yt,pred,labels=[0,1],target_names=['Normal','Attack'],zero_division=0))
    print(json.dumps(metrics, indent=2))
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    joblib.dump(prep, out/'preprocessor.joblib')
    old = ROOT/'artifacts/metrics.json'
    if old.exists():
        m = json.loads(old.read_text(encoding='utf-8'))
        tn1, fp1 = m['confusion_matrix'][0]; fn1, tp1 = m['confusion_matrix'][1]
        print('\nCOMPARISON V1 -> V2 (same test dataset)')
        for key, v in [('accuracy',m['accuracy']),('f1_attack',m['f1_attack']),('recall_attack',tp1/max(1,tp1+fn1)),('false_positive_rate',fp1/max(1,fp1+tn1))]:
            print(f'{key}: {v:.2%} -> {metrics[key]:.2%}')
    print('Saved in:', out)

if __name__ == '__main__':
    main()
