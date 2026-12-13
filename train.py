from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from model import NetworkDefender

ROOT = Path(__file__).resolve().parent
CAT = [1, 2, 3]
NUM = [i for i in range(41) if i not in CAT]

def load(path):
    df = pd.read_csv(path, header=None)
    if df.shape[1] != 43:
        raise ValueError(f'{path.name}: expected 43 columns, found {df.shape[1]}')
    x = df.iloc[:, :41].copy()
    y = (df.iloc[:, 41].astype(str).str.strip().str.rstrip('.') != 'normal').astype('float32').to_numpy()
    return x, y

def main():
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x, y = load(ROOT / 'data/KDDTrain.txt')
    xt, yt = load(ROOT / 'data/KDDTest.txt')
    xtr, xv, ytr, yv = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    prep = ColumnTransformer([('num', StandardScaler(), NUM), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])
    a = prep.fit_transform(xtr).astype(np.float32)
    b = prep.transform(xv).astype(np.float32)
    c = prep.transform(xt).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(a), torch.from_numpy(ytr)), batch_size=512, shuffle=True)
    model = NetworkDefender(a.shape[1])
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best = float('inf')
    out = ROOT / 'artifacts'; out.mkdir(exist_ok=True)
    for epoch in range(1, 11):
        model.train(); total = 0.0
        for xb, yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(torch.from_numpy(b)), torch.from_numpy(yv)).item()
        print(f'Epoch {epoch:02d}/10 | Train loss: {total/len(a):.4f} | Validation loss: {val:.4f}', flush=True)
        if val < best:
            best = val
            torch.save({'input_dim': a.shape[1], 'state_dict': model.state_dict()}, out/'model.pt')
    saved = torch.load(out/'model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict']); model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(model(torch.from_numpy(c))) >= 0.5).numpy().astype(int)
    report = classification_report(yt, pred, labels=[0,1], target_names=['Normal','Attack'], zero_division=0)
    print('\nTEST RESULTS\n'+report)
    metrics = {'accuracy': accuracy_score(yt,pred), 'f1_attack': f1_score(yt,pred,zero_division=0), 'confusion_matrix': confusion_matrix(yt,pred,labels=[0,1]).tolist()}
    print(json.dumps(metrics, indent=2))
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    joblib.dump(prep, out/'preprocessor.joblib')
    print('Saved in:', out)

if __name__ == '__main__':
    main()
