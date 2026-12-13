from pathlib import Path
from functools import lru_cache
from typing import Literal
import json
import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from model import NetworkDefender

ROOT = Path(__file__).resolve().parent
FOLDERS = {'v1': 'artifacts', 'v2': 'artifacts_v2'}
app = FastAPI(title='Packet & Shield - AI Network Defender', version='2.0')

class PredictionRequest(BaseModel):
    model: Literal['v1', 'v2'] = 'v2'
    records: list[list[float | str]] = Field(min_length=1, max_length=1000)

@lru_cache(maxsize=2)
def resources(version):
    folder = ROOT / FOLDERS[version]
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8-sig'))
    saved = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    net = NetworkDefender(saved['input_dim'])
    net.load_state_dict(saved['state_dict'])
    net.eval()
    return net, joblib.load(folder / 'preprocessor.joblib'), metrics

@app.get('/health')
def health():
    return {'status': 'ok', 'mode': 'offline', 'models': models()}

@app.get('/models')
def models():
    return {v: all((ROOT / f / n).is_file() for n in ('model.pt','metrics.json','preprocessor.joblib')) for v,f in FOLDERS.items()}

@app.get('/metrics')
def metrics(model: Literal['v1','v2'] = 'v2'):
    try:
        return json.loads((ROOT / FOLDERS[model] / 'metrics.json').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        raise HTTPException(503, 'Metrics unavailable')

def classify(version, records):
    if any(len(row) != 41 for row in records):
        raise HTTPException(422, 'Each record must contain exactly 41 NSL-KDD features')
    x = pd.DataFrame(records)
    try:
        for col in range(41):
            x[col] = x[col].astype(str) if col in (1,2,3) else pd.to_numeric(x[col], errors='raise')
        if not np.isfinite(x.drop(columns=[1,2,3]).to_numpy(dtype=float)).all():
            raise ValueError('Non-finite input')
    except (ValueError, TypeError):
        raise HTTPException(422, 'Invalid numeric features')
    try:
        net, prep, m = resources(version)
    except Exception:
        raise HTTPException(503, 'Model unavailable; check local artifacts')
    try:
        encoded = prep.transform(x).astype(np.float32)
        if not np.isfinite(encoded).all():
            raise ValueError('Non-finite encoded input')
    except (ValueError, TypeError):
        raise HTTPException(422, 'Invalid NSL-KDD features')
    with torch.inference_mode():
        scores = torch.sigmoid(net(torch.from_numpy(encoded))).reshape(-1).numpy()
    if not np.isfinite(scores).all():
        raise HTTPException(500, 'Invalid model output')
    threshold = float(m.get('threshold', 0.33 if version == 'v2' else 0.5))
    return {'model': version, 'threshold': threshold, 'count': len(scores), 'predictions': [{'row': i+1, 'classification': 'Suspect' if s >= threshold else 'Normal', 'score': float(s)} for i,s in enumerate(scores)], 'note': 'Scores are not calibrated probabilities. Educational offline prototype.'}

@app.post('/predict')
def predict(request: PredictionRequest):
    return classify(request.model, request.records)

@app.get('/demo')
def demo(model: Literal['v1','v2'] = 'v2', limit: int = 5):
    if not 1 <= limit <= 100:
        raise HTTPException(422, 'Limit must be between 1 and 100')
    try:
        data = pd.read_csv(ROOT / 'data/KDDTest.txt', header=None, nrows=limit)
    except (OSError, ValueError):
        raise HTTPException(503, 'Test dataset unavailable')
    if data.shape[1] != 43 or data.empty:
        raise HTTPException(503, 'Invalid test dataset')
    result = classify(model, data.iloc[:,:41].values.tolist())
    for p, label in zip(result['predictions'], data.iloc[:,41]):
        p['actual_label'] = str(label)
    return result
