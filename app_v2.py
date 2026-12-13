from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from model import NetworkDefender

ROOT = Path(__file__).resolve().parent
VERSIONS = {'V1': 'artifacts', 'V2': 'artifacts_v2'}
st.set_page_config(page_title='Packet & Shield | AI Network Defender 2.0', page_icon='🛡️', layout='wide')
lang = st.sidebar.radio('Limba / Language', ['Română', 'English'])
def tr(ro, en):
    return ro if lang == 'Română' else en

st.markdown('''<style>
[data-testid="stMetric"] {border:1px solid #53677d55; border-radius:12px; padding:16px;}
</style>''', unsafe_allow_html=True)
st.title('🛡️ Packet & Shield – AI Network Defender 2.0')
st.caption(tr('Laborator de securitate | PyTorch • NSL-KDD • Analiză offline', 'Security lab | PyTorch • NSL-KDD • Offline analysis'))

@st.cache_resource
def resources(version, stamp):
    folder = ROOT / VERSIONS[version]
    saved = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    net = NetworkDefender(saved['input_dim'])
    net.load_state_dict(saved['state_dict'])
    net.eval()
    return net, joblib.load(folder / 'preprocessor.joblib'), float(saved.get('threshold', .5))

def divide(a, b):
    return a / b if b else 0.0

def summarize(cm):
    tn, fp = map(int, cm[0]); fn, tp = map(int, cm[1])
    return {'accuracy': divide(tn+tp, tn+tp+fp+fn), 'f1': divide(2*tp, 2*tp+fp+fn),
            'recall': divide(tp, tp+fn), 'precision': divide(tp, tp+fp),
            'fpr': divide(fp, fp+tn), 'missed': fn, 'false_alarms': fp}

def load_metrics(version):
    return json.loads((ROOT / VERSIONS[version] / 'metrics.json').read_text(encoding='utf-8-sig'))

version = st.sidebar.selectbox(tr('Model activ', 'Active model'), ['V2', 'V1'])
try:
    folder = ROOT / VERSIONS[version]
    stamp = tuple((folder / f).stat().st_mtime_ns for f in ('model.pt','preprocessor.joblib'))
    net, prep, default_threshold = resources(version, stamp)
    metrics = load_metrics(version)
except Exception as exc:
    st.error(tr('Nu pot încărca modelul: ', 'Cannot load model: ') + str(exc)); st.stop()
threshold = st.sidebar.slider(tr('Prag de detectare', 'Detection threshold'), 0.01, 0.99, round(default_threshold, 2), 0.01, key=f'threshold_{version}')
st.sidebar.caption(tr('Pragul salvat: ', 'Saved threshold: ') + f'{default_threshold:.2f}')
st.sidebar.info(tr('Un prag mai mic poate detecta mai multe atacuri, dar poate crește alertele false.', 'A lower threshold may detect more attacks but increase false alarms.'))

labels = {'accuracy': tr('Acuratețe', 'Accuracy'), 'f1': tr('Scor F1 atac', 'Attack F1'), 'recall': tr('Atacuri detectate', 'Attack recall'), 'precision': tr('Precizia alertelor', 'Alert precision'), 'fpr': tr('Rată alerte false', 'False positive rate')}
base = summarize(metrics['confusion_matrix'])
st.subheader(tr('Evaluare salvată – setul de test', 'Saved evaluation – test set'))
st.caption(tr('Indicatorii de aici folosesc pragul original al modelului, nu pragul ales în bara laterală.', 'These metrics use the original model threshold, not the sidebar threshold.'))
for col, k in zip(st.columns(5), labels):
    col.metric(labels[k], f'{base[k]:.2%}')
compare = {}
for v in VERSIONS:
    try:
        compare[v] = summarize(load_metrics(v)['confusion_matrix'])
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f'{v}: {exc}')
if len(compare) == 2:
    st.subheader(tr('Comparație V1 / V2', 'V1 / V2 comparison'))
    table = pd.DataFrame({v: {labels[k]: 100*m[k] for k in labels} for v,m in compare.items()})
    st.bar_chart(table, y_label='%')
    st.dataframe(table.round(2), width='stretch')
    st.caption(tr('La rata alertelor false, o valoare mai mică este mai bună.', 'For false positive rate, lower is better.'))

normal, attack = tr('Normal','Normal'), tr('Atac','Attack')
def matrix_view(cm):
    st.dataframe(pd.DataFrame(cm, index=[tr('Real: normal','Actual: normal'),tr('Real: atac','Actual: attack')], columns=[tr('Prezise: normal','Predicted: normal'),tr('Prezise: atac','Predicted: attack')]), width='stretch')
with st.expander(tr('Matrice de confuzie – evaluarea salvată', 'Confusion matrix – saved evaluation')):
    matrix_view(metrics['confusion_matrix'])

st.divider()
st.subheader(tr('Analiză de securitate', 'Security analysis'))
source = st.radio(tr('Sursa datelor', 'Data source'), ['test', 'upload'], format_func=lambda x: 'KDDTest.txt' if x == 'test' else tr('Încarcă fișier', 'Upload file'), horizontal=True)
upload = st.file_uploader(tr('Fișier NSL-KDD TXT/CSV fără antet (41 sau 43 coloane)', 'Headerless NSL-KDD TXT/CSV (41 or 43 columns)'), type=['txt','csv']) if source == 'upload' else None
st.caption(tr('Nu acceptă PCAP sau CSV arbitrar. Maximum 250.000 de rânduri.', 'No PCAP or arbitrary CSV support. Maximum 250,000 rows.'))
source_id = ('test', (ROOT/'data/KDDTest.txt').stat().st_mtime_ns if (ROOT/'data/KDDTest.txt').exists() else None) if source == 'test' else ('upload', hashlib.sha256(upload.getvalue()).hexdigest() if upload else None)
key = (version, stamp, threshold, source_id)
if st.button(tr('Analizează traficul', 'Analyze traffic'), type='primary'):
    st.session_state.pop('analysis_v2', None)
    try:
        if source == 'upload' and upload is None:
            raise ValueError(tr('Selectează un fișier.', 'Select a file.'))
        data = pd.read_csv(upload if source == 'upload' else ROOT/'data/KDDTest.txt', header=None, nrows=250001)
        if data.empty or data.shape[1] not in (41,43) or len(data)>250000:
            raise ValueError(tr('Format sau dimensiune neacceptată.', 'Unsupported format or size.'))
        x = data.iloc[:,:41].copy()
        for c in range(41):
            if c not in (1,2,3): x[c] = pd.to_numeric(x[c], errors='raise')
        if x.isna().any().any(): raise ValueError(tr('Valori lipsă.', 'Missing values.'))
        chunks = []
        with st.spinner(tr('Modelul analizează datele…', 'Model is analyzing data…')):
            with torch.inference_mode():
                for start in range(0,len(x),8192):
                    encoded = prep.transform(x.iloc[start:start+8192]).astype(np.float32)
                    if not np.isfinite(encoded).all(): raise ValueError('Non-finite features')
                    chunks.append(torch.sigmoid(net(torch.from_numpy(encoded))).numpy().reshape(-1))
        scores = np.concatenate(chunks)
        pred = scores >= threshold
        result = pd.DataFrame({'row': np.arange(1,len(x)+1), 'protocol': x[1], 'service': x[2], 'suspect': pred, 'score': scores})
        cm = None
        if data.shape[1] == 43:
            result['actual_label'] = data[41].astype(str)
            actual = result['actual_label'].str.strip().str.rstrip('.').str.lower().ne('normal').to_numpy()
            cm = [[int((~actual & ~pred).sum()), int((~actual & pred).sum())], [int((actual & ~pred).sum()), int((actual & pred).sum())]]
        st.session_state['analysis_v2'] = (key, result, cm)
    except Exception as exc:
        st.error(tr('Analiza a eșuat: ', 'Analysis failed: ') + str(exc))

stored = st.session_state.get('analysis_v2')
if stored is not None and stored[0] == key:
    _, result, cm = stored
    count = int(result.suspect.sum())
    st.subheader(tr('Rezultatul analizei curente', 'Current analysis results'))
    a,b,c = st.columns(3)
    a.metric(tr('Înregistrări', 'Records'), len(result)); b.metric(normal,len(result)-count); c.metric(tr('Suspecte','Suspicious'),count)
    st.bar_chart(pd.Series({normal:len(result)-count,tr('Suspecte','Suspicious'):count}))
    if cm is not None:
        current = summarize(cm)
        for col,k in zip(st.columns(5),labels): col.metric(labels[k],f'{current[k]:.2%}')
        matrix_view(cm)
    st.caption(tr('Prioritate orientativă după scorul modelului, nu gravitatea reală a unui atac.', 'Illustrative priority based on model score, not actual attack severity.'))
    display = result.copy()
    display['priority'] = np.where(~display.suspect, tr('Normal','Normal'), np.where(display.score>=max(.9,threshold),tr('Ridicată','High'),tr('De verificat','Review')))
    display['suspect'] = np.where(display.suspect,tr('Suspect','Suspicious'),normal)
    display['score'] = display.score.round(4)
    display['model'] = version; display['threshold'] = threshold
    display = display.rename(columns={'row':tr('Rând','Row'),'protocol':tr('Protocol','Protocol'),'service':tr('Serviciu','Service'),'suspect':tr('Clasificare AI','AI classification'),'score':tr('Scor model','Model score'),'priority':tr('Prioritate','Priority'),'actual_label':tr('Etichetă reală','Actual label')})
    only = st.checkbox(tr('Numai înregistrările suspecte','Suspicious records only'))
    st.dataframe(display[result.suspect] if only else display, width='stretch')
    st.download_button(tr('Descarcă raportul CSV','Download CSV report'), display.to_csv(index=False).encode('utf-8-sig'), f'packet_shield_{version}.csv','text/csv')
elif stored is not None:
    st.info(tr('Setările s-au schimbat. Rulează analiza din nou.', 'Settings changed. Run analysis again.'))
st.caption(tr('Scorurile nu sunt probabilități calibrate. Prototip educațional, nu IDS de producție. Nu monitorizează rețeaua în timp real.', 'Scores are not calibrated probabilities. Educational prototype, not a production IDS. No real-time monitoring.'))
