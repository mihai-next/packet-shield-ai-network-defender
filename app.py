from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from model import NetworkDefender

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Packet & Shield – AI Network Defender', page_icon='🛡️', layout='wide')
st.title('🛡️ Packet & Shield – AI Network Defender')
st.caption('Prototip educațional | PyTorch | NSL-KDD | Analiză offline')

@st.cache_resource
def resources():
    saved = torch.load(ROOT/'artifacts/model.pt', map_location='cpu', weights_only=True)
    net = NetworkDefender(saved['input_dim'])
    net.load_state_dict(saved['state_dict'])
    net.eval()
    return net, joblib.load(ROOT/'artifacts/preprocessor.joblib')

try:
    net, prep = resources()
    metrics = json.loads((ROOT/'artifacts/metrics.json').read_text(encoding='utf-8'))
except Exception as exc:
    st.error(f'Nu pot încărca modelul: {exc}')
    st.stop()

tn, fp = metrics['confusion_matrix'][0]
fn, tp = metrics['confusion_matrix'][1]
a,b,c,d = st.columns(4)
a.metric('Acuratețe test', f"{metrics['accuracy']:.2%}")
b.metric('F1 atac', f"{metrics['f1_attack']:.2%}")
c.metric('Atacuri detectate', f'{tp/(tp+fn):.2%}' if tp+fn else 'N/A')
d.metric('Alerte false', f'{fp/(tn+fp):.2%}' if tn+fp else 'N/A')
st.subheader('Evaluarea modelului antrenat')
st.dataframe(pd.DataFrame([[tn,fp],[fn,tp]], index=['Real: normal','Real: atac'], columns=['Prezicere: normal','Prezicere: atac']), width='stretch')
st.divider()
st.subheader('Analizează date de rețea')
st.info('Alege datele de test existente sau încarcă un fișier NSL-KDD fără antet, cu 41 sau 43 de coloane. Nu este compatibil direct cu fișiere PCAP sau CSV arbitrare.')
source = st.radio('Sursa datelor', ['KDDTest.txt (test existent)', 'Încarcă fișier'], horizontal=True)
upload = st.file_uploader('Fișier TXT sau CSV', type=['txt','csv']) if source == 'Încarcă fișier' else None
if st.button('Analizează traficul', type='primary'):
    try:
        if source == 'Încarcă fișier' and upload is None:
            raise ValueError('Selectează un fișier înainte de analiză.')
        data = pd.read_csv(upload if upload is not None else ROOT/'data/KDDTest.txt', header=None)
        if data.shape[1] not in (41,43) or data.empty:
            raise ValueError('Fișierul trebuie să aibă 41 sau 43 de coloane și cel puțin un rând.')
        x = data.iloc[:, :41].copy()
        for col in [i for i in range(41) if i not in (1,2,3)]:
            x[col] = pd.to_numeric(x[col], errors='raise')
        encoded = prep.transform(x).astype(np.float32)
        if not np.isfinite(encoded).all():
            raise ValueError('Datele conțin valori lipsă sau infinite.')
        with torch.inference_mode():
            scores = torch.sigmoid(net(torch.from_numpy(encoded))).numpy()
        pred = scores >= .5
        result = pd.DataFrame({'Rand': np.arange(1,len(x)+1), 'Protocol': x[1], 'Serviciu': x[2], 'Clasificare AI': np.where(pred,'Suspect','Normal'), 'Scor model': scores.round(4)})
        if data.shape[1] == 43:
            result['Eticheta reala'] = data[41].astype(str)
        st.session_state['result'] = result
    except Exception as exc:
        st.session_state.pop('result', None)
        st.error(f'Analiza a eșuat: {exc}')
if 'result' in st.session_state:
    result = st.session_state['result']
    counts = result['Clasificare AI'].value_counts().reindex(['Normal','Suspect'],fill_value=0)
    a,b,c = st.columns(3)
    a.metric('Înregistrări analizate',len(result)); b.metric('Normale',int(counts['Normal'])); c.metric('Suspecte',int(counts['Suspect']))
    st.bar_chart(counts)
    only = st.checkbox('Afișează numai înregistrările suspecte')
    st.dataframe(result[result['Clasificare AI']=='Suspect'] if only else result, width='stretch')
    st.download_button('Descarcă raportul CSV', result.to_csv(index=False).encode('utf-8-sig'), 'raport_analiza.csv', 'text/csv')
st.caption('Scorurile nu sunt probabilități calibrate. Modelul folosește un set de date istoric; nu înlocuiește un IDS de producție și nu monitorizează rețeaua în timp real.')

