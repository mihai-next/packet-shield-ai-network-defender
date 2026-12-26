# Packet & Shield – AI Network Defender

Educational network intrusion detection prototype built with Python, PyTorch, scikit-learn, Streamlit and FastAPI.

🌐 Project page with screenshots (in Romanian): [mihaitech.ro](https://mihaitech.ro/detectare-atacuri-ai.html)

## English

The project classifies historical NSL-KDD network connection records as normal or suspicious. It includes two trained neural-network configurations, a local interactive dashboard and a REST API.

### Results

Both versions were evaluated on the same 22,544-record test dataset.

| Metric | V1 | V2 |
|---|---:|---:|
| Accuracy | 78.81% | 81.84% |
| Attack F1 | 78.52% | 81.53% |
| Attack recall | 68.00% | 70.44% |
| False positive rate | 6.90% | 3.11% |

V2 detected 9,040 attack records, missed 3,793 and produced 302 false positives. Its validation-selected threshold is 0.33. These scores are not calibrated probabilities. Repeated evaluation on the same historical test set is not independent confirmation of generalization.

### Architecture

NSL-KDD records → preprocessing (standard scaling and one-hot encoding) → PyTorch neural network → binary classification → Streamlit dashboard / FastAPI REST API.

### Local setup (Windows PowerShell)

Use Python 3.12. From the repository directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If installation of PyTorch fails, consult https://pytorch.org/get-started/locally/ for the appropriate CPU or GPU installation command.

Obtain the NSL-KDD training and test files from an authorized dataset source, and place them in `data/KDDTrain.txt` and `data/KDDTest.txt` (43 columns, no header). Data and trained binary artifacts are intentionally not included in the repository. Generate them locally:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe train_v2.py
```

Start the dashboard and API in separate PowerShell windows:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_v2.py --server.address 127.0.0.1 --server.port 8502
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Dashboard: http://127.0.0.1:8502 — API documentation: http://127.0.0.1:8000/docs

### Limitations and future work

Offline educational prototype, not a production IDS. NSL-KDD is historical and does not establish effectiveness against modern attacks. No live packet capture. API prediction testing and Docker deployment require further verification. Future work: independent modern datasets, better attack recall, calibration, automated tests and containerization.

---

## Română

Prototip educațional de detectare a intruziunilor în rețea, bazat pe Python și PyTorch. Clasifică înregistrările istorice NSL-KDD în trafic normal sau suspect. Include două versiuni ale modelului, interfață Streamlit și API REST local cu FastAPI.

Versiunea 2 a crescut acuratețea de la 78,81% la 81,84%, scorul F1 de la 78,52% la 81,53% și rata de detectare a atacurilor de la 68% la 70,44%. Rata alertelor false a scăzut de la 6,90% la 3,11%. Rezultatele provin din același set de test cu 22.544 de înregistrări.

Pentru instalare, urmează comenzile din secțiunea Local setup. Datele și modelele binare nu sunt publicate; modelele se generează local cu scripturile de antrenare.

**Limitări:** analiza este offline, setul de date este istoric, iar aplicația nu înlocuiește un IDS de producție. Docker și verificarea completă a predicțiilor API rămân etape ulterioare.

🌐 Pagina proiectului, cu imagini: [mihaitech.ro/detectare-atacuri-ai](https://mihaitech.ro/detectare-atacuri-ai.html)

Autor: Mihai Emil Laposi · [mihaitech.ro](https://mihaitech.ro)
