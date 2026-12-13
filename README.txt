Packet & Shield - AI Network Defender
Extract these three files directly into AI-Network-Security, alongside data and .venv.
Run in PowerShell:
cd $HOME\AI-Network-Security
.\.venv\Scripts\python.exe train.py
Input: data/KDDTrain.txt and data/KDDTest.txt (NSL-KDD, 43 columns).
Output: artifacts/model.pt, preprocessor.joblib and metrics.json.
Binary classification: 0 normal, 1 attack. Historical benchmark, not live monitoring.
The official test set is not used for training or model selection.
