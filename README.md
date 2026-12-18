# AI Machine Maintenance — Predictive Failure Detection

An end-to-end machine-learning portfolio project with a Streamlit interface. It estimates machine-failure risk from sensor readings and demonstrates machine-relative rolling-baseline / rolling-deviation features.

> **Dataset note:** `data/raw/sample_machine_data.csv` is synthetic demonstration data created to make the project runnable immediately. It is not real factory telemetry, and its metrics must not be presented as real-world performance. Replace it with a properly documented industrial dataset before making operational or resume claims.

## Features

- Data validation and preprocessing
- Machine-wise rolling baseline and deviation features
- Random Forest classifier with class balancing
- Accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix
- Persisted model using Joblib
- Streamlit single-reading and batch-CSV prediction interface

## Project structure

```text
AI-Machine-Maintenance/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/raw/sample_machine_data.csv
├── models/
└── reports/
```

## 1. Setup (Windows / VS Code)

Open this folder in VS Code. In the terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Train the model

```powershell
python train.py
```

This creates:
- `models/machine_failure_model.pkl`
- `reports/model_metrics.json`

## 3. Run the Streamlit app

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

## 4. Use your own dataset

Replace `data/raw/sample_machine_data.csv` with a properly licensed dataset and update `DATA_PATH` in `train.py`.

Required columns:
- `Machine_ID`
- `Air_Temperature_C`
- `Process_Temperature_C`
- `Rotational_Speed_RPM`
- `Torque_Nm`
- `Tool_Wear_Min`
- `Machine_Failure` (0 = normal, 1 = failure)

Optional:
- `Timestamp` (recommended for chronological rolling features)

Keep one row per machine observation. Sort by timestamp within each machine. Do not include post-failure fields or failure-type labels as predictors; they can leak the target.

## 5. GitHub upload

1. Create a new empty repository on GitHub, e.g. `AI-Machine-Maintenance-Predictive-Failure-Detection`.
2. In VS Code, open the project folder and terminal.
3. Run:

```powershell
git init
git add .
git status
git commit -m "Initial commit: predictive maintenance ML project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/AI-Machine-Maintenance-Predictive-Failure-Detection.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If Git asks you to authenticate, complete the browser sign-in prompt.

### Important Git hygiene

- Do not upload passwords, API keys, `.env` files, or private industrial data.
- Check `git status` before committing.
- If the model file is too large for GitHub, use Git LFS or publish a model download separately. Do not commit confidential datasets.

## Limitations

- The included dataset is synthetic and intended only for testing the code flow.
- Random train/test splitting is a baseline. For deployment, use time-based or machine-based holdouts to test generalization and avoid temporal leakage.
- A false negative can be costly in maintenance. Select a decision threshold using plant-specific failure costs and validation data.
- This project is not a safety system and must not replace inspections or certified maintenance procedures.

## Suggested next improvements

- Time-based validation and threshold tuning
- SHAP-based explanations
- Drift monitoring and scheduled retraining
- FastAPI model-serving endpoint
- Docker deployment and automated tests
