
EcoGrow - Advanced Streamlit app (full-strength)
-----------------------------------------------
This package contains the Streamlit app (EcoGrow) and the full ML pipeline. To get best results:
1. Create virtualenv and install: pip install -r requirements.txt
2. Train a model for each ticker/horizon using ml/train.py or use ml/tune_optuna.py for tuning.
3. Optionally use ml/stacking.py to train an ensemble and save artifacts in models/.
4. Deploy to Streamlit Cloud (main file: stocks_on_v5_app.py). Add FMP_API_KEY as a secret.
