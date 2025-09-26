
import argparse, joblib, yfinance as yf, optuna, os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import lightgbm as lgb
from ml.feature_engineering import make_features

def objective(trial, X, y):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 800),
        'learning_rate': trial.suggest_loguniform('learning_rate', 0.01, 0.2),
        'num_leaves': trial.suggest_int('num_leaves', 16, 128),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100)
    }
    clf = lgb.LGBMClassifier(**params)
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', clf)])
    tscv = TimeSeriesSplit(n_splits=5)
    return cross_val_score(pipe, X, y, cv=tscv, scoring='accuracy').mean()

def run_tune(ticker, horizon, trials, out):
    yf_t = ticker if '.' in ticker else ticker + '.NS'
    df = yf.download(yf_t, period='4y')
    X,y,_ = make_features(df, horizon=horizon)
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda tr: objective(tr, X, y), n_trials=trials)
    best = study.best_params
    clf = lgb.LGBMClassifier(**best)
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', clf)])
    pipe.fit(X, y)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(pipe, out)
    print('Saved tuned model to', out)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--ticker', required=True); ap.add_argument('--horizon', type=int, default=3); ap.add_argument('--trials', type=int, default=30); ap.add_argument('--out', default='models/model_lgb.pkl')
    args = ap.parse_args(); run_tune(args.ticker, args.horizon, args.trials, args.out)
