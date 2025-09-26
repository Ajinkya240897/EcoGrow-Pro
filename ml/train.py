
import argparse, os, joblib, yfinance as yf
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import lightgbm as lgb
from ml.feature_engineering import make_features

def train_model(ticker, horizon, out='models/model_lgb.pkl'):
    yf_t = ticker if '.' in ticker else ticker + '.NS'
    df = yf.download(yf_t, period='4y')
    X,y,_ = make_features(df, horizon=horizon)
    clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.04)
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', clf)])
    tscv = TimeSeriesSplit(n_splits=5)
    scores = cross_val_score(pipe, X, y, cv=tscv, scoring='accuracy', n_jobs=-1)
    print('CV accuracies:', scores, 'mean:', scores.mean())
    pipe.fit(X, y)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(pipe, out)
    print('Saved model to', out)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ticker', required=True); ap.add_argument('--horizon', type=int, default=3); ap.add_argument('--out', default='models/model_lgb.pkl')
    args = ap.parse_args(); train_model(args.ticker, args.horizon, args.out)
