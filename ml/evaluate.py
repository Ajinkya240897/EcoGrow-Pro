
import joblib, yfinance as yf, argparse
from sklearn.metrics import accuracy_score
from ml.feature_engineering import make_features

def evaluate(ticker, model_path, horizon):
    yf_t = ticker if '.' in ticker else ticker + '.NS'
    df = yf.download(yf_t, period='4y')
    X,y,_ = make_features(df, horizon=horizon)
    model = joblib.load(model_path)
    preds = model.predict(X)
    print('Accuracy:', accuracy_score(y,preds))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--ticker', required=True); ap.add_argument('--model', required=True); ap.add_argument('--horizon', type=int, default=3)
    args=ap.parse_args(); evaluate(args.ticker, args.model, args.horizon)
