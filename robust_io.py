
import os, time, logging
from datetime import datetime
import pandas as pd
logger = logging.getLogger('robust_io')
try:
    import yfinance as yf
    _HAS_YFINANCE = True
except Exception:
    _HAS_YFINANCE = False

def normalize_ticker_for_yf(ticker: str):
    if '.' in ticker: return ticker.upper()
    return ticker.upper() + '.NS'

def fetch_current_price(user_ticker: str):
    ticker = normalize_ticker_for_yf(user_ticker)
    last_err = None
    if _HAS_YFINANCE:
        try:
            t = __import__('yfinance').Ticker(ticker)
            # try fast_info
            try:
                fast = getattr(t, 'fast_info', {}) or {}
                p = fast.get('last_price') or fast.get('last_trade_price')
                if p is not None:
                    ts = datetime.utcnow(); return {'price': float(p), 'ts': ts, 'source': 'yfinance.fast_info', 'ok': True, 'error': None}
            except Exception:
                pass
            # try info
            try:
                info = getattr(t, 'info', {}) or {}
                p = info.get('regularMarketPrice') or info.get('previousClose')
                if p is not None:
                    ts = datetime.utcnow(); return {'price': float(p), 'ts': ts, 'source': 'yfinance.info', 'ok': True, 'error': None}
            except Exception:
                pass
            # try history
            try:
                hist = t.history(period='10d')
                if hist is not None and len(hist)>0:
                    p = float(hist['Close'].iloc[-1]); ts = pd.to_datetime(hist.index[-1]).to_pydatetime()
                    return {'price': p, 'ts': ts, 'source': 'yfinance.history', 'ok': True, 'error': None}
            except Exception:
                pass
        except Exception as e:
            last_err = str(e)
    # cache fallback
    try:
        cache_path = os.path.join(os.getcwd(),'price_cache.csv')
        if os.path.exists(cache_path):
            cache = pd.read_csv(cache_path)
            r = cache[cache['ticker']==ticker.upper()]
            if not r.empty:
                r = r.sort_values('ts',ascending=False).iloc[0]
                return {'price': float(r['price']), 'ts': pd.to_datetime(r['ts']).to_pydatetime(), 'source':'cache','ok':True, 'error': 'fallback'}
    except Exception:
        logger.exception('price cache failed')
    return {'price': None, 'ts': datetime.utcnow(), 'source': 'none', 'ok': False, 'error': last_err}

def compute_technical_indicators(user_ticker: str, lookback_days: int = 180):
    res = {}
    if not _HAS_YFINANCE: return res
    try:
        t = __import__('yfinance').Ticker(normalize_ticker_for_yf(user_ticker))
        hist = t.history(period=f'{lookback_days}d')
        if hist is None or len(hist)<30: return res
        hist = hist.sort_index(); close = hist['Close']; high=hist['High']; low=hist['Low']; vol=hist['Volume']
        res['ma20'] = float(close.rolling(20).mean().iloc[-1])
        res['ma50'] = float(close.rolling(50).mean().iloc[-1])
        res['ema12'] = float(close.ewm(span=12,adjust=False).mean().iloc[-1])
        res['ema26'] = float(close.ewm(span=26,adjust=False).mean().iloc[-1])
        res['macd'] = res['ema12'] - res['ema26']
        delta = close.diff().dropna(); up = delta.clip(lower=0); down = -1*delta.clip(upper=0)
        roll_up = up.rolling(14).mean(); roll_down = down.rolling(14).mean()
        rs = roll_up/(roll_down + 1e-9); res['rsi'] = float((100.0 - (100.0/(1.0+rs))).iloc[-1])
        high_low = high - low; high_close = (high - close.shift()).abs(); low_close = (low - close.shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1); res['atr'] = float(tr.rolling(14).mean().iloc[-1])
        res['volatility'] = float(close.pct_change().rolling(20).std().iloc[-1])
        ma20 = close.rolling(20).mean(); sd20 = close.rolling(20).std()
        res['bb_upper'] = float((ma20 + 2*sd20).iloc[-1]); res['bb_lower'] = float((ma20 - 2*sd20).iloc[-1])
        return res
    except Exception:
        return {}

def safe_history_estimate(user_ticker: str, horizon_days: int):
    # simple statistical estimate based on recent mean and vol
    if not _HAS_YFINANCE: return {'multiplier':1.0,'confidence':0.2,'ci_pct':0.12,'method':'no_yf'}
    try:
        t = __import__('yfinance').Ticker(normalize_ticker_for_yf(user_ticker))
        hist = t.history(period='360d')
        if hist is None or len(hist)<60: return {'multiplier':1.0,'confidence':0.25,'ci_pct':0.15,'method':'short_hist'}
        rets = hist['Close'].pct_change().dropna()
        mean = rets.tail(60).mean(); vol = rets.tail(60).std()
        multiplier = (1+mean)**horizon_days
        ci = min(0.6, max(0.02, vol * (horizon_days**0.5)))
        confidence = max(0.05, min(0.98, 1.0 - min(0.99, vol * (horizon_days**0.5))))
        return {'multiplier':float(multiplier),'confidence':float(confidence),'ci_pct':float(ci),'method':'hist'}
    except Exception:
        return {'multiplier':1.0,'confidence':0.2,'ci_pct':0.15,'method':'err'}

def persist_prediction(user_ticker, model_name, model_version, inputs, outputs):
    try:
        p = os.path.join(os.getcwd(),'predictions_log.csv')
        row = {'ts':datetime.utcnow().isoformat(),'ticker':user_ticker,'model':model_name,'version':model_version,'inputs':str(inputs),'outputs':str(outputs)}
        df = pd.DataFrame([row])
        header = not os.path.exists(p)
        df.to_csv(p, mode='a', header=header, index=False)
    except Exception:
        pass
