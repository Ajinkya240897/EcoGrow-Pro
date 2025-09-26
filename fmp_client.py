
import requests, time, logging
logger = logging.getLogger('fmp_client')
FMP_BASE = 'https://financialmodelingprep.com/api/v3'
def fetch_profile(symbol, api_key, timeout=6.0):
    try:
        url = f"{FMP_BASE}/profile/{symbol}?apikey={api_key}"
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and len(data)>0:
                return data[0]
    except Exception:
        logger.exception('fmp profile error')
    return None

def fetch_key_metrics(symbol, api_key, timeout=6.0):
    try:
        url = f"{FMP_BASE}/ratios/{symbol}?limit=40&apikey={api_key}"
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and len(data)>0:
                return data[0]
    except Exception:
        logger.exception('fmp metrics error')
    return None

def safe_fetch(symbol, api_key):
    profile=None; metrics=None
    try:
        profile = fetch_profile(symbol, api_key); time.sleep(0.2); metrics = fetch_key_metrics(symbol, api_key)
    except Exception:
        pass
    return {'profile':profile,'metrics':metrics}
