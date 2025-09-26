
import streamlit as st, os, joblib
from datetime import datetime
from robust_io import fetch_current_price, compute_technical_indicators, safe_history_estimate, normalize_ticker_for_yf, persist_prediction
from fmp_client import safe_fetch as fmp_safe_fetch

st.set_page_config(page_title='EcoGrow', layout='centered')
st.markdown("""<div style='text-align:center; padding:18px 0; background:#ffffff; color:#0b1220; border-radius:6px'><h1 style='margin:0; font-size:34px;'>EcoGrow</h1></div>""", unsafe_allow_html=True)

st.sidebar.header('Inputs')
ticker_input = st.sidebar.text_input('Ticker (no suffix, e.g., RELIANCE)', value='RELIANCE')
fmp_key = st.sidebar.text_input('FMP API Key (optional)', type='password')
if not fmp_key:
    try: fmp_key = st.secrets.get('FMP_API_KEY','') or fmp_key
    except: pass
horizon_label = st.sidebar.selectbox('Prediction horizon', ['3 days','15 days','1 month','3 months','6 months','1 year'])
run = st.sidebar.button('Run Prediction')

horizon_map = {'3 days':3,'15 days':15,'1 month':30,'3 months':90,'6 months':182,'1 year':365}
model_path = os.path.join('models','model_lgb.pkl')

def fmt(x):
    try: return '₹{:.2f}'.format(float(x))
    except: return str(x)

def conf_label(v):
    if v>0.75: return 'High'
    if v>0.5: return 'Medium'
    return 'Low'

if run:
    user_ticker = ticker_input.strip().upper()
    if not user_ticker:
        st.error('Enter a ticker'); st.stop()
    hdays = horizon_map.get(horizon_label, 3)
    # price
    price_resp = fetch_current_price(user_ticker); price = price_resp.get('price'); price_src = price_resp.get('source')
    if price is None:
        st.warning('Live price not available; enter manual price in sidebar.')
        manual_price = st.sidebar.number_input('Manual price (optional)', min_value=0.0, value=0.0, step=1.0)
        if manual_price>0: price = manual_price; price_src='manual_override'
    # tech
    tech = compute_technical_indicators(user_ticker, 180)
    ma20 = tech.get('ma20'); ma50 = tech.get('ma50'); rsi = tech.get('rsi'); atr = tech.get('atr')
    # fundamentals
    fmp_profile = None; fmp_metrics = None; fmp_used = False
    if fmp_key:
        try:
            fmp = fmp_safe_fetch(user_ticker, fmp_key); fmp_profile = fmp.get('profile'); fmp_metrics = fmp.get('metrics'); fmp_used = True
        except:
            fmp_used = False
    company_name = None; company_desc = None
    if fmp_profile:
        company_name = fmp_profile.get('companyName') or fmp_profile.get('company_name') or user_ticker
        company_desc = fmp_profile.get('description') or fmp_profile.get('longBusinessSummary') or ''
    if not company_desc:
        try:
            import yfinance as yf
            info = yf.Ticker(normalize_ticker_for_yf(user_ticker)).info or {}
            company_name = company_name or info.get('shortName') or info.get('longName') or user_ticker
            company_desc = company_desc or info.get('longBusinessSummary') or ''
        except:
            pass
    if not company_desc:
        company_desc = 'Company description not available. Provide FMP API key or ensure market data access.'
    # fundamentals score out of 100
    fund_score = 'N/A'; fund_reasons = []
    try:
        score = 50.0
        if fmp_metrics:
            pe = fmp_metrics.get('priceEarningsRatio') or fmp_metrics.get('peRatio') or None
            if pe:
                pe=float(pe)
                if pe>0 and pe<12: score += 15; fund_reasons.append('Low P/E (valuation attractive)')
                elif pe<25: score += 7; fund_reasons.append('Reasonable P/E')
                else: score -= 10; fund_reasons.append('High P/E (valuation rich)')
            roe = fmp_metrics.get('returnOnEquity') or fmp_metrics.get('roe') or None
            if roe and float(roe)>0.12: score += 8; fund_reasons.append('Healthy ROE')
            debt = fmp_metrics.get('debtToEquity') or fmp_metrics.get('debtEquity') or None
            if debt and float(debt) > 1.0: score -= 8; fund_reasons.append('High debt-to-equity')
        else:
            try:
                import yfinance as yf
                info = yf.Ticker(normalize_ticker_for_yf(user_ticker)).info or {}
                pe = info.get('trailingPE') or info.get('forwardPE') or None
                if pe:
                    pe=float(pe)
                    if pe>0 and pe<12: score += 15; fund_reasons.append('Low P/E (valuation attractive)')
                    elif pe<25: score += 7; fund_reasons.append('Reasonable P/E')
                    else: score -= 10; fund_reasons.append('High P/E (valuation rich)')
                roe = info.get('returnOnEquity') or info.get('returnOnEquityTTM') or None
                if roe and float(roe) > 0.12: score += 8; fund_reasons.append('Healthy ROE')
                debt = info.get('debtToEquity') or info.get('totalDebt') or None
                if debt and float(debt) > 1.0: score -= 8; fund_reasons.append('High debt-to-equity')
            except:
                pass
        score = max(0, min(100, int(score)))
        fund_score = f"{score}/100"
    except Exception:
        fund_score = 'N/A'

    # model prediction
    model_used = False; prob_up=None; dir_pred=None; predicted_price=None; implied_return=None; ci_pct=0.12
    if os.path.exists(model_path):
        try:
            import joblib, yfinance as yf
            model = joblib.load(model_path)
            yf_t = normalize_ticker_for_yf(user_ticker)
            df = yf.download(yf_t, period='4y').sort_index()
            from ml.feature_engineering import make_features
            X,y,full = make_features(df, horizon=hdays)
            X_last = X.iloc[[-1]]
            dir_pred = int(model.predict(X_last)[0])
            if hasattr(model,'predict_proba'): prob_up = float(model.predict_proba(X_last)[0][1])
            model_used = True
        except Exception:
            model_used = False
    # if model used compute predicted price via hist multiplier, else use safe_history_estimate
    hist = safe_history_estimate(user_ticker, hdays)
    multiplier = hist.get('multiplier',1.0); ci_pct = hist.get('ci_pct',0.12)
    if price:
        predicted_price = price * multiplier
        implied_return = (predicted_price/price - 1.0)*100.0

    # confidence
    confidence_num = prob_up if prob_up is not None else hist.get('confidence',0.25)
    conf_text = conf_label(confidence_num)

    # momentum simple
    momentum='Neutral'
    try:
        if ma20 and ma50:
            momentum = 'Positive' if ma20>ma50 else 'Negative' if ma20<ma50 else 'Neutral'
    except: pass

    # descriptive recommendation (long form)
    rec='Hold'; reasons=[]; actions=[]
    if model_used and prob_up is not None:
        if prob_up>0.66:
            rec='Buy'
            reasons.append(f'The trained model estimates a {prob_up*100:.0f}% chance of price moving up over the selected horizon.')
            reasons.append(f'Momentum: {momentum}. Fundamentals score: {fund_score}.')
            actions.append('Buy gradually (e.g., divide intended allocation into 3 tranches and buy on small dips).')
            actions.append('Use a stop-loss ~4-6% below your entry to limit downside.')
            actions.append('Take partial profits at ~8-12% and re-evaluate fundamentals/news.')
        elif prob_up<0.34:
            rec='Sell'
            reasons.append(f'Model indicates low probability of upside ({prob_up*100:.0f}%).')
            reasons.append(f'Momentum: {momentum}. Fundamentals score: {fund_score}. Consider trimming position.')
            actions.append('Reduce holdings gradually to limit exposure.')
            actions.append('Use protective stops or set alerts for further declines.')
        else:
            rec='Hold'; reasons.append('Model probability near neutral; signals mixed.'); actions.append('Avoid large bets; monitor updates.')
    else:
        # heuristic
        if momentum=='Positive' and implied_return and implied_return>1.0 and confidence_num>0.45:
            rec='Buy'; reasons.append(f'Positive momentum with expected return ~{implied_return:.2f}%.'); actions.append('Buy in portions and set stop-loss 4-6%.')
        elif momentum=='Negative' and implied_return and implied_return<-1.0 and confidence_num>0.45:
            rec='Sell'; reasons.append(f'Negative momentum with expected decline ~{implied_return:.2f}%.'); actions.append('Reduce exposure or set stop-loss.')
        else:
            rec='Hold'; reasons.append('Signals mixed or moderate confidence.'); actions.append('Monitor and consider scaling in slowly.')

    # display
    st.subheader(f"{user_ticker} — Prediction ({horizon_label})")
    st.markdown(f"**Current price:** {fmt(price) if price else 'N/A'}  — _source: {price_src}_")
    st.markdown(f"**Predicted price:** {fmt(predicted_price) if predicted_price else 'N/A'}")
    if implied_return is not None:
        arrow = '↑' if implied_return>=0 else '↓'
        st.markdown(f"**Implied return:** {arrow} {abs(implied_return):.2f}%")
    else:
        st.markdown('**Implied return:** N/A')
    st.markdown('---')
    st.markdown(f"**Fundamentals score:** {fund_score}")
    st.markdown(f"**Confidence:** {conf_text} ({confidence_num*100:.0f}% approx.)")
    st.markdown(f"**Momentum:** {momentum}")
    st.markdown('---')
    st.markdown('### Company') 
    st.markdown(f"**{company_name or user_ticker}**") 
    st.markdown(company_desc)
    st.markdown('---')
    st.markdown(f"### Recommendation: {rec}")
    st.markdown('**Why (in plain English):**')
    for p in reasons: st.markdown(f'- {p}')
    st.markdown('**Beginner-friendly steps:**')
    for a in actions: st.markdown(f'- {a}')
    st.markdown('**Risk reminder:** Predictions are probabilistic and not guaranteed. Use small position sizes when trying a strategy.')
    # persist
    try:
        inputs={'ticker':user_ticker,'horizon_days':hdays,'price_used':price,'fmp_used':bool(fmp_used)}
        outputs={'predicted_price':predicted_price,'implied_return_pct':implied_return,'confidence':conf_text,'recommendation':rec}
        persist_prediction(user_ticker,'ecogrow_v1','2025-09-26',inputs,outputs)
    except:
        pass
else:
    st.markdown('Use the sidebar to input ticker, FMP API key (optional), select horizon, and click Run Prediction.')
