# HELIOS ONE — V3.1 (SINGLE FILE)
# Minimal files required: this file only (+ requirements.txt). No folders needed.
# Features: Top Picks, Portfolio (SQLite), Journal, Backtest 3Y, Risk modes, Auto-allocation, Telegram alerts

import os, sys, sqlite3, datetime, requests
import streamlit as st
import pandas as pd
import numpy as np

# --------------- Page -----------------
st.set_page_config(page_title="HELIOS ONE — V3.1 (single)", page_icon="⚡", layout="centered")
st.title("HELIOS ONE — V3.1")
st.caption("One-tap crypto signals · ensemble + regime · manual only")

# --------------- Data (ccxt loader) ---------------
try:
    import ccxt
except Exception as e:
    st.error("ccxt n'est pas installé. Assure-toi que requirements.txt est à la racine.")
    st.stop()

def build_exchange(name: str):
    ex_class = getattr(ccxt, name.lower())
    params = {'enableRateLimit': True, 'options': {'adjustForTimeDifference': True}}
    # API facultatives (pour fetch live + tickers; non utilisé pour trading ici)
    api_key=os.getenv('API_KEY',''); api_secret=os.getenv('API_SECRET',''); password=os.getenv('PASSWORD','')
    if api_key and api_secret: params.update({'apiKey': api_key, 'secret': api_secret})
    if password: params['password']=password
    ex = ex_class(params)
    try: ex.load_markets()
    except Exception: pass
    return ex

FALLBACK = ['okx','bybit','kraken','coinbase','kucoin','binance']

def _map_symbol(exchange_id: str, symbol: str) -> str:
    if exchange_id=='kraken' and symbol.startswith('BTC/'):
        return symbol.replace('BTC/','XBT/')
    if exchange_id=='coinbase' and symbol.endswith('/USDT'):
        return symbol.replace('/USDT','/USDC')
    return symbol

def fetch_ohlcv(exchange: str, symbol: str, timeframe='1h', limit=2000):
    ex = build_exchange(exchange)
    sym = _map_symbol(exchange, symbol)
    data = ex.fetch_ohlcv(sym, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(data, columns=['ts','open','high','low','close','volume'])
    df['ts'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
    df.set_index('ts', inplace=True)
    return df

def load_or_fetch(exchange: str, symbol: str, timeframe: str, limit=2000):
    last_err=None
    for ex in [exchange]+[e for e in FALLBACK if e!=exchange]:
        try:
            return fetch_ohlcv(ex, symbol, timeframe, limit)
        except Exception as e:
            last_err=e
            continue
    raise RuntimeError(f"Echec fetch {symbol} {timeframe}. Dernière erreur: {last_err}")

def fetch_last_price(exchange: str, symbol: str) -> float:
    ex = build_exchange(exchange)
    sym = _map_symbol(exchange, symbol)
    t = ex.fetch_ticker(sym)
    return float(t.get('last') or t.get('close') or 0.0)

# --------------- Strategies ---------------
def ema_trend_signal(df: pd.DataFrame, fast=12, slow=48):
    f=df['close'].ewm(span=fast, adjust=False).mean()
    s=df['close'].ewm(span=slow, adjust=False).mean()
    return ((f>s).astype(int)-(f<s).astype(int)).rename('signal')

def macd_momentum_signal(df: pd.DataFrame, fast=12, slow=26, signal=9):
    f=df['close'].ewm(span=fast, adjust=False).mean()
    s=df['close'].ewm(span=slow, adjust=False).mean()
    macd=f-s; sig=macd.ewm(span=signal, adjust=False).mean()
    return ((macd>sig).astype(int)-(macd<sig).astype(int)).rename('signal')

def donchian_breakout_signal(df: pd.DataFrame, look=55):
    hh=df['high'].rolling(look).max(); ll=df['low'].rolling(look).min()
    return ((df['close']>hh.shift()).astype(int)-(df['close']<ll.shift()).astype(int)).clip(-1,1).rename('signal')

def supertrend_signal(df: pd.DataFrame, period=10, mult=3.0):
    hl=df['high']-df['low']; hc=(df['high']-df['close'].shift()).abs(); lc=(df['low']-df['close'].shift()).abs()
    tr=pd.concat([hl,hc,lc],axis=1).max(axis=1); atr=tr.ewm(span=period, adjust=False).mean()
    mid=(df['high']+df['low'])/2; bu=mid+mult*atr; bl=mid-mult*atr
    fu=bu.copy(); fl=bl.copy()
    for i in range(1,len(df)):
        fu.iloc[i]=min(bu.iloc[i], fu.iloc[i-1]) if df['close'].iloc[i-1]>fu.iloc[i-1] else bu.iloc[i]
        fl.iloc[i]=max(bl.iloc[i], fl.iloc[i-1]) if df['close'].iloc[i-1]<fl.iloc[i-1] else bl.iloc[i]
    up=df['close']>fl; down=df['close']<fu
    return (up.astype(int)-down.astype(int)).rename('signal')

def atr_channel_signal(df: pd.DataFrame, length=14, mult=2.0):
    ema=df['close'].ewm(span=length, adjust=False).mean()
    hl=df['high']-df['low']; hc=(df['high']-df['close'].shift()).abs(); lc=(df['low']-df['close'].shift()).abs()
    tr=pd.concat([hl,hc,lc],axis=1).max(axis=1); atr=tr.ewm(span=length, adjust=False).mean()
    upper=ema+mult*atr; lower=ema-mult*atr
    return ((df['close']>upper).astype(int)-(df['close']<lower).astype(int)).rename('signal')

def boll_mr_signal(df: pd.DataFrame, length=20, mult=2.0):
    ma=df['close'].rolling(length).mean(); sd=df['close'].rolling(length).std()
    up=ma+mult*sd; lo=ma-mult*sd
    return (((df['close']<lo).astype(int))-((df['close']>up).astype(int))).rename('signal')

def ichimoku_signal(df: pd.DataFrame, conv=9, base=26, spanb=52):
    high9=df['high'].rolling(conv).max(); low9=df['low'].rolling(conv).min(); tenkan=(high9+low9)/2
    high26=df['high'].rolling(base).max(); low26=df['low'].rolling(base).min(); kijun=(high26+low26)/2
    spanA=((tenkan+kijun)/2).shift(base)
    high52=df['high'].rolling(spanb).max(); low52=df['low'].rolling(spanb).min(); spanB=((high52+low52)/2).shift(base)
    cross=(tenkan>kijun).astype(int)-(tenkan<kijun).astype(int)
    cloud_up=(df['close']>spanA)&(df['close']>spanB); cloud_down=(df['close']<spanA)&(df['close']<spanB)
    sig=cross.where(cloud_up,0).where(~cloud_down,-1)
    return sig.fillna(0).rename('signal')

STRATS = {
    'EMA Trend': ema_trend_signal,
    'MACD Momentum': macd_momentum_signal,
    'Donchian Breakout': donchian_breakout_signal,
    'SuperTrend': supertrend_signal,
    'ATR Channel': atr_channel_signal,
    'Bollinger MR': boll_mr_signal,
    'Ichimoku': ichimoku_signal,
}

# --------------- Research (ensemble + regime) ---------------
def sharpe(pnl: pd.Series, periods_per_year=365*24):
    s=pnl.std()
    return 0.0 if s==0 or np.isnan(s) else float(pnl.mean()/s * np.sqrt(periods_per_year))
def max_drawdown(equity: pd.Series):
    peak=equity.cummax(); dd=equity/peak-1; return float(dd.min())

def compute(df, signal, fee_bps=2.0, slippage_bps=1.0):
    ret=df['close'].pct_change().fillna(0.0)
    pos=signal.shift().fillna(0.0).clip(-1,1)
    cost=(pos.diff().abs().fillna(0.0))*((fee_bps+slippage_bps)/10000.0)
    pnl=pos*ret - cost
    equity=(1+pnl).cumprod()
    return ret, pos, pnl, equity

def backtest(df, signal, initial_cash=1.0, fee_bps=2.0, slippage_bps=1.0):
    ret,pos,pnl,eq=compute(df,signal,fee_bps,slippage_bps)
    return {'ret':ret,'pos':pos,'pnl':pnl,'equity':initial_cash*eq}

def _score(pnl: pd.Series, equity: pd.Series) -> float:
    try: s=float(sharpe(pnl))
    except Exception: s=0.0
    try: dd=float(max_drawdown(equity))
    except Exception: dd=0.0
    return s + (1.0 + dd)

def ensemble_weights(df: pd.DataFrame, signals: dict, window: int = 300) -> pd.Series:
    if not signals: return pd.Series(dtype=float)
    start=max(0, len(df)-int(window))
    scores={}
    for name, sig in signals.items():
        try:
            _,_,pnl,eq=compute(df.iloc[start:], sig.iloc[start:])
            scores[name]=_score(pnl,eq)
        except Exception:
            scores[name]=-1e9
    keys=list(scores.keys()); arr=np.array([scores[k] for k in keys], dtype=float)
    arr=arr-np.nanmax(arr); w=np.exp(arr); w=w/np.nansum(w) if np.nansum(w)!=0 else np.ones_like(w)/len(w)
    return pd.Series(w, index=keys)

def blended_signal(signals: dict, weights: pd.Series) -> pd.Series:
    if not signals: return pd.Series(dtype=float, name="signal")
    df=pd.concat(signals.values(), axis=1).fillna(0.0); df.columns=list(signals.keys())
    w=weights.reindex(df.columns).fillna(0.0).values.reshape(1,-1)
    pos=(df.values*w).sum(axis=1)
    return pd.Series(pos, index=df.index, name="signal").clip(-1,1)

# --------------- Risk ---------------
def atr(df: pd.DataFrame, length: int = 14):
    hl=df['high']-df['low']; hc=(df['high']-df['close'].shift()).abs(); lc=(df['low']-df['close'].shift()).abs()
    tr=pd.concat([hl,hc,lc],axis=1).max(axis=1)
    return tr.ewm(span=length, adjust=False).mean()

def adaptive_levels(df: pd.DataFrame, direction: int, atr_mult_sl=2.5, atr_mult_tp=3.8):
    if direction==0 or len(df)<2: return None
    a=float(atr(df,14).iloc[-1]); price=float(df['close'].iloc[-1])
    if direction>0: sl=price-atr_mult_sl*a; tp=price+atr_mult_tp*a
    else: sl=price+atr_mult_sl*a; tp=price-atr_mult_tp*a
    return {'entry':price, 'sl':sl, 'tp':tp, 'atr':a}

def size_fixed_pct(account_equity: float, entry: float, stop: float, risk_pct: float):
    per_unit=abs(entry-stop); risk_amt=account_equity*(risk_pct/100.0)
    return 0.0 if per_unit<=0 else risk_amt/per_unit

# --------------- Portfolio (SQLite) ---------------
DB = os.path.join(os.path.dirname(__file__), 'portfolio.db')
def _init_db():
    conn = sqlite3.connect(DB); c=conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS positions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      open_ts TEXT, close_ts TEXT, symbol TEXT, side TEXT,
      entry REAL, sl REAL, tp REAL, qty REAL,
      status TEXT, exit_price REAL, pnl REAL, note TEXT)''')
    conn.commit(); conn.close()

def open_position(symbol, side, entry, sl, tp, qty, note=''):
    _init_db(); conn=sqlite3.connect(DB); c=conn.cursor()
    c.execute('INSERT INTO positions (open_ts, close_ts, symbol, side, entry, sl, tp, qty, status, exit_price, pnl, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
              (datetime.datetime.utcnow().isoformat(), None, symbol, side.upper(), float(entry), float(sl), float(tp), float(qty), "OPEN", None, None, note))
    conn.commit(); rid=c.lastrowid; conn.close(); return rid

def close_position(pos_id:int, exit_price:float, note='CLOSE'):
    _init_db(); conn=sqlite3.connect(DB); c=conn.cursor()
    row=conn.execute('SELECT side, entry, qty FROM positions WHERE id=? AND status="OPEN"', (pos_id,)).fetchone()
    if not row: conn.close(); raise ValueError("Position introuvable ou déjà close")
    side, entry, qty = row
    pnl=(float(exit_price)-float(entry))*float(qty)*(1 if side.upper()=="LONG" else -1)
    conn.execute('UPDATE positions SET close_ts=?, status=?, exit_price=?, pnl=?, note=? WHERE id=?',
                 (datetime.datetime.utcnow().isoformat(), "CLOSED", float(exit_price), float(pnl), note, pos_id))
    conn.commit(); conn.close(); return pnl

def list_positions(status=None, limit=500):
    _init_db(); conn=sqlite3.connect(DB)
    q='SELECT id, open_ts, close_ts, symbol, side, entry, sl, tp, qty, status, exit_price, pnl, note FROM positions'
    params=()
    if status in ("OPEN","CLOSED"): q+=' WHERE status=?'; params=(status,)
    q+=' ORDER BY id DESC LIMIT ?'; params=params+(int(limit),)
    rows=list(conn.execute(q, params)); conn.close()
    return pd.DataFrame(rows, columns=['id','open_ts','close_ts','symbol','side','entry','sl','tp','qty','status','exit_price','pnl','note'])

# --------------- Helpers UI ---------------
def rr(entry, sl, tp):
    R = abs(entry-sl); return float(abs(tp-entry)/(R if R>0 else 1e-9))

def confidence(df, sig):
    bt = backtest(df, sig, initial_cash=1.0, fee_bps=2.0, slippage_bps=1.0)
    s = max(0.0, min(3.0, sharpe(bt['pnl'])))
    dd = abs(max_drawdown(bt['equity']))
    return round((s/3.0)*70.0 + (1.0 - min(dd,0.4)/0.4)*30.0, 1)

def exposure_value(df_open):
    if df_open.empty: return 0.0
    return float((df_open['entry'].abs()*df_open['qty'].abs()).sum())

def tg(msg:str):
    try:
        token=st.secrets.get("TELEGRAM_BOT_TOKEN"); chat=st.secrets.get("TELEGRAM_CHAT_ID")
        if not token or not chat: return
        requests.get(f"https://api.telegram.org/bot{token}/sendMessage", params={"chat_id": chat, "text": msg})
    except Exception:
        pass

# --------------- Sidebar ---------------
symbols_default = ['BTC/USDT','ETH/USDT','BNB/USDT','SOL/USDT','XRP/USDT','ADA/USDT','LINK/USDT','AVAX/USDT','TON/USDT','DOGE/USDT']
with st.sidebar:
    st.subheader('⚙️ Réglages')
    exchange = st.selectbox('Exchange', ['okx','bybit','kraken','coinbase','kucoin','binance'], index=0)
    symbols = st.multiselect('Paires', symbols_default, default=symbols_default[:6])
    tf = st.selectbox('Timeframe', ['15m','1h','4h'], index=1)
    capital = st.number_input('Capital (USD)', value=1000.0, step=100.0)
    mode = st.selectbox('Mode de risque', ['Conservateur','Balancé','Agressif','Custom'], index=1)
    presets = {
        'Conservateur': dict(risk_pct=0.6, max_expo=50.0, min_rr=1.6, max_positions=2),
        'Balancé':     dict(risk_pct=1.2, max_expo=80.0, min_rr=1.7, max_positions=3),
        'Agressif':     dict(risk_pct=2.0, max_expo=120.0, min_rr=1.8, max_positions=5),
    }
    if mode!='Custom':
        p=presets[mode]
        risk_pct=st.slider('Risque %/trade', 0.1, 5.0, p['risk_pct'], 0.1)
        max_expo=st.slider('Cap exposition (%)', 10.0, 200.0, p['max_expo'], 1.0)
        min_rr=st.slider('R/R minimum', 1.0, 5.0, p['min_rr'], 0.1)
        max_pos=st.slider('Nb max positions', 1, 8, p['max_positions'], 1)
    else:
        risk_pct=st.slider('Risque %/trade', 0.1, 5.0, 1.0, 0.1)
        max_expo=st.slider('Cap exposition (%)', 10.0, 200.0, 80.0, 1.0)
        min_rr=st.slider('R/R minimum', 1.0, 5.0, 1.7, 0.1)
        max_pos=st.slider('Nb max positions', 1, 8, 3, 1)
    st.caption('TF = cadence de recalcul. Exécution 100% manuelle.')

tabs = st.tabs(['🏠 Top Picks', '📈 Portefeuille', '🧾 Journal', '🧪 Backtest 3Y'])

# --------------- Tab 1: Top Picks ---------------
with tabs[0]:
    st.subheader('Top Picks (1 clic)')
    open_df = list_positions(status='OPEN', limit=500)
    current_expo = exposure_value(open_df)
    cap_allowed = capital*(max_expo/100.0)
    budget_left = max(0.0, cap_allowed - current_expo)
    st.metric('Capital dispo à engager', f"{budget_left:.2f} USD")

    if st.button('🚀 Scanner maintenant'):
        rows=[]
        for sym in symbols:
            df = load_or_fetch(exchange, sym, tf, limit=2000)
            sigs = {name: fn(df) for name, fn in STRATS.items()}
            w = ensemble_weights(df, sigs, window=300)
            sig = blended_signal(sigs, w)
            d = int(sig.iloc[-1])
            if d==0: continue
            lvl = adaptive_levels(df, d, atr_mult_sl=2.5, atr_mult_tp=3.8)
            if not lvl: continue
            this_rr = rr(lvl['entry'], lvl['sl'], lvl['tp'])
            if this_rr < min_rr: continue
            qty = size_fixed_pct(capital, lvl['entry'], lvl['sl'], risk_pct)
            conf = confidence(df, sig)
            score = conf * this_rr
            rows.append({'symbol': sym, 'dir':'LONG' if d>0 else 'SHORT', 'entry':lvl['entry'],'sl':lvl['sl'],'tp':lvl['tp'],
                         'rr': this_rr, 'qty': qty, 'confiance': conf, 'score': score})
        if not rows:
            st.info("Aucun setup solide pour l’instant.")
        else:
            picks = (pd.DataFrame(rows).sort_values(['score','confiance','rr'], ascending=False)
                     .head(int(max_pos)))
            st.dataframe(picks[['symbol','dir','entry','sl','tp','qty','rr','confiance','score']].round(6), use_container_width=True)

            def auto_allocate(df, budget):
                if df.empty or budget<=0: 
                    df['alloc_qty'] = 0.0; return df
                weights = df['score'].clip(lower=0.0)
                if weights.sum() == 0: 
                    df['alloc_qty'] = 0.0; return df
                alloc_usd = (weights/weights.sum())*budget
                df = df.copy()
                df['alloc_qty'] = alloc_usd / df['entry'].abs().clip(lower=1e-9)
                return df
            picks_alloc = auto_allocate(picks, budget_left)
            st.write("Proposition d'allocation (quantités recalculées):")
            st.dataframe(picks_alloc[['symbol','dir','entry','sl','tp','alloc_qty','rr','confiance']].round(6), use_container_width=True)

            colA, colB = st.columns(2)
            with colA:
                if st.button('📌 J’ai pris ces trades (qty par défaut)'):
                    for _, r in picks.iterrows():
                        open_position(r['symbol'], r['dir'], float(r['entry']), float(r['sl']), float(r['tp']), float(r['qty']), note='TOPPICK')
                    st.success(f"{len(picks)} trade(s) ajouté(s)."); tg(f"Ajout manuel: {len(picks)} trades."); st.rerun()
            with colB:
                if st.button('⚙️ Allouer automatiquement (budget dispo)'):
                    n=0
                    for _, r in picks_alloc.iterrows():
                        q = float(r['alloc_qty'])
                        if q>0:
                            open_position(r['symbol'], r['dir'], float(r['entry']), float(r['sl']), float(r['tp']), q, note='AUTO_ALLOC')
                            n+=1
                    st.success(f"Allocation enregistrée sur {n} trade(s)."); tg(f"Allocation auto: {n} trades ouverts."); st.rerun()

# --------------- Tab 2: Portfolio ---------------
with tabs[1]:
    st.subheader('Positions ouvertes')
    open_df = list_positions(status='OPEN', limit=500)
    if open_df.empty:
        st.info('Aucune position ouverte.')
    else:
        last_prices = {s: fetch_last_price(exchange, s) for s in open_df['symbol'].unique()}
        def latent(row):
            last = last_prices.get(row['symbol'], row['entry']); sign = 1 if row['side']=='LONG' else -1
            return (last-row['entry'])*row['qty']*sign
        open_df['last']=open_df['symbol'].map(last_prices)
        open_df['PnL_latent']=open_df.apply(latent, axis=1)
        st.dataframe(open_df[['id','symbol','side','entry','sl','tp','qty','last','PnL_latent']].round(6), use_container_width=True)

        closed_df = list_positions(status='CLOSED', limit=100000)
        realized = 0.0 if closed_df.empty else float(closed_df['pnl'].sum())
        latent_total = float(open_df['PnL_latent'].sum())
        equity = capital + realized + latent_total
        st.metric("Équity dynamique", f"{equity:.2f} USD")

        if st.button('🔍 Mettre à jour (TP/SL)'):
            closed=0
            for _, r in open_df.iterrows():
                px = last_prices.get(r['symbol'], r['entry'])
                if r['side']=='LONG' and (px>=r['tp'] or px<=r['sl']):
                    pnl = close_position(int(r['id']), px, note='AUTO_TP_SL'); st.success(f"Position {int(r['id'])} clôturée. PnL ≈ {pnl:.2f}"); closed+=1
                if r['side']=='SHORT' and (px<=r['tp'] or px>=r['sl']):
                    pnl = close_position(int(r['id']), px, note='AUTO_TP_SL'); st.success(f"Position {int(r['id'])} clôturée. PnL ≈ {pnl:.2f}"); closed+=1
            if closed: tg(f"{closed} position(s) clôturée(s) par TP/SL"); st.rerun()

        st.markdown('---')
        st.write('Clôture manuelle :')
        for _, r in open_df.iterrows():
            cols = st.columns([3,1,1])
            with cols[0]: st.write(f"{r['symbol']} · {r['side']} — entry {r['entry']:.6f} qty {r['qty']:.4f}")
            with cols[1]: mkt = last_prices.get(r['symbol'], r['entry']); st.write(f"⚡ {mkt:.6f}")
            with cols[2]:
                if st.button(f"Clôturer #{int(r['id'])}", key=f"close_{int(r['id'])}"):
                    pnl = close_position(int(r['id']), mkt, note='MANUAL'); st.success(f"Position {int(r['id'])} clôturée. PnL ≈ {pnl:.2f}"); tg(f"Clôture manuelle #{int(r['id'])}: {pnl:.2f}"); st.rerun()

# --------------- Tab 3: Journal ---------------
with tabs[2]:
    st.subheader('Historique (clôturées)')
    closed_df = list_positions(status='CLOSED', limit=100000)
    if closed_df.empty:
        st.info('Aucun trade clôturé.')
    else:
        st.dataframe(closed_df[['id','open_ts','close_ts','symbol','side','entry','exit_price','qty','pnl','note']], use_container_width=True)
        st.metric('P&L réalisé (total)', f"{closed_df['pnl'].sum():.2f} USD")

# --------------- Tab 4: Backtest ---------------
with tabs[3]:
    st.subheader('Backtest rapide 3 ans (1D)')
    sym = st.selectbox('Symbole', symbols_default)
    if st.button('▶️ Lancer backtest'):
        df = load_or_fetch(exchange, sym, '1d', limit=1500)
        sigs = {k: fn(df) for k, fn in STRATS.items()}
        w = ensemble_weights(df, sigs, window=300)
        sig = blended_signal(sigs, w)
        bt = backtest(df, sig, initial_cash=1.0, fee_bps=2.0, slippage_bps=1.0)
        st.line_chart(pd.Series(bt['equity'], name='Equity (norm.)'))
        # Quick stats
        # (reuse sharpe/max_dd already defined)
        from math import isfinite
        st.write({
            'Sharpe': round(sharpe(bt['pnl']),2),
            'MaxDD': round(max_drawdown(bt['equity']),3),
        })