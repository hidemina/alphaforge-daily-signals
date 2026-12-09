#!/usr/bin/env python3
"""
AlphaForge Daily Quant Signal Generator (Cash 1.0x / No Leverage)
- US 140 stocks (Top-10 Cash 1.0x, Keep <= 22 hysteresis)
- JP 57 stocks  (Top-8  Cash 1.0x, Keep <= 18 hysteresis)
- 4-Model Ensemble: CatBoost + LightGBM + XGBoost + Ridge
- Strict Point-in-Time features & 22-day purged training cutoff
- Outputs: signals/latest.md (for Muse), signals/latest.json, signals/history/YYYY-MM-DD.json
"""
import os
import json
import time
import warnings
from datetime import datetime, timezone, timedelta

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import Ridge
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

JST = timezone(timedelta(hours=9))
SIGNALS_DIR = "signals"
HISTORY_DIR = os.path.join(SIGNALS_DIR, "history")
os.makedirs(HISTORY_DIR, exist_ok=True)

START_DATE = "2020-01-01"

US_STOCKS = [
    "AAPL","MSFT","NVDA","AVGO","AMD","QCOM","TXN","INTC","MU","AMAT","LRCX","KLAC","ADI","MRVL","NXPI",
    "ORCL","CRM","ADBE","NOW","INTU","PANW","SNPS","CDNS","FTNT","IBM","CSCO","ACN","ANET","PLTR","CRWD",
    "GOOGL","META","NFLX","DIS","CMCSA","TMUS","VZ","T","CHTR","EA",
    "AMZN","TSLA","HD","LOW","MCD","SBUX","NKE","TJX","BKNG","MAR","GM","F","CMG","ORLY","AZO","MELI",
    "JPM","BAC","WFC","GS","MS","C","BLK","SCHW","AXP","V","MA","PYPL","SPGI","ICE","CB","PGR","COF",
    "LLY","UNH","JNJ","ABBV","MRK","PFE","TMO","ABT","DHR","AMGN","GILD","VRTX","REGN","ISRG","SYK","MDT","BMY","CVS",
    "CAT","DE","UNP","HON","GE","RTX","LMT","NOC","GD","BA","ETN","PH","ITW","EMR","FDX","UPS","WM","URI",
    "XOM","CVX","COP","SLB","EOG","MPC","PSX","VLO",
    "LIN","SHW","FCX","NEM","APD","ECL",
    "WMT","COST","PG","KO","PEP","PM","MO","CL","MDLZ","TGT",
    "NEE","SO","DUK","CEG","VST","AMT","PLD","EQIX"
]

US_MACRO = ["SPY", "QQQ", "^VIX", "^VIX3M"]

JP_NAMES = {
    "7011.T": "三菱重工", "7013.T": "IHI", "7012.T": "川崎重工", "7003.T": "三井E&S",
    "5801.T": "古河電工", "5802.T": "住友電工", "5803.T": "フジクラ",
    "6613.T": "QDレーザ", "6629.T": "テクノホライゾン", "6522.T": "アスタリスク",
    "6701.T": "NEC", "6702.T": "富士通", "6501.T": "日立製作所", "6503.T": "三菱電機",
    "6758.T": "ソニーG", "6861.T": "キーエンス", "6954.T": "ファナック", "6981.T": "村田製作所",
    "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト", "6146.T": "ディスコ", "6920.T": "レーザーテック",
    "7735.T": "SCREEN", "4063.T": "信越化学", "6723.T": "ルネサス", "6526.T": "ソシオネクスト",
    "9984.T": "ソフトバンクG", "9983.T": "ファーストリテイリング", "7974.T": "任天堂", "6098.T": "リクルート",
    "4661.T": "オリエンタルランド", "4568.T": "第一三共", "4519.T": "中外製薬", "4502.T": "武田薬品",
    "8306.T": "三菱UFJ", "8316.T": "三井住友FG", "8411.T": "みずほFG", "8766.T": "東京海上",
    "8604.T": "野村HD", "8591.T": "オリックス",
    "8058.T": "三菱商事", "8001.T": "伊藤忠", "8031.T": "三井物産", "8002.T": "丸紅", "8053.T": "住友商事",
    "7203.T": "トヨタ", "7267.T": "ホンダ", "7269.T": "スズキ", "6301.T": "コマツ", "6367.T": "ダイキン",
    "5401.T": "日本製鉄", "5020.T": "ENEOS", "9101.T": "日本郵船", "9104.T": "商船三井",
    "9432.T": "NTT", "9433.T": "KDDI", "9434.T": "ソフトバンク"
}
JP_STOCKS = sorted(list(JP_NAMES.keys()))


def _safe_div(a, b, eps=1e-8):
    return a / (b.replace(0, np.nan) + eps)


def download_panels(tickers, start=START_DATE):
    tickers = sorted(list(set(tickers)))
    raw = yf.download(tickers, start=start, auto_adjust=True, group_by="column", threads=True, progress=False)
    panels = {}
    for field in ["Open", "High", "Low", "Close", "Volume"]:
        df = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.sort_index().ffill(limit=3)
        valid_cols = df.columns[df.notna().sum() >= 200]
        panels[field] = df[valid_cols].astype(np.float64)
    common = sorted(list(panels["Close"].columns))
    for k in panels:
        panels[k] = panels[k].reindex(columns=common)
    return panels


def build_cross_sectional_dataset(panels, mkt_close, is_jp=False):
    O, H, L, C, V = panels["Open"], panels["High"], panels["Low"], panels["Close"], panels["Volume"].clip(lower=0.0)
    mkt_c = mkt_close.reindex(C.index).ffill().astype(np.float64)
    ret1 = C.pct_change(1)
    mkt_r1 = mkt_c.pct_change(1)
    oc_ret = C / O - 1.0
    gap_ret = O / C.shift(1) - 1.0
    hl_range = (H - L) / C.replace(0, np.nan)

    dollar_vol = C * V
    dv20 = dollar_vol.rolling(20, min_periods=5).mean()
    min_dv = 1e7 if is_jp else 5e6
    min_price = 10.0 if is_jp else 1.0
    hist_ok = C.notna().rolling(220, min_periods=140).sum() >= 140
    tradable = (C > min_price) & (O > min_price) & (dv20 >= min_dv) & hist_ok

    mkt_var60 = mkt_r1.rolling(60, min_periods=30).var().replace(0, np.nan)
    beta60 = ret1.rolling(60, min_periods=30).cov(mkt_r1).div(mkt_var60, axis=0).clip(-1.0, 4.0)
    resid_r1 = ret1.sub(beta60.mul(mkt_r1, axis=0))

    feats = {}
    for w in [1, 2, 3, 5, 10, 20, 40, 60, 120, 252]:
        feats[f"ret_{w}d"] = C.pct_change(w)
    feats["mom_252_20"] = C.shift(20) / C.shift(252) - 1.0
    feats["mom_120_10"] = C.shift(10) / C.shift(120) - 1.0
    feats["mom_60_5"]   = C.shift(5)  / C.shift(60)  - 1.0
    feats["mom_accel_5_20"]  = feats["ret_5d"] - feats["ret_20d"] / 4.0
    feats["mom_accel_20_60"] = feats["ret_20d"] - feats["ret_60d"] / 3.0

    for w in [5, 10, 20, 60, 120]:
        feats[f"resid_mom_{w}d"] = resid_r1.rolling(w, min_periods=max(3, w // 2)).sum()
        feats[f"rel_mkt_{w}d"] = feats[f"ret_{w}d"].sub(mkt_c.pct_change(w), axis=0)
    feats["beta_60"] = beta60

    vol5   = ret1.rolling(5, min_periods=4).std()
    vol10  = ret1.rolling(10, min_periods=7).std()
    vol20  = ret1.rolling(20, min_periods=12).std()
    vol60  = ret1.rolling(60, min_periods=30).std()
    vol120 = ret1.rolling(120, min_periods=60).std()
    feats["vol_5d"] = vol5
    feats["vol_20d"] = vol20
    feats["vol_60d"] = vol60
    feats["vol_ratio_5_20"]   = _safe_div(vol5, vol20)
    feats["vol_ratio_10_60"]  = _safe_div(vol10, vol60)
    feats["vol_ratio_20_60"]  = _safe_div(vol20, vol60)
    feats["vol_ratio_20_120"] = _safe_div(vol20, vol120)

    feats["sharpe_5d"]   = _safe_div(feats["ret_5d"],   vol20 * np.sqrt(5))
    feats["sharpe_10d"]  = _safe_div(feats["ret_10d"],  vol20 * np.sqrt(10))
    feats["sharpe_20d"]  = _safe_div(feats["ret_20d"],  vol20 * np.sqrt(20))
    feats["sharpe_60d"]  = _safe_div(feats["ret_60d"],  vol60 * np.sqrt(60))
    feats["sharpe_120d"] = _safe_div(feats["ret_120d"], vol120 * np.sqrt(120))
    feats["resid_sharpe_20d"] = _safe_div(feats["resid_mom_20d"], resid_r1.rolling(20, min_periods=12).std() * np.sqrt(20))
    feats["resid_sharpe_60d"] = _safe_div(feats["resid_mom_60d"], resid_r1.rolling(60, min_periods=30).std() * np.sqrt(60))

    feats["oc_ret_1d"] = oc_ret
    feats["gap_ret_1d"] = gap_ret
    feats["overnight_cum_20d"] = gap_ret.rolling(20, min_periods=10).sum()
    feats["intraday_cum_20d"]  = oc_ret.rolling(20, min_periods=10).sum()
    feats["hl_range_5d"]  = hl_range.rolling(5, min_periods=3).mean()
    feats["hl_range_20d"] = hl_range.rolling(20, min_periods=10).mean()
    feats["hl_squeeze"]   = _safe_div(feats["hl_range_5d"], feats["hl_range_20d"])

    neg_ret = ret1.clip(upper=0.0)
    feats["downside_vol_20d"] = np.sqrt((neg_ret ** 2).rolling(20, min_periods=12).mean())
    feats["skew_20d"] = ret1.rolling(20, min_periods=15).skew().clip(-5, 5)
    feats["skew_60d"] = ret1.rolling(60, min_periods=30).skew().clip(-5, 5)
    feats["pos_days_20d"] = (ret1 > 0).rolling(20, min_periods=10).mean()
    feats["pos_days_60d"] = (ret1 > 0).rolling(60, min_periods=30).mean()

    sma5, sma10, sma20 = C.rolling(5).mean(), C.rolling(10).mean(), C.rolling(20).mean()
    sma50, sma100, sma200 = C.rolling(50).mean(), C.rolling(100).mean(), C.rolling(200).mean()
    feats["dist_sma5"]   = C / sma5 - 1.0
    feats["dist_sma10"]  = C / sma10 - 1.0
    feats["dist_sma20"]  = C / sma20 - 1.0
    feats["dist_sma50"]  = C / sma50 - 1.0
    feats["dist_sma100"] = C / sma100 - 1.0
    feats["dist_sma200"] = C / sma200 - 1.0
    feats["sma20_over_50"]  = sma20 / sma50 - 1.0
    feats["sma50_over_200"] = sma50 / sma200 - 1.0
    feats["bb_z20"] = _safe_div(C - sma20, C.rolling(20).std()).clip(-5, 5)

    for w in [20, 60, 252]:
        hi = H.rolling(w, min_periods=max(10, w // 2)).max()
        lo = L.rolling(w, min_periods=max(10, w // 2)).min()
        feats[f"dist_high_{w}d"] = C / hi - 1.0
        feats[f"pos_range_{w}d"] = _safe_div(C - lo, hi - lo).clip(0, 1)

    delta = C.diff()
    gain, loss = delta.clip(lower=0.0), (-delta).clip(lower=0.0)
    for w in [5, 14]:
        rs = _safe_div(gain.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean(),
                       loss.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean())
        feats[f"rsi_{w}"] = (100.0 - 100.0 / (1.0 + rs)) / 100.0

    ema12, ema26 = C.ewm(span=12, adjust=False).mean(), C.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / C.replace(0, np.nan)
    feats["macd_norm"] = macd
    feats["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    feats["log_dv20"] = np.log1p(dv20.clip(lower=0.0))
    feats["vol_surge_1_20"] = _safe_div(V, V.rolling(20, min_periods=10).mean()).clip(0, 10)
    feats["vol_surge_5_20"] = _safe_div(V.rolling(5, min_periods=3).mean(), V.rolling(20, min_periods=10).mean()).clip(0, 10)
    feats["vol_surge_5_60"] = _safe_div(V.rolling(5, min_periods=3).mean(), V.rolling(60, min_periods=20).mean()).clip(0, 10)
    feats["up_vol_ratio_20d"] = _safe_div(V.where(ret1 > 0, 0.0).rolling(20, min_periods=10).sum(),
                                          V.rolling(20, min_periods=10).sum()).clip(0, 1)
    feats["amihud_20d"] = np.log1p((ret1.abs() / (dollar_vol / 1e6 + 1e-6)).rolling(20, min_periods=10).mean().clip(lower=0))
    feats["vol_weighted_ret_10d"] = _safe_div((ret1 * V).rolling(10, min_periods=5).sum(), V.rolling(10, min_periods=5).sum())

    for w in [20, 60, 120]:
        cum_r = C.pct_change(w)
        pf = (ret1 > 0).rolling(w, min_periods=w // 2).mean()
        nf = (ret1 < 0).rolling(w, min_periods=w // 2).mean()
        feats[f"fip_smooth_{w}d"] = np.sign(cum_r) * (pf - nf)
        feats[f"eff_ratio_{w}d"] = cum_r / (ret1.abs().rolling(w, min_periods=w // 2).sum().replace(0, np.nan) + 1e-6)

    mkt_up, mkt_dn = mkt_r1.where(mkt_r1 > 0), mkt_r1.where(mkt_r1 < 0)
    beta_up = ret1.where(mkt_r1 > 0).rolling(120, min_periods=20).cov(mkt_up).div(mkt_up.rolling(120, min_periods=20).var().replace(0, np.nan), axis=0).clip(-1, 4)
    beta_dn = ret1.where(mkt_r1 < 0).rolling(120, min_periods=20).cov(mkt_dn).div(mkt_dn.rolling(120, min_periods=20).var().replace(0, np.nan), axis=0).clip(-1, 4)
    feats["beta_up_120"] = beta_up
    feats["beta_dn_120"] = beta_dn
    feats["beta_asym_120"] = beta_up - beta_dn
    feats["pullback_in_uptrend_60_5"]  = C.pct_change(60) - 2.5 * C.pct_change(5)
    feats["pullback_in_uptrend_120_5"] = C.pct_change(120) - 3.0 * C.pct_change(5)
    feats["max_ret_20d"] = ret1.rolling(20, min_periods=10).max()
    feats["min_ret_20d"] = ret1.rolling(20, min_periods=10).min()
    feats["tail_ratio_20d"] = (feats["max_ret_20d"] + feats["min_ret_20d"]) / (ret1.rolling(20).std() + 1e-6)
    feats["rebound_from_lo60"] = C / L.rolling(60, min_periods=30).min().replace(0, np.nan) - 1.0
    feats["vol_trend_10_60"] = np.log1p(V.rolling(10, min_periods=5).mean()) - np.log1p(V.rolling(60, min_periods=20).mean())
    clv = ((C - L) - (H - C)) / (H - L + 1e-8)
    feats["clv_5d"] = clv.rolling(5, min_periods=3).mean()
    feats["clv_20d"] = clv.rolling(20, min_periods=10).mean()

    cs_keys = [
        "ret_5d","ret_20d","ret_60d","ret_120d","mom_252_20","mom_accel_5_20",
        "resid_mom_20d","resid_mom_60d","sharpe_20d","sharpe_60d","resid_sharpe_20d",
        "vol_20d","vol_ratio_5_20","dist_high_252d","dist_sma50","rsi_14",
        "up_vol_ratio_20d","vol_surge_5_20","overnight_cum_20d","log_dv20"
    ]
    for k in cs_keys:
        feats[f"csr_{k}"] = feats[k].where(tradable).rank(axis=1, pct=True)

    feat_names = sorted(list(feats.keys()))
    dates = C.index
    tickers = list(C.columns)
    n_d, n_t, n_f = len(dates), len(tickers), len(feat_names)
    X = np.zeros((n_d, n_t, n_f), dtype=np.float32)
    for j, fn in enumerate(feat_names):
        mat = feats[fn].values.astype(np.float32)
        mat[~np.isfinite(mat)] = np.nan
        med = np.nanmedian(mat, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(mat - med), axis=1, keepdims=True) * 1.4826 + 1e-6
        z = (mat - med) / mad
        X[:, :, j] = np.clip(np.where(np.isfinite(z), z, 0.0), -4.0, 4.0).astype(np.float32)

    o_t1 = O.shift(-1)
    v20_arr = vol20.values.astype(np.float32)
    fwd = {}
    for h in [5, 10, 20]:
        r = (O.shift(-(1 + h)) / o_t1 - 1.0).replace([np.inf, -np.inf], np.nan).clip(-0.7, 2.0).values.astype(np.float32)
        ex = (r - np.nanmean(r, axis=1, keepdims=True)) / (v20_arr * np.sqrt(h) + 0.01)
        fwd[h] = ex
    y_ex = np.clip(0.20 * fwd[5] + 0.40 * fwd[10] + 0.40 * fwd[20], -3.5, 3.5).astype(np.float32)

    return {
        "X": X, "y": y_ex, "tradable": tradable.fillna(False).values,
        "dates": dates, "tickers": tickers, "close": C, "vol20": vol20,
        "ret1": ret1, "ret5": feats["ret_5d"], "ret20": feats["ret_20d"]
    }


def train_and_predict_latest(ds, recent_days=10):
    X, y, trad = ds["X"], ds["y"], ds["tradable"]
    n_d, n_t, n_f = X.shape

    train_end = n_d - 22
    val_start = max(220, train_end - 126)

    def gather(day_idxs):
        xs, ys = [], []
        for i in day_idxs:
            m = trad[i] & np.isfinite(y[i])
            if m.sum() >= 10:
                xs.append(X[i, m]); ys.append(y[i, m])
        return np.vstack(xs), np.concatenate(ys)

    X_tr, y_tr = gather(np.arange(220, val_start, 2))
    X_va, y_va = gather(np.arange(val_start, train_end, 2))
    X_all, y_all = gather(np.arange(220, train_end, 2))

    m_cat = CatBoostRegressor(iterations=500, learning_rate=0.03, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=-1, verbose=0)
    m_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)

    m_lgb = lgb.LGBMRegressor(n_estimators=550, learning_rate=0.025, num_leaves=15, max_depth=4,
                              min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
                              reg_alpha=4.0, reg_lambda=25.0, random_state=42, n_jobs=-1, verbosity=-1)
    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

    m_xgb = xgb.XGBRegressor(n_estimators=550, learning_rate=0.025, max_depth=4, min_child_weight=80,
                             subsample=0.75, colsample_bytree=0.5, reg_alpha=4.0, reg_lambda=25.0,
                             tree_method="hist", early_stopping_rounds=40, random_state=42, n_jobs=-1, verbosity=0)
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    m_rg = Ridge(alpha=5000.0)
    m_rg.fit(X_all, y_all)

    pred_idxs = np.arange(max(0, n_d - recent_days), n_d)
    preds = []
    for model, weight in [(m_cat, 0.34), (m_lgb, 0.28), (m_xgb, 0.26), (m_rg, 0.12)]:
        mat = np.full((len(pred_idxs), n_t), np.nan, dtype=np.float64)
        for k, d_i in enumerate(pred_idxs):
            m = trad[d_i]
            if m.sum() > 0:
                mat[k, m] = model.predict(X[d_i, m])
        df = pd.DataFrame(mat, index=ds["dates"][pred_idxs], columns=ds["tickers"])
        z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1) + 1e-8, axis=0).clip(-3.5, 3.5)
        preds.append(weight * z)

    ens_df = sum(preds).ewm(span=4, min_periods=1).mean()
    return ens_df.iloc[-1].dropna().sort_values(ascending=False)


def build_cash_1x_portfolio(scores, ds, state_path, top_k, keep_k, max_single_w, name_map=None):
    latest_dt = ds["dates"][-1]
    prev_held = []
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                prev_held = json.load(f).get("held", [])
        except Exception:
            prev_held = []

    keep_set = set(scores.index[:keep_k])
    new_held = [t for t in prev_held if t in keep_set]
    for t in scores.index:
        if len(new_held) >= top_k:
            break
        if t not in new_held:
            new_held.append(t)
    new_held = new_held[:top_k]

    ref_floor = float(scores.iloc[min(len(scores) - 1, keep_k)])
    s_vals = np.maximum(scores.loc[new_held].values - ref_floor, 0.1) ** 1.2
    v_vals = ds["vol20"].loc[latest_dt, new_held].clip(lower=0.008, upper=0.12).fillna(0.025).values
    raw_w = s_vals / (v_vals ** 1.0)
    raw_w = raw_w / raw_w.sum()
    for _ in range(5):
        raw_w = np.minimum(raw_w, max_single_w)
        raw_w = raw_w / raw_w.sum()

    prev_set = set(prev_held)
    new_set = set(new_held)
    new_buys = [t for t in new_held if t not in prev_set]
    sell_outs = [t for t in prev_held if t not in new_set]

    rows = []
    for t, w in sorted(zip(new_held, raw_w), key=lambda x: -x[1]):
        rank_num = int(scores.index.get_loc(t)) + 1
        action = "NEW_BUY" if (prev_held and t in new_buys) else "HOLD"
        rows.append({
            "ticker": t,
            "name": name_map.get(t, t) if name_map else t,
            "rank": rank_num,
            "action": action,
            "weight_pct": round(float(w * 100), 2),
            "alpha_z": round(float(scores.loc[t]), 3),
            "close": round(float(ds["close"].loc[latest_dt, t]), 2),
            "ret_1d_pct": round(float(ds["ret1"].loc[latest_dt, t] * 100), 2) if pd.notna(ds["ret1"].loc[latest_dt, t]) else 0.0,
            "ret_5d_pct": round(float(ds["ret5"].loc[latest_dt, t] * 100), 2) if pd.notna(ds["ret5"].loc[latest_dt, t]) else 0.0,
            "vol20_ann_pct": round(float(ds["vol20"].loc[latest_dt, t] * np.sqrt(252) * 100), 1),
        })

    sell_rows = []
    for t in sell_outs:
        rk = int(scores.index.get_loc(t)) + 1 if t in scores.index else 999
        sell_rows.append({
            "ticker": t,
            "name": name_map.get(t, t) if name_map else t,
            "current_rank": rk,
            "reason": f"順位低下 ({rk}位 > {keep_k}位バッファ外)"
        })

    watch_rows = []
    for t in [c for c in scores.index if c not in new_set][:5]:
        watch_rows.append({
            "ticker": t,
            "name": name_map.get(t, t) if name_map else t,
            "rank": int(scores.index.get_loc(t)) + 1,
            "alpha_z": round(float(scores.loc[t]), 3),
            "close": round(float(ds["close"].loc[latest_dt, t]), 2),
        })

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({"updated_date": str(latest_dt.date()), "held": new_held}, f, indent=2, ensure_ascii=False)

    return {
        "signal_date": str(latest_dt.date()),
        "top_k": top_k,
        "keep_k": keep_k,
        "is_initial_run": len(prev_held) == 0,
        "new_buys": new_buys,
        "sell_outs": sell_rows,
        "portfolio": rows,
        "watchlist_next5": watch_rows,
    }


def main():
    t0 = time.time()
    now_jst = datetime.now(JST)
    print(f"[AlphaForge Daily] Starting at {now_jst.strftime('%Y-%m-%d %H:%M JST')}")

    us_panels = download_panels(US_STOCKS)
    us_macro = download_panels(US_MACRO)
    us_ds = build_cross_sectional_dataset(us_panels, us_macro["Close"]["SPY"], is_jp=False)
    us_scores = train_and_predict_latest(us_ds)
    us_res = build_cash_1x_portfolio(
        us_scores, us_ds, os.path.join(SIGNALS_DIR, "state_us.json"),
        top_k=10, keep_k=22, max_single_w=0.18
    )

    spy_c = us_macro["Close"]["SPY"].dropna()
    qqq_c = us_macro["Close"]["QQQ"].dropna()
    vix_c = us_macro["Close"]["^VIX"].dropna()
    vix3m_c = us_macro["Close"]["^VIX3M"].dropna()
    vix_now = float(vix_c.iloc[-1])
    vix_ratio = float(vix_now / vix3m_c.iloc[-1])
    spy_vol20 = float(spy_c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252) * 100)
    spy_above_200 = bool(spy_c.iloc[-1] > spy_c.rolling(200).mean().iloc[-1])
    qqq_above_50  = bool(qqq_c.iloc[-1] > qqq_c.rolling(50).mean().iloc[-1])

    if vix_now >= 30 or vix_ratio >= 1.05:
        mkt_alert = "警戒（高ボラティリティ・急落注意）"
    elif (not spy_above_200) and (not qqq_above_50):
        mkt_alert = "やや警戒（弱気トレンド圏）"
    else:
        mkt_alert = "通常（強気〜中立・現物1.0x通常運用OK）"

    market_status = {
        "us_date": str(spy_c.index[-1].date()),
        "spy_close": round(float(spy_c.iloc[-1]), 2),
        "spy_1d_pct": round(float(spy_c.pct_change().iloc[-1] * 100), 2),
        "qqq_close": round(float(qqq_c.iloc[-1]), 2),
        "qqq_1d_pct": round(float(qqq_c.pct_change().iloc[-1] * 100), 2),
        "vix": round(vix_now, 2),
        "vix_vix3m_ratio": round(vix_ratio, 3),
        "spy_vol20_ann_pct": round(spy_vol20, 1),
        "spy_above_sma200": spy_above_200,
        "qqq_above_sma50": qqq_above_50,
        "alert_level": mkt_alert,
    }

    jp_panels_all = download_panels(JP_STOCKS + ["^N225"])
    n225_c = jp_panels_all["Close"]["^N225"].dropna()
    jp_only_cols = [c for c in jp_panels_all["Close"].columns if c != "^N225"]
    jp_panels = {k: v[jp_only_cols] for k, v in jp_panels_all.items()}
    jp_ds = build_cross_sectional_dataset(jp_panels, n225_c, is_jp=True)
    jp_scores = train_and_predict_latest(jp_ds)
    jp_res = build_cash_1x_portfolio(
        jp_scores, jp_ds, os.path.join(SIGNALS_DIR, "state_jp.json"),
        top_k=8, keep_k=18, max_single_w=0.22, name_map=JP_NAMES
    )
    market_status["jp_date"] = str(n225_c.index[-1].date())
    market_status["nikkei225_close"] = round(float(n225_c.iloc[-1]), 1)
    market_status["nikkei225_1d_pct"] = round(float(n225_c.pct_change().iloc[-1] * 100), 2)

    payload = {
        "generated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M:%S JST"),
        "mode": "Cash 1.0x (No Leverage)",
        "execution_rule": "引け時点シグナル -> 翌営業日始値（寄り付き）で約定想定。保有中はバッファ順位内なら継続、圏外落ちのみ入替。",
        "market_status": market_status,
        "us": us_res,
        "jp": jp_res,
    }

    latest_json_path = os.path.join(SIGNALS_DIR, "latest.json")
    hist_json_path = os.path.join(HISTORY_DIR, f"{now_jst.strftime('%Y-%m-%d')}.json")
    for p in [latest_json_path, hist_json_path]:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    usd = chr(36)
    lines = [
        "# AlphaForge 毎朝クオンツシグナル（現物 1.0x）",
        f"- **更新日時**: {payload['generated_at_jst']}",
        "- **運用モード**: 現物 1.0x（レバレッジなし・翌営業日寄り付き約定想定）",
        "",
        "## 1. 市場コンディション",
        f"- **ステータス**: **{mkt_alert}**",
        f"- **米国市場 ({market_status['us_date']})**: SPY {usd}{market_status['spy_close']} ({market_status['spy_1d_pct']:+.2f}%) / QQQ {usd}{market_status['qqq_close']} ({market_status['qqq_1d_pct']:+.2f}%)",
        f"- **恐怖指数・ボラ**: VIX {market_status['vix']} / VIX÷VIX3M = {market_status['vix_vix3m_ratio']} / SPY 20日年率ボラ {market_status['spy_vol20_ann_pct']}%",
        f"- **日本市場 ({market_status['jp_date']})**: 日経平均 ¥{market_status['nikkei225_close']:,.1f} ({market_status['nikkei225_1d_pct']:+.2f}%)",
        "",
        f"## 2. 米国株 現物 1.0x ポートフォリオ（基準日: {us_res['signal_date']} / 上位10銘柄・22位維持）",
    ]
    if us_res["is_initial_run"]:
        lines.append("- **本日のアクション**: 初回構築（下記10銘柄を推奨比率で保有開始）")
    elif us_res["new_buys"] or us_res["sell_outs"]:
        buys_s = ", ".join(us_res["new_buys"]) if us_res["new_buys"] else "なし"
        sells_s = ", ".join([f"{s['ticker']}({s['current_rank']}位)" for s in us_res["sell_outs"]]) if us_res["sell_outs"] else "なし"
        lines.append(f"- **本日の入替アクション**: 新規買い: **{buys_s}** ／ 売却: **{sells_s}**")
    else:
        lines.append("- **本日の入替アクション**: 銘柄入れ替えなし（全10銘柄 継続保有）")

    lines += [
        "",
        "| 順位 | 銘柄 | 状態 | 推奨比率 | Alpha Z | 終値(USD) | 前日比 | 5日比 | 年率ボラ |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in us_res["portfolio"]:
        act_jp = "🆕 新規買い" if r["action"] == "NEW_BUY" else "継続"
        lines.append(f"| {r['rank']} | **{r['ticker']}** | {act_jp} | **{r['weight_pct']:.1f}%** | {r['alpha_z']:+.2f} | {r['close']:.2f} | {r['ret_1d_pct']:+.1f}% | {r['ret_5d_pct']:+.1f}% | {r['vol20_ann_pct']:.0f}% |")

    lines.append("")
    lines.append("次点監視（米国株）: " + " / ".join([f"{w['ticker']}({w['rank']}位, Z={w['alpha_z']:+.2f})" for w in us_res["watchlist_next5"]]))

    lines += [
        "",
        f"## 3. 日本株 現物 1.0x ポートフォリオ（基準日: {jp_res['signal_date']} / 上位8銘柄・18位維持）",
    ]
    if jp_res["is_initial_run"]:
        lines.append("- **本日のアクション**: 初回構築（下記8銘柄を推奨比率で保有開始）")
    elif jp_res["new_buys"] or jp_res["sell_outs"]:
        buys_s = ", ".join([f"{t}({JP_NAMES.get(t, t)})" for t in jp_res["new_buys"]]) if jp_res["new_buys"] else "なし"
        sells_s = ", ".join([f"{s['ticker']}({s['name']}, {s['current_rank']}位)" for s in jp_res["sell_outs"]]) if jp_res["sell_outs"] else "なし"
        lines.append(f"- **本日の入替アクション**: 新規買い: **{buys_s}** ／ 売却: **{sells_s}**")
    else:
        lines.append("- **本日の入替アクション**: 銘柄入れ替えなし（全8銘柄 継続保有）")

    lines += [
        "",
        "| 順位 | コード | 銘柄名 | 状態 | 推奨比率 | Alpha Z | 終値(円) | 前日比 | 5日比 | 年率ボラ |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in jp_res["portfolio"]:
        act_jp = "🆕 新規買い" if r["action"] == "NEW_BUY" else "継続"
        lines.append(f"| {r['rank']} | **{r['ticker']}** | {r['name']} | {act_jp} | **{r['weight_pct']:.1f}%** | {r['alpha_z']:+.2f} | {r['close']:,.1f} | {r['ret_1d_pct']:+.1f}% | {r['ret_5d_pct']:+.1f}% | {r['vol20_ann_pct']:.0f}% |")

    lines.append("")
    lines.append("次点監視（日本株）: " + " / ".join([f"{w['ticker']} {w['name']}({w['rank']}位, Z={w['alpha_z']:+.2f})" for w in jp_res["watchlist_next5"]]))

    with open(os.path.join(SIGNALS_DIR, "latest.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[AlphaForge Daily] Completed successfully in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
