# -*- coding: utf-8 -*-
"""
AlphaForge-JP Weekly Under-1500 Mid-Term Multibagger Scanner v1.0
毎週月曜の場中（09:47 / 10:13 JST）に自動実行し、月曜10:30 JST に Muse へ届ける
「1,500円以下（100株15万円以内）で中期（1〜6か月）の爆上げ初動を狙う」専用スキャナー。

主な仕組み:
  1. 約400銘柄の東証中小型・テーマ株から、最新株価 250円〜1,500円 & 売買代金1億円以上/日 を動的抽出
  2. CatBoost + LightGBM + XGBoost の3モデルで「40〜60営業日先（2〜3か月）」の中期超過リターンを予測（62日パージ済み）
  3. ミネルヴィニ流 Stage-2（13週線>26週線・26週線上向き・52週高値圏）＋ VCP（値幅収縮）構造を採点
  4. 時価総額（100億〜3,000億円の中小型スイートスポット）＋売上成長率＋ROE＋黒字確認でボロ株を除外
  5. 月曜場中の寄り付き急騰ガード＆出来高ペース診断＋「-15% / 26週線割れ撤退・+30%半分利確」の機械ルール管理
"""
import os
import json
import time
import warnings
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from jp_under1500_universe import get_under1500_scan_universe

warnings.filterwarnings("ignore")
JST = timezone(timedelta(hours=9))

SIGNALS_DIR = "signals"
HISTORY_DIR = os.path.join(SIGNALS_DIR, "history")
os.makedirs(HISTORY_DIR, exist_ok=True)

START_DATE = "2020-01-01"
MIN_PRICE = 250.0
MAX_PRICE = 1500.0
MIN_DV_JPY = 1.0e8  # 売買代金 1億円以上/日
MAX_SLOTS = 5       # 中期保有枠は最大5銘柄まで（迷い防止）


def _safe_div(a, b, eps=1e-9):
    return a / (b.replace(0, np.nan) + eps)


def download_panels_batched(tickers, start=START_DATE, batch_size=50):
    tickers = sorted(list(set(tickers)))
    merged = {f: [] for f in ["Open", "High", "Low", "Close", "Volume"]}
    for i in range(0, len(tickers), batch_size):
        chunk = tickers[i : i + batch_size]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=start, auto_adjust=True, group_by="column", threads=True, progress=False)
                if raw is not None and len(raw) > 0:
                    break
            except Exception:
                time.sleep(2.0 * (attempt + 1))
        if raw is None or len(raw) == 0:
            continue
        for field in merged:
            if isinstance(raw.columns, pd.MultiIndex):
                if field in raw.columns.get_level_values(0):
                    df = raw[field].copy()
                else:
                    continue
            else:
                if field in raw.columns:
                    df = raw[[field]].copy()
                    df.columns = [chunk[0]]
                else:
                    continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            merged[field].append(df)
        time.sleep(0.35)

    panels = {}
    for field, dfs in merged.items():
        if not dfs:
            panels[field] = pd.DataFrame()
            continue
        cat = pd.concat(dfs, axis=1)
        cat = cat.loc[:, ~cat.columns.duplicated()].sort_index().ffill(limit=3)
        panels[field] = cat.astype(np.float64)

    if len(panels["Close"]) > 0:
        valid_cols = panels["Close"].columns[panels["Close"].notna().sum() >= 180]
        common = sorted(list(valid_cols))
        for k in panels:
            panels[k] = panels[k].reindex(columns=common)
    return panels


def build_midterm_dataset(panels, n225_close, univ_map):
    O, H, L, C, V = panels["Open"], panels["High"], panels["Low"], panels["Close"], panels["Volume"].clip(lower=0.0)
    dates, tickers = C.index, list(C.columns)
    sectors = {t: univ_map.get(t, (t, "その他"))[1] for t in tickers}
    n225 = n225_close.reindex(dates).ffill()

    ret1 = C.pct_change(1)
    dv = C * V
    dv20 = dv.rolling(20, min_periods=10).median()
    tradable = (C >= 100.0) & (dv20 >= 3.0e7) & C.notna()

    feats = {}
    for w in [5, 10, 20, 40, 60, 120, 240]:
        feats[f"ret_{w}d"] = C.pct_change(w)
        feats[f"rel_n225_{w}d"] = feats[f"ret_{w}d"].sub(n225.pct_change(w), axis=0)

    feats["mom_240_20"] = C.shift(20) / C.shift(240) - 1.0
    feats["mom_120_20"] = C.shift(20) / C.shift(120) - 1.0
    feats["mom_60_10"]  = C.shift(10) / C.shift(60) - 1.0

    # セクター内相対モメンタム（pandas 3.x 安全ループ）
    sec_series = pd.Series(sectors)
    for w in [20, 60, 120]:
        df_r = feats[f"ret_{w}d"]
        sec_mean = pd.DataFrame(np.nan, index=df_r.index, columns=df_r.columns)
        for _, grp_cols in sec_series.groupby(sec_series).groups.items():
            cols = [c for c in grp_cols if c in df_r.columns]
            if cols:
                ms = df_r[cols].mean(axis=1)
                for c in cols:
                    sec_mean[c] = ms
        feats[f"sec_excess_{w}d"] = df_r - sec_mean
        feats[f"sec_mom_{w}d"] = sec_mean

    # 週足相当トレンド（13週=65日, 26週=130日, 40週=200日）＆ VCP（値幅収縮）
    sma25  = C.rolling(25, min_periods=15).mean()
    sma65  = C.rolling(65, min_periods=40).mean()   # 13週線
    sma130 = C.rolling(130, min_periods=80).mean()  # 26週線
    sma200 = C.rolling(200, min_periods=120).mean() # 40週線
    feats["dist_sma25"]  = _safe_div(C, sma25) - 1.0
    feats["dist_sma65"]  = _safe_div(C, sma65) - 1.0
    feats["dist_sma130"] = _safe_div(C, sma130) - 1.0
    feats["dist_sma200"] = _safe_div(C, sma200) - 1.0
    feats["sma65_vs_130"] = _safe_div(sma65, sma130) - 1.0
    feats["sma130_slope_20d"] = sma130 / sma130.shift(20) - 1.0

    hi240 = H.rolling(240, min_periods=60).max()
    lo240 = L.rolling(240, min_periods=60).min()
    feats["dist_high_240d"] = _safe_div(C, hi240) - 1.0
    feats["dist_low_240d"]  = _safe_div(C, lo240) - 1.0

    vol5  = ret1.rolling(5, min_periods=4).std()
    vol10 = ret1.rolling(10, min_periods=7).std()
    vol20 = ret1.rolling(20, min_periods=12).std()
    vol60 = ret1.rolling(60, min_periods=30).std()
    feats["vol_20d"] = vol20
    feats["vol_60d"] = vol60
    feats["vcp_vol_5_20"]  = _safe_div(vol5, vol20)
    feats["vcp_vol_10_60"] = _safe_div(vol10, vol60)
    rng10 = _safe_div(H.rolling(10, min_periods=6).max() - L.rolling(10, min_periods=6).min(), C)
    rng60 = _safe_div(H.rolling(60, min_periods=30).max() - L.rolling(60, min_periods=30).min(), C)
    feats["vcp_rng_10_60"] = _safe_div(rng10, rng60)

    # シャープ & 機関の買い集め出来高
    feats["sharpe_60d"]  = _safe_div(feats["ret_60d"], vol60 * np.sqrt(60))
    feats["sharpe_120d"] = _safe_div(feats["ret_120d"], vol60 * np.sqrt(120))
    up_v = V.where(ret1 > 0, 0.0)
    feats["up_vol_ratio_20d"] = _safe_div(up_v.rolling(20, min_periods=10).sum(), V.rolling(20, min_periods=10).sum())
    feats["up_vol_ratio_60d"] = _safe_div(up_v.rolling(60, min_periods=25).sum(), V.rolling(60, min_periods=25).sum())
    v_med20 = V.rolling(20, min_periods=10).median()
    feats["vol_surge_5_20"] = _safe_div(V.rolling(5, min_periods=3).mean(), v_med20)
    feats["log_dv20"] = np.log1p(dv20.clip(lower=0.0))

    # クロスセクション順位特徴量
    for k in ["ret_20d", "ret_60d", "ret_120d", "rel_n225_60d", "sec_excess_60d", "dist_high_240d", "vcp_vol_10_60", "up_vol_ratio_20d", "sharpe_60d"]:
        feats[f"csr_{k}"] = feats[k].where(tradable).rank(axis=1, pct=True)

    feat_names = sorted(list(feats.keys()))
    n_d, n_t, n_f = len(dates), len(tickers), len(feat_names)
    X = np.zeros((n_d, n_t, n_f), dtype=np.float32)
    for j, fn in enumerate(feat_names):
        mat = feats[fn].values.astype(np.float32)
        mat[~np.isfinite(mat)] = np.nan
        med = np.nanmedian(mat, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(mat - med), axis=1, keepdims=True) * 1.4826 + 1e-6
        z = (mat - med) / mad
        X[:, :, j] = np.clip(np.where(np.isfinite(z), z, 0.0), -4.0, 4.0).astype(np.float32)

    # 中期ターゲット: 40営業日(約2か月) + 60営業日(約3か月) のリスク調整超過リターン
    o_t1 = O.shift(-1)
    v20_arr = vol20.values.astype(np.float32)
    fwd_ex = {}
    for h in [40, 60]:
        r = (O.shift(-(1 + h)) / o_t1 - 1.0).replace([np.inf, -np.inf], np.nan).clip(-0.7, 3.5).values.astype(np.float32)
        fwd_ex[h] = (r - np.nanmean(r, axis=1, keepdims=True)) / (v20_arr * np.sqrt(h) + 0.015)
    y_mid = np.clip(0.50 * fwd_ex[40] + 0.50 * fwd_ex[60], -3.5, 3.5).astype(np.float32)

    return {
        "X": X, "y_mid": y_mid, "tradable": tradable.fillna(False).values,
        "dates": dates, "tickers": tickers, "sectors": sectors,
        "close": C, "open": O, "vol": V, "v_med20": v_med20, "dv20": dv20,
        "sma25": sma25, "sma65": sma65, "sma130": sma130, "sma200": sma200,
        "dist_high_240d": feats["dist_high_240d"], "dist_low_240d": feats["dist_low_240d"],
        "vcp_vol_10_60": feats["vcp_vol_10_60"], "vcp_rng_10_60": feats["vcp_rng_10_60"],
        "rel_n225_60d": feats["rel_n225_60d"], "up_vol_ratio_20d": feats["up_vol_ratio_20d"],
        "sma130_slope_20d": feats["sma130_slope_20d"], "ret1": ret1, "ret20": feats["ret_20d"], "ret60": feats["ret_60d"],
        "n_features": n_f,
    }


def _gather(X, y, trad, day_idxs):
    xs, ys = [], []
    for i in day_idxs:
        m = trad[i] & np.isfinite(y[i])
        if m.sum() >= 25:
            xs.append(X[i, m]); ys.append(y[i, m])
    return np.vstack(xs), np.concatenate(ys)


def _predict_slice(model, X, trad, day_idxs, dates, tickers):
    mat = np.full((len(day_idxs), len(tickers)), np.nan, dtype=np.float64)
    for k, d_i in enumerate(day_idxs):
        m = trad[d_i]
        if m.sum() > 0:
            mat[k, m] = model.predict(X[d_i, m])
    df = pd.DataFrame(mat, index=dates[day_idxs], columns=tickers)
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1) + 1e-8, axis=0).clip(-3.5, 3.5)


def train_midterm_ensemble(ds):
    """CatBoost + LightGBM + XGBoost の3モデル中期予測（62日完全パージ）"""
    X, y, trad = ds["X"], ds["y_mid"], ds["tradable"]
    n_d = X.shape[0]
    tr_end = n_d - 62
    va_st  = max(240, tr_end - 126)
    X_tr, y_tr = _gather(X, y, trad, np.arange(240, va_st, 3))
    X_va, y_va = _gather(X, y, trad, np.arange(va_st, tr_end, 2))
    pred_idxs = np.arange(max(0, n_d - 5), n_d)

    m_cat = CatBoostRegressor(iterations=450, learning_rate=0.03, depth=5, l2_leaf_reg=30.0, random_seed=42, thread_count=-1, verbose=0)
    m_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=35, verbose=False)

    m_lgb = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.025, num_leaves=15, max_depth=4,
                              min_child_samples=120, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
                              reg_alpha=5.0, reg_lambda=30.0, random_state=42, n_jobs=-1, verbosity=-1)
    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(35, verbose=False)])

    m_xgb = xgb.XGBRegressor(n_estimators=500, learning_rate=0.025, max_depth=4, min_child_weight=120,
                             subsample=0.75, colsample_bytree=0.5, reg_alpha=5.0, reg_lambda=30.0,
                             tree_method="hist", early_stopping_rounds=35, random_state=42, n_jobs=-1, verbosity=0)
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    p_cat = _predict_slice(m_cat, X, trad, pred_idxs, ds["dates"], ds["tickers"])
    p_lgb = _predict_slice(m_lgb, X, trad, pred_idxs, ds["dates"], ds["tickers"])
    p_xgb = _predict_slice(m_xgb, X, trad, pred_idxs, ds["dates"], ds["tickers"])

    blended = (0.40 * p_cat + 0.30 * p_lgb + 0.30 * p_xgb).ewm(span=3, min_periods=1).mean()
    ml_scores = blended.iloc[-1].dropna()
    agree = ((p_cat.iloc[-1] > 0.25).astype(int) + (p_lgb.iloc[-1] > 0.25).astype(int) + (p_xgb.iloc[-1] > 0.25).astype(int))
    return ml_scores, agree


def calc_stage2_vcp_score(ds, latest_dt, tk):
    """ミネルヴィニ流 Stage-2 上昇トレンド + VCP 値幅収縮スコア (0〜100)"""
    c = float(ds["close"].loc[latest_dt, tk])
    s65 = float(ds["sma65"].loc[latest_dt, tk]) if pd.notna(ds["sma65"].loc[latest_dt, tk]) else np.nan
    s130 = float(ds["sma130"].loc[latest_dt, tk]) if pd.notna(ds["sma130"].loc[latest_dt, tk]) else np.nan
    slope130 = float(ds["sma130_slope_20d"].loc[latest_dt, tk]) if pd.notna(ds["sma130_slope_20d"].loc[latest_dt, tk]) else 0.0
    d_hi = float(ds["dist_high_240d"].loc[latest_dt, tk]) if pd.notna(ds["dist_high_240d"].loc[latest_dt, tk]) else -0.5
    vcp_v = float(ds["vcp_vol_10_60"].loc[latest_dt, tk]) if pd.notna(ds["vcp_vol_10_60"].loc[latest_dt, tk]) else 1.0
    vcp_r = float(ds["vcp_rng_10_60"].loc[latest_dt, tk]) if pd.notna(ds["vcp_rng_10_60"].loc[latest_dt, tk]) else 1.0
    rs60 = float(ds["rel_n225_60d"].loc[latest_dt, tk]) if pd.notna(ds["rel_n225_60d"].loc[latest_dt, tk]) else 0.0
    upv  = float(ds["up_vol_ratio_20d"].loc[latest_dt, tk]) if pd.notna(ds["up_vol_ratio_20d"].loc[latest_dt, tk]) else 0.5

    pts = 0.0
    tags = []
    if np.isfinite(s130) and c > s130:
        pts += 15.0
        if slope130 > 0:
            pts += 10.0
            tags.append("26週線上向き")
    if np.isfinite(s65) and np.isfinite(s130) and c > s65 and s65 > s130:
        pts += 20.0
        tags.append("Stage2上昇")
    if d_hi >= -0.06:
        pts += 22.0
        tags.append("年初来高値圏")
    elif d_hi >= -0.18:
        pts += 14.0
    if vcp_v < 0.85 or vcp_r < 0.78:
        pts += 15.0
        tags.append("VCP収縮")
    if rs60 > 0.05:
        pts += 10.0
    if upv > 0.54:
        pts += 8.0
        tags.append("買い集め")
    return min(100.0, pts), tags


def fetch_multibagger_fundamentals(tickers, today_jst):
    """時価総額・成長率・ROE・黒字確認・決算日チェックを並列取得"""
    out = {}
    def _one(tk):
        res = {
            "mcap_oku": None, "per": None, "pbr": None, "roe_pct": None,
            "rev_g_pct": None, "op_margin_pct": None, "funda_score": 50.0,
            "funda_grade": "B", "earnings_date": None, "earnings_warn": False,
        }
        try:
            tobj = yf.Ticker(tk)
            info = tobj.info or {}
            mcap = info.get("marketCap")
            per = info.get("forwardPE") or info.get("trailingPE")
            pbr = info.get("priceToBook")
            roe = info.get("returnOnEquity")
            rev_g = info.get("revenueGrowth")
            opm = info.get("operatingMargins")
            if mcap and mcap > 0:
                res["mcap_oku"] = round(float(mcap) / 1e8, 0)
            res["per"] = round(float(per), 1) if (per and 0 < per < 300) else None
            res["pbr"] = round(float(pbr), 2) if (pbr and 0 < pbr < 50) else None
            res["roe_pct"] = round(float(roe * 100), 1) if (roe is not None and -1 < roe < 3) else None
            res["rev_g_pct"] = round(float(rev_g * 100), 1) if (rev_g is not None and -1 < rev_g < 5) else None
            res["op_margin_pct"] = round(float(opm * 100), 1) if (opm is not None and -1 < opm < 1) else None

            score = 50.0
            # 時価総額スイートスポット（100億〜3,000億円が大化けしやすい）
            mc = res["mcap_oku"]
            if mc is not None:
                if 100 <= mc <= 3000:
                    score += 18.0
                elif 50 <= mc < 100 or 3000 < mc <= 8000:
                    score += 8.0
                elif mc > 15000:
                    score -= 10.0
            # 売上成長率
            rg = res["rev_g_pct"]
            if rg is not None:
                if rg >= 15.0: score += 16.0
                elif rg >= 6.0: score += 9.0
                elif rg < -8.0: score -= 12.0
            # ROE & 営業利益率（ボロ赤字株の排除）
            if res["roe_pct"] is not None:
                if res["roe_pct"] >= 12.0: score += 12.0
                elif res["roe_pct"] >= 6.0: score += 6.0
                elif res["roe_pct"] < 0.0: score -= 22.0
            if res["op_margin_pct"] is not None:
                if res["op_margin_pct"] >= 10.0: score += 8.0
                elif res["op_margin_pct"] < 0.0: score -= 18.0
            if res["per"] is not None:
                if res["per"] <= 22.0: score += 6.0
                elif res["per"] > 80.0: score -= 8.0

            score = float(np.clip(score, 0.0, 100.0))
            res["funda_score"] = round(score, 1)
            if score >= 80: res["funda_grade"] = "S"
            elif score >= 65: res["funda_grade"] = "A"
            elif score >= 45: res["funda_grade"] = "B"
            elif score >= 30: res["funda_grade"] = "C"
            else: res["funda_grade"] = "D"

            cal = None
            try:
                cal = tobj.calendar
            except Exception:
                cal = None
            if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
                ed = pd.to_datetime(cal["Earnings Date"][0]).date()
                res["earnings_date"] = str(ed)
                if 0 <= (ed - today_jst.date()).days <= 7:
                    res["earnings_warn"] = True
        except Exception:
            pass
        return tk, res

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_one, tk) for tk in tickers]
        for f in as_completed(futs):
            tk, r = f.result()
            out[tk] = r
    return out


def estimate_intraday_vol_pace(now_jst, today_vol, med20_vol, is_intraday):
    if not (np.isfinite(today_vol) and np.isfinite(med20_vol) and med20_vol > 0):
        return 1.0
    if not is_intraday:
        return round(float(today_vol / med20_vol), 2)
    # 東証場中（09:00-11:30, 12:30-15:30）の経過時間から1日ペースを推計
    mins = now_jst.hour * 60 + now_jst.minute
    if mins <= 9 * 60 + 5:
        frac = 0.12
    elif mins <= 11 * 60 + 30:
        elapsed = mins - 9 * 60
        frac = np.clip(0.15 + (elapsed / 150.0) * 0.35, 0.15, 0.50)
    elif mins < 12 * 60 + 30:
        frac = 0.50
    else:
        elapsed = mins - (12 * 60 + 30)
        frac = np.clip(0.50 + (elapsed / 180.0) * 0.50, 0.50, 1.0)
    return round(float(today_vol / (med20_vol * frac)), 2)


def main():
    t0 = time.time()
    now_jst = datetime.now(JST)
    is_intraday = (now_jst.weekday() < 5) and (9 * 60 <= now_jst.hour * 60 + now_jst.minute <= 15 * 60 + 25)
    mode_label = "場中ライブ" if is_intraday else "引け後確定"
    print(f"[Weekly Under-1500 v1.0] Starting at {now_jst.strftime('%Y-%m-%d %H:%M JST')} ({mode_label})")

    univ_map = get_under1500_scan_universe()
    all_tickers = sorted(list(univ_map.keys()))
    panels = download_panels_batched(all_tickers, start=START_DATE, batch_size=50)
    macro = download_panels_batched(["^N225", "USDJPY=X"], start=START_DATE, batch_size=10)["Close"]
    n225 = macro["^N225"].dropna()

    ds = build_midterm_dataset(panels, n225, univ_map)
    latest_dt = ds["dates"][-1]
    print(f"Scanned {len(ds['tickers'])} valid JP stocks (latest bar: {latest_dt.date()})")

    # 3モデル中期アンサンブル予測
    ml_scores, agree = train_midterm_ensemble(ds)

    # 250円〜1,500円 & 売買代金1億円以上/日 で候補抽出
    eligible = []
    for tk in ml_scores.index:
        cpx = float(ds["close"].loc[latest_dt, tk]) if pd.notna(ds["close"].loc[latest_dt, tk]) else np.nan
        dv_val = float(ds["dv20"].loc[latest_dt, tk]) if pd.notna(ds["dv20"].loc[latest_dt, tk]) else 0.0
        if np.isfinite(cpx) and MIN_PRICE <= cpx <= MAX_PRICE and dv_val >= MIN_DV_JPY:
            s2_score, tags = calc_stage2_vcp_score(ds, latest_dt, tk)
            ml_pct = float(np.clip((ml_scores.loc[tk] + 2.0) / 4.0 * 100.0, 0.0, 100.0))
            pre_score = 0.55 * ml_pct + 0.45 * s2_score
            eligible.append((tk, pre_score, ml_pct, s2_score, tags))

    eligible.sort(key=lambda x: -x[1])
    print(f"Under-1500 & liquid candidates: {len(eligible)}")

    # 既存の中期保有枠を読み込み（同週2段実行 09:47 -> 10:13 で撤退サインが消えないように週キーで保護！）
    state_path = os.path.join(SIGNALS_DIR, "state_weekly_under1500.json")
    prev_state = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                prev_state = json.load(f)
        except Exception:
            prev_state = {}

    iso_yr, iso_wk, _ = now_jst.isocalendar()
    week_key = f"{iso_yr}-W{iso_wk:02d}"
    if prev_state.get("week_key") == week_key and "prev_positions" in prev_state:
        prev_positions = prev_state.get("prev_positions", {})
    else:
        prev_positions = prev_state.get("positions", {})

    # 上位45候補＋既存保有銘柄のファンダ品質・時価総額・決算日を並列取得
    top_pool = [x[0] for x in eligible[:45]]
    funda_targets = sorted(list(set(top_pool + list(prev_positions.keys()))))
    funda_map = fetch_multibagger_fundamentals(funda_targets, now_jst)

    # 総合「爆上げスコア (0〜100)」を算出
    ranked_rows = []
    for tk, pre_s, ml_pct, s2_score, tags in eligible[:45]:
        fm = funda_map.get(tk, {})
        f_score = float(fm.get("funda_score", 50.0))
        f_grade = fm.get("funda_grade", "B")
        # ボロ赤字株(D評価)は大幅減点してTOP5入りを防止
        penalty = -25.0 if f_grade == "D" else (0.0 if not fm.get("earnings_warn") else -8.0)
        total_score = round(float(np.clip(0.45 * ml_pct + 0.30 * s2_score + 0.25 * f_score + penalty, 0.0, 100.0)), 1)

        nm, sec = univ_map.get(tk, (tk, "その他"))
        cpx = float(ds["close"].loc[latest_dt, tk])
        s130 = float(ds["sma130"].loc[latest_dt, tk]) if pd.notna(ds["sma130"].loc[latest_dt, tk]) else cpx * 0.85
        r1 = float(ds["ret1"].loc[latest_dt, tk] * 100.0) if pd.notna(ds["ret1"].loc[latest_dt, tk]) else 0.0
        r20 = float(ds["ret20"].loc[latest_dt, tk] * 100.0) if pd.notna(ds["ret20"].loc[latest_dt, tk]) else 0.0
        r60 = float(ds["ret60"].loc[latest_dt, tk] * 100.0) if pd.notna(ds["ret60"].loc[latest_dt, tk]) else 0.0
        vol_pace = estimate_intraday_vol_pace(
            now_jst,
            float(ds["vol"].loc[latest_dt, tk]) if pd.notna(ds["vol"].loc[latest_dt, tk]) else 0.0,
            float(ds["v_med20"].loc[latest_dt, tk]) if pd.notna(ds["v_med20"].loc[latest_dt, tk]) else 0.0,
            is_intraday
        )
        # 中期損切り: -15% と 26週線-3% の浅い方（最大でも -15% で徹底防御）
        stop_15 = cpx * 0.85
        stop_26w = s130 * 0.97 if (np.isfinite(s130) and s130 < cpx * 0.96) else stop_15
        stop_px = round(max(stop_15, min(stop_26w, cpx * 0.90)), 0)
        stop_pct = round((stop_px / cpx - 1.0) * 100.0, 1)
        tp1_px = round(cpx * 1.30, 0)
        tp2_px = round(cpx * 1.80, 0)

        # 月曜10:30 場中エントリー戦術
        if fm.get("earnings_warn"):
            tactic = f"⚠️ 決算跨ぎ注意({fm['earnings_date'][5:]})・通過待ち"
        elif r1 >= 7.0:
            tactic = "⏳ 急騰中・押し目待ち（飛びつきNG）"
        elif ("年初来高値圏" in tags) and (vol_pace >= 1.25):
            tactic = "🚀 高値ブレイク初動（10:30エントリー好機）"
        elif ("VCP収縮" in tags) and (-3.0 <= r1 <= 3.5):
            tactic = "💎 VCP収縮・発射待機（好エントリー）"
        else:
            tactic = "🎯 10:30成行・2回分割買いOK"

        ranked_rows.append({
            "ticker": tk, "name": nm, "sector": sec,
            "total_score": total_score, "ml_score": round(ml_pct, 1),
            "stage2_score": round(s2_score, 1), "funda_score": f_score,
            "funda_grade": f_grade, "agree": f"{int(agree.get(tk, 0))}/3",
            "close": round(cpx, 1), "lot_100_man": round(cpx * 100.0 / 10000.0, 1),
            "mcap_oku": fm.get("mcap_oku"), "per": fm.get("per"), "roe_pct": fm.get("roe_pct"),
            "rev_g_pct": fm.get("rev_g_pct"), "earnings_warn": fm.get("earnings_warn", False),
            "ret_1d_pct": round(r1, 1), "ret_20d_pct": round(r20, 1), "ret_60d_pct": round(r60, 1),
            "vol_pace": vol_pace, "tags": tags,
            "stop_px": stop_px, "stop_pct": stop_pct, "tp1_px": tp1_px, "tp2_px": tp2_px,
            "entry_tactic": tactic,
        })

    ranked_rows.sort(key=lambda r: -r["total_score"])

    # セクター偏り防止（TOP5に同業種最大2銘柄まで）で真のTOP5を選出
    top5 = []
    sec_cnt = {}
    for r in ranked_rows:
        if r["funda_grade"] == "D":
            continue
        sc = sec_cnt.get(r["sector"], 0)
        if sc >= 2:
            continue
        top5.append(r)
        sec_cnt[r["sector"]] = sc + 1
        if len(top5) >= 5:
            break

    # 既存中期保有枠の点検（-15% / 高値-15% / 26週線割れで撤退、+30%で半分利確アラート）
    new_positions = {}
    exits = []
    profit_alerts = []
    for tk, pos in prev_positions.items():
        if tk not in ds["close"].columns:
            continue
        cpx = float(ds["close"].loc[latest_dt, tk])
        if not np.isfinite(cpx):
            continue
        entry_px = float(pos.get("entry_px", cpx))
        peak_px = max(float(pos.get("peak_px", cpx)), cpx)
        pnl_pct = round((cpx / entry_px - 1.0) * 100.0, 1)
        s130 = float(ds["sma130"].loc[latest_dt, tk]) if pd.notna(ds["sma130"].loc[latest_dt, tk]) else 0.0
        nm, _ = univ_map.get(tk, (tk, "その他"))

        trail_stop = peak_px * 0.85 if pnl_pct >= 20.0 else entry_px * 0.85
        if cpx < trail_stop:
            exits.append(f"{tk} {nm}（損切/トレーリング割れ {pnl_pct:+.1f}%）")
            continue
        if s130 > 0 and cpx < s130 * 0.97:
            exits.append(f"{tk} {nm}（26週線割れ {pnl_pct:+.1f}%）")
            continue
        if pnl_pct >= 30.0 and not pos.get("half_taken", False):
            profit_alerts.append(f"{tk} {nm}（{pnl_pct:+.1f}%達成 → 半分利確して恩株化！）")
            pos = dict(pos); pos["half_taken"] = True
        new_positions[tk] = {
            "name": nm, "entry_px": round(entry_px, 1), "peak_px": round(peak_px, 1),
            "entry_date": pos.get("entry_date", str(latest_dt.date())),
            "half_taken": bool(pos.get("half_taken", False)),
        }

    # 空き枠があれば TOP5 から決算警告なし銘柄を補充
    new_adds = []
    for r in top5:
        if len(new_positions) >= MAX_SLOTS:
            break
        if r["ticker"] not in new_positions and not r["earnings_warn"]:
            new_positions[r["ticker"]] = {
                "name": r["name"], "entry_px": r["close"], "peak_px": r["close"],
                "entry_date": str(latest_dt.date()), "half_taken": False,
            }
            new_adds.append(f"{r['ticker']} {r['name']}")

    # 状態保存（同週再実行でサインが消えないよう prev_positions を保持）
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({
            "week_key": week_key,
            "updated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M:%S JST"),
            "prev_positions": prev_positions,
            "positions": new_positions,
        }, f, indent=2, ensure_ascii=False)

    # 日経地合い（週足ベース）
    n225_px = float(n225.iloc[-1])
    n225_1d = round(float(n225.pct_change().iloc[-1] * 100.0), 1)
    n225_above_26w = bool(n225_px > float(n225.rolling(130).mean().iloc[-1]))
    mkt_txt = "🟢 中期上昇（26週線より上）" if n225_above_26w else "🔴 中期調整（26週線割れ・少額分割推奨）"

    # 予算別プラン（15万 / 30万 / 50万円）
    def _plan(budget):
        picked, spent = [], 0.0
        for r in top5:
            c = r["close"] * 100.0
            if spent + c <= budget:
                picked.append(f"{r['ticker']} {r['name']}(約{c/1e4:.1f}万)")
                spent += c
        if not picked:
            return f"予算 ¥{budget:,} では単元不可 → ミニ株で1位に投資"
        return " ＋ ".join(picked) + f" ＝ 計約{spent/1e4:.1f}万（残約{(budget-spent)/1e4:.1f}万）"

    payload = {
        "version": "1.0-Weekly-Under1500",
        "generated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M:%S JST"),
        "mode": mode_label,
        "scanned_count": len(ds["tickers"]),
        "eligible_under1500_count": len(eligible),
        "nikkei225": round(n225_px, 0), "nikkei225_1d_pct": n225_1d,
        "nikkei225_above_26w": n225_above_26w,
        "top5": top5, "top15": ranked_rows[:15],
        "exits": exits, "profit_alerts": profit_alerts, "new_adds": new_adds,
    }
    with open(os.path.join(SIGNALS_DIR, "weekly_under1500.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # スマホ1画面スッキリ版 Markdown 出力
    md = [
        "# 🚀 週1・1,500円以下 中期爆上げスキャナー（月曜10:30版）",
        f"📅 **{now_jst.strftime('%Y-%m-%d %H:%M JST')}（{mode_label}）**｜{len(ds['tickers'])}銘柄スキャン → 1,500円以下 **{len(eligible)}銘柄**  ",
        f"🚦 **中期地合い**: {mkt_txt}（日経 ¥{n225_px:,.0f} {n225_1d:+.1f}%）  ",
        "👉 **鉄則**: **平日は見ない・枠は最大5銘柄・損切-15%（または26週線割れ）・+30%で半分利確**",
        "",
        "### 🏆 今週の1,500円以下・中期爆上げ TOP5（100株 15万円以内）",
    ]
    for i, r in enumerate(top5, 1):
        mc_s = f"{int(r['mcap_oku']):,}億" if r["mcap_oku"] else "-"
        tg_s = "・".join(r["tags"][:2]) if r["tags"] else "上昇基調"
        md.append(f"{i}. **{r['ticker']} {r['name']}**［{r['sector']}］｜**¥{r['close']:,.0f}**（100株 {r['lot_100_man']:.1f}万）｜スコア**{r['total_score']:.0f}**｜評価{r['funda_grade']}｜時価{mc_s}  ")
        md.append(f"　本日 {r['ret_1d_pct']:+.1f}%（出来高{r['vol_pace']:.1f}倍）｜{tg_s}｜損切 ¥{r['stop_px']:,.0f}({r['stop_pct']:+.1f}%) / 目標 ¥{r['tp1_px']:,.0f}(+30%)〜¥{r['tp2_px']:,.0f}(+80%)｜{r['entry_tactic']}")

    md += [
        "",
        "### 💰 予算別・100株買い付け目安（中期枠）",
        f"- **15万円**: {_plan(150_000)}",
        f"- **30万円**: {_plan(300_000)}",
        f"- **50万円**: {_plan(500_000)}",
        "",
        "### 📌 今週の入替・撤退・利確チェック",
        f"- **🔴 撤退サイン**: " + (" ／ ".join(exits) if exits else "なし（保有中ならそのまま継続）"),
        f"- **🎉 +30%半分利確**: " + (" ／ ".join(profit_alerts) if profit_alerts else "なし"),
        f"- **🆕 空き枠の新規候補**: " + (" ／ ".join(new_adds) if new_adds else "枠満杯のため新規入れ替え不要"),
        "",
        "---",
        "<details>",
        "<summary>📋 詳細テーブルを開く（1,500円以下 総合TOP15）</summary>",
        "",
        "| 順位 | コード | 銘柄名 | 業種 | 株価 | 100株 | 総合点 | 評価 | 時価総額 | 20日比 | 60日比 | 損切 | 戦術 |",
        "|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(ranked_rows[:15], 1):
        mc_s = f"{int(r['mcap_oku']):,}億" if r["mcap_oku"] else "-"
        md.append(f"| {i} | **{r['ticker']}** | {r['name']} | {r['sector']} | ¥{r['close']:,.0f} | {r['lot_100_man']:.1f}万 | **{r['total_score']:.0f}** | {r['funda_grade']} | {mc_s} | {r['ret_20d_pct']:+.1f}% | {r['ret_60d_pct']:+.1f}% | ¥{r['stop_px']:,.0f} | {r['entry_tactic']} |")
    md += ["", "</details>"]

    with open(os.path.join(SIGNALS_DIR, "weekly_under1500.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"[Weekly Under-1500 v1.0] Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
