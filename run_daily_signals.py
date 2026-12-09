#!/usr/bin/env python3
"""
AlphaForge-JP Ultimate v4.0 — 日本株特化・全部入り最強クオンツ売買システム
========================================================================
1. ユニバース: 日経225最新全銘柄 + 注目テーマ株 約250+銘柄（日本語名・18業種分類）
2. 外部マクロ連動: 日経平均・TOPIX・グロース250・ドル円・SOX半導体・VIX・VIX3M・米10年債
3. 135+ プロ級特徴量:
   - マルチホライズンモメンタム / 日経残差モメンタム / ドル円感応度 / SOX感応度
   - セクター内相対順位＆セクター超過リターン（業種トップリーダー自動抽出）
   - VCPボラ圧縮 / Frog-in-the-Pan滑らか持続性 / Kaufman経路効率 / 非対称ベータ
   - 夜間ギャップ vs 日中需給分離 / 上昇日出来高比率 / Amihud非流動性
4. 6系統異種モデル・アンサンブル（完全 Purged 学習）:
   - CatBoost (短中期5-20d) + LightGBM + XGBoost + CatBoost (中期20-40d) + ExtraTrees + Ridge
5. ライブモデル健康診断: 直近60営業日の未知データOOS RankIC & Top10超過リターンを毎日自動監査
6. ファンダメンタル品質ランク(S/A/B/C) & 決算発表日地雷チェック（並列自動取得）
7. プロ実戦執行エンジン:
   - 業種集中キャップ（同一セクター最大3銘柄・最大40%上限）
   - 25位維持ヒステリシス + トレイリング損切り監視（上昇時のみ自動切り上げ）
   - エントリー戦術診断（寄り付き成行OK / 絶好の押し目 / ブレイク初動 / 押し目指値待ち）
   - 2段階利確目安 (+2ATR / +3.5ATR) & 損切ライン (-2ATR, 最大-10%上限)
   - 予算別100株買い付けシミュレーション (30万 / 50万 / 100万 / 300万円)
   - 業種強弱ランキング TOP5 & WORST5 / 空売り警戒ワースト10 / 次点監視10銘柄
"""
import os
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from jp_universe import get_jp_universe

JST = timezone(timedelta(hours=9))
SIGNALS_DIR = "signals"
HISTORY_DIR = os.path.join(SIGNALS_DIR, "history")
os.makedirs(HISTORY_DIR, exist_ok=True)

START_DATE = "2020-01-01"
MACRO_TICKERS = ["^N225", "1306.T", "2516.T", "USDJPY=X", "^SOX", "^VIX", "^VIX3M", "^GSPC", "^TNX"]


def _safe_div(a, b, eps=1e-8):
    return a / (b.replace(0, np.nan) + eps)


def download_panels_batched(tickers, start=START_DATE, batch_size=50):
    """50銘柄ずつのバッチ取得＋リトライでYahoo Financeレート制限を回避"""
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
        time.sleep(0.4)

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


def build_jp_ultimate_dataset(panels, macro_close, univ_map):
    O, H, L, C, V = panels["Open"], panels["High"], panels["Low"], panels["Close"], panels["Volume"].clip(lower=0.0)
    dates = C.index
    tickers = list(C.columns)
    sectors = {t: univ_map.get(t, (t, "その他"))[1] for t in tickers}

    n225 = macro_close["^N225"].reindex(dates).ffill()
    usdjpy = macro_close["USDJPY=X"].reindex(dates).ffill()
    sox = macro_close["^SOX"].reindex(dates).ffill()

    ret1 = C.pct_change(1)
    n225_r1 = n225.pct_change(1)
    fx_r1 = usdjpy.pct_change(1)
    sox_r1 = sox.pct_change(1)

    oc_ret = C / O - 1.0
    gap_ret = O / C.shift(1) - 1.0
    hl_range = (H - L) / C.replace(0, np.nan)

    # 14日ATR
    prev_c = C.shift(1)
    tr_arr = np.maximum((H - L).abs().values, np.maximum((H - prev_c).abs().values, (L - prev_c).abs().values))
    atr14 = pd.DataFrame(tr_arr, index=dates, columns=tickers).rolling(14, min_periods=7).mean()

    # 投資可能条件（東証実戦水準: 日次売買代金 >= 5,000万円、株価 >= 50円、履歴 >= 160日）
    dollar_vol = C * V
    dv20 = dollar_vol.rolling(20, min_periods=5).mean()
    hist_ok = C.notna().rolling(220, min_periods=150).sum() >= 150
    tradable = (C >= 50.0) & (O >= 50.0) & (dv20 >= 5e7) & hist_ok

    # 市場ベータ・ドル円ベータ・SOXベータ & 残差リターン
    n225_var60 = n225_r1.rolling(60, min_periods=30).var().replace(0, np.nan)
    beta_n225 = ret1.rolling(60, min_periods=30).cov(n225_r1).div(n225_var60, axis=0).clip(-1.0, 4.0)
    resid_r1 = ret1.sub(beta_n225.mul(n225_r1, axis=0))

    fx_var60 = fx_r1.rolling(60, min_periods=30).var().replace(0, np.nan)
    beta_fx = ret1.rolling(60, min_periods=30).cov(fx_r1).div(fx_var60, axis=0).clip(-3.0, 5.0)
    # ドル円トレンド × 銘柄の円安感応度（円安局面で輸出株優位を自動捕捉！）
    fx_tailwind_20d = beta_fx.mul(usdjpy.pct_change(20), axis=0)

    sox_var60 = sox_r1.rolling(60, min_periods=30).var().replace(0, np.nan)
    beta_sox = ret1.rolling(60, min_periods=30).cov(sox_r1).div(sox_var60, axis=0).clip(-1.0, 3.0)
    sox_tailwind_20d = beta_sox.mul(sox.pct_change(20), axis=0)

    feats = {}
    # 1. マルチホライズン・モメンタム
    for w in [1, 2, 3, 5, 10, 20, 40, 60, 120, 240]:
        feats[f"ret_{w}d"] = C.pct_change(w)
    feats["mom_240_20"] = C.shift(20) / C.shift(240) - 1.0
    feats["mom_120_10"] = C.shift(10) / C.shift(120) - 1.0
    feats["mom_60_5"]   = C.shift(5)  / C.shift(60)  - 1.0
    feats["mom_accel_5_20"]  = feats["ret_5d"] - feats["ret_20d"] / 4.0
    feats["mom_accel_20_60"] = feats["ret_20d"] - feats["ret_60d"] / 3.0

    # 2. 日経残差・ドル円連動・SOX連動
    for w in [5, 10, 20, 60, 120]:
        feats[f"resid_mom_{w}d"] = resid_r1.rolling(w, min_periods=max(3, w // 2)).sum()
        feats[f"rel_n225_{w}d"] = feats[f"ret_{w}d"].sub(n225.pct_change(w), axis=0)
    feats["beta_n225"] = beta_n225
    feats["beta_fx"] = beta_fx
    feats["beta_sox"] = beta_sox
    feats["fx_tailwind_20d"] = fx_tailwind_20d
    feats["sox_tailwind_20d"] = sox_tailwind_20d

    # 3. セクター内相対モメンタム＆業種内リーダー度（同業種で一番強い銘柄を抽出！）
    sec_series = pd.Series(sectors)
    for w in [5, 20, 60]:
        df_r = feats[f"ret_{w}d"]
        sec_mean = pd.DataFrame(np.nan, index=df_r.index, columns=df_r.columns)
        for _sec_val, _grp_cols in sec_series.groupby(sec_series).groups.items():
            _cols = [c for c in _grp_cols if c in df_r.columns]
            if _cols:
                _ms = df_r[_cols].mean(axis=1)
                for _c in _cols:
                    sec_mean[_c] = _ms
        feats[f"sec_excess_{w}d"] = df_r - sec_mean
        feats[f"sec_mom_{w}d"] = sec_mean

    # 4. ボラティリティ・VCPスクイーズ・リスク調整リターン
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

    # 5. 日本株で効く夜間ギャップ vs 日中需給 & レンジ・歪度
    feats["oc_ret_1d"] = oc_ret
    feats["gap_ret_1d"] = gap_ret
    feats["overnight_cum_20d"] = gap_ret.rolling(20, min_periods=10).sum()
    feats["intraday_cum_20d"]  = oc_ret.rolling(20, min_periods=10).sum()
    feats["intraday_vs_gap"]   = feats["intraday_cum_20d"] - feats["overnight_cum_20d"]
    feats["hl_range_5d"]  = hl_range.rolling(5, min_periods=3).mean()
    feats["hl_range_20d"] = hl_range.rolling(20, min_periods=10).mean()
    feats["hl_squeeze"]   = _safe_div(feats["hl_range_5d"], feats["hl_range_20d"])

    neg_ret = ret1.clip(upper=0.0)
    feats["downside_vol_20d"] = np.sqrt((neg_ret ** 2).rolling(20, min_periods=12).mean())
    feats["skew_20d"] = ret1.rolling(20, min_periods=15).skew().clip(-5, 5)
    feats["skew_60d"] = ret1.rolling(60, min_periods=30).skew().clip(-5, 5)
    feats["pos_days_20d"] = (ret1 > 0).rolling(20, min_periods=10).mean()
    feats["pos_days_60d"] = (ret1 > 0).rolling(60, min_periods=30).mean()

    # 6. 日本株定番の移動平均 (5 / 25 / 75 / 200日線!)・ブレイクアウト・RSI・MACD
    sma5   = C.rolling(5).mean()
    sma10  = C.rolling(10).mean()
    sma25  = C.rolling(25).mean()
    sma75  = C.rolling(75).mean()
    sma200 = C.rolling(200).mean()
    feats["dist_sma5"]   = C / sma5 - 1.0
    feats["dist_sma10"]  = C / sma10 - 1.0
    feats["dist_sma25"]  = C / sma25 - 1.0
    feats["dist_sma75"]  = C / sma75 - 1.0
    feats["dist_sma200"] = C / sma200 - 1.0
    feats["sma5_over_25"]   = sma5 / sma25 - 1.0
    feats["sma25_over_75"]  = sma25 / sma75 - 1.0
    feats["sma75_over_200"] = sma75 / sma200 - 1.0
    feats["bb_z25"] = _safe_div(C - sma25, C.rolling(25).std()).clip(-5, 5)

    for w in [20, 60, 240]:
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

    # 7. 出来高・資金流入・Frog-in-the-Pan・非対称ベータ・押し目複合
    feats["log_dv20"] = np.log1p(dv20.clip(lower=0.0))
    feats["vol_surge_1_20"] = _safe_div(V, V.rolling(20, min_periods=10).mean()).clip(0, 10)
    feats["vol_surge_5_20"] = _safe_div(V.rolling(5, min_periods=3).mean(), V.rolling(20, min_periods=10).mean()).clip(0, 10)
    feats["vol_surge_5_60"] = _safe_div(V.rolling(5, min_periods=3).mean(), V.rolling(60, min_periods=20).mean()).clip(0, 10)
    feats["up_vol_ratio_20d"] = _safe_div(V.where(ret1 > 0, 0.0).rolling(20, min_periods=10).sum(),
                                          V.rolling(20, min_periods=10).sum()).clip(0, 1)
    feats["amihud_20d"] = np.log1p((ret1.abs() / (dollar_vol / 1e8 + 1e-6)).rolling(20, min_periods=10).mean().clip(lower=0))
    feats["vol_weighted_ret_10d"] = _safe_div((ret1 * V).rolling(10, min_periods=5).sum(), V.rolling(10, min_periods=5).sum())

    for w in [20, 60, 120]:
        cum_r = C.pct_change(w)
        pf = (ret1 > 0).rolling(w, min_periods=w // 2).mean()
        nf = (ret1 < 0).rolling(w, min_periods=w // 2).mean()
        feats[f"fip_smooth_{w}d"] = np.sign(cum_r) * (pf - nf)
        feats[f"eff_ratio_{w}d"] = cum_r / (ret1.abs().rolling(w, min_periods=w // 2).sum().replace(0, np.nan) + 1e-6)

    m_up, m_dn = n225_r1.where(n225_r1 > 0), n225_r1.where(n225_r1 < 0)
    b_up = ret1.where(n225_r1 > 0).rolling(120, min_periods=20).cov(m_up).div(m_up.rolling(120, min_periods=20).var().replace(0, np.nan), axis=0).clip(-1, 4)
    b_dn = ret1.where(n225_r1 < 0).rolling(120, min_periods=20).cov(m_dn).div(m_dn.rolling(120, min_periods=20).var().replace(0, np.nan), axis=0).clip(-1, 4)
    feats["beta_up_120"] = b_up
    feats["beta_dn_120"] = b_dn
    feats["beta_asym_120"] = b_up - b_dn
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

    # クロスセクショナル順位 (0..1)
    cs_keys = [
        "ret_5d","ret_20d","ret_60d","ret_120d","mom_240_20","mom_accel_5_20",
        "resid_mom_20d","resid_mom_60d","sec_excess_20d","sec_mom_20d",
        "sharpe_20d","sharpe_60d","resid_sharpe_20d","fx_tailwind_20d","sox_tailwind_20d",
        "vol_20d","vol_ratio_5_20","dist_high_240d","dist_sma25","rsi_14",
        "up_vol_ratio_20d","vol_surge_5_20","intraday_cum_20d","log_dv20"
    ]
    for k in cs_keys:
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

    # 2種類の超過リターンターゲット: 短中期(5-20d) & 中期スイング(20-40d)
    o_t1 = O.shift(-1)
    v20_arr = vol20.values.astype(np.float32)
    fwd_ex = {}
    fwd_raw = {}
    for h in [5, 10, 20, 40]:
        r = (O.shift(-(1 + h)) / o_t1 - 1.0).replace([np.inf, -np.inf], np.nan).clip(-0.7, 2.5).values.astype(np.float32)
        fwd_raw[h] = r
        fwd_ex[h] = (r - np.nanmean(r, axis=1, keepdims=True)) / (v20_arr * np.sqrt(h) + 0.01)

    y_short = np.clip(0.20 * fwd_ex[5] + 0.40 * fwd_ex[10] + 0.40 * fwd_ex[20], -3.5, 3.5).astype(np.float32)
    y_swing = np.clip(0.50 * fwd_ex[20] + 0.50 * fwd_ex[40], -3.5, 3.5).astype(np.float32)

    return {
        "X": X, "y_short": y_short, "y_swing": y_swing, "fwd20_raw": fwd_raw[20],
        "tradable": tradable.fillna(False).values,
        "dates": dates, "tickers": tickers, "sectors": sectors,
        "close": C, "vol20": vol20, "atr14": atr14, "sma5": sma5, "sma25": sma25, "sma75": sma75,
        "rsi14": feats["rsi_14"] * 100.0, "dist_high_240d": feats["dist_high_240d"],
        "vol_surge_5_20": feats["vol_surge_5_20"],
        "ret1": ret1, "ret5": feats["ret_5d"], "ret20": feats["ret_20d"], "ret60": feats["ret_60d"],
        "n_features": n_f,
    }


def _gather(X, y, trad, day_idxs):
    xs, ys = [], []
    for i in day_idxs:
        m = trad[i] & np.isfinite(y[i])
        if m.sum() >= 20:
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


def run_live_health_check(ds):
    """直近60営業日のPurgedミニ・ウォークフォワード検証（モデルの現在の健康診断！）"""
    X, y_s, trad = ds["X"], ds["y_short"], ds["tradable"]
    n_d = X.shape[0]
    test_end = n_d - 22
    test_start = max(350, test_end - 45)
    train_end = test_start - 25
    val_start = max(240, train_end - 100)
    if train_end - 240 < 150:
        return {"status": "⚪ データ不足", "rank_ic_20d": 0.0, "top10_excess_20d_pct": 0.0}

    X_tr, y_tr = _gather(X, y_s, trad, np.arange(240, val_start, 3))
    X_va, y_va = _gather(X, y_s, trad, np.arange(val_start, train_end, 2))
    m_lgb = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
                              min_child_samples=100, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
                              reg_alpha=4.0, reg_lambda=25.0, random_state=77, n_jobs=-1, verbosity=-1)
    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
    m_xgb = xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=100,
                             subsample=0.75, colsample_bytree=0.5, reg_alpha=4.0, reg_lambda=25.0,
                             tree_method="hist", early_stopping_rounds=30, random_state=77, n_jobs=-1, verbosity=0)
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    test_idxs = np.arange(test_start, test_end)
    p = 0.5 * _predict_slice(m_lgb, X, trad, test_idxs, ds["dates"], ds["tickers"]) +         0.5 * _predict_slice(m_xgb, X, trad, test_idxs, ds["dates"], ds["tickers"])
    fwd20 = pd.DataFrame(ds["fwd20_raw"][test_idxs], index=ds["dates"][test_idxs], columns=ds["tickers"])

    ics, top_ex = [], []
    for dt in p.index:
        v = p.loc[dt].notna() & fwd20.loc[dt].notna()
        if v.sum() >= 40:
            s1, s2 = p.loc[dt][v], fwd20.loc[dt][v]
            ics.append(spearmanr(s1, s2).statistic)
            top10_r = s2.loc[s1.nlargest(10).index].mean()
            top_ex.append(top10_r - s2.mean())

    mean_ic = float(np.nanmean(ics)) if ics else 0.0
    mean_ex = float(np.nanmean(top_ex) * 100.0) if top_ex else 0.0
    if mean_ic >= 0.03 and mean_ex > 0.5:
        st = "🟢 好調（直近相場にモデルが強く噛み合い中）"
    elif mean_ic >= 0.0 or mean_ex >= 0.0:
        st = "🟡 普通（標準稼働・本命絞り推奨）"
    else:
        st = "🔴 要警戒（直近は相場ローテーション転換期・ポジション控えめ推奨）"
    return {
        "status": st,
        "rank_ic_20d": round(mean_ic, 4),
        "top10_excess_20d_pct": round(mean_ex, 2),
        "eval_window": f"{ds['dates'][test_start].date()} ~ {ds['dates'][test_end-1].date()}"
    }


def train_6model_ensemble(ds, recent_days=10):
    """6系統異種モデル・マルチホライズン・アンサンブル学習（完全パージ済み）"""
    X, y_s, y_l, trad = ds["X"], ds["y_short"], ds["y_swing"], ds["tradable"]
    n_d = X.shape[0]
    pred_idxs = np.arange(max(0, n_d - recent_days), n_d)

    # 短中期モデル用 (22日パージ)
    tr_end_s = n_d - 22
    va_st_s  = max(240, tr_end_s - 126)
    X_tr_s, y_tr_s = _gather(X, y_s, trad, np.arange(240, va_st_s, 2))
    X_va_s, y_va_s = _gather(X, y_s, trad, np.arange(va_st_s, tr_end_s, 2))
    X_al_s, y_al_s = _gather(X, y_s, trad, np.arange(240, tr_end_s, 2))

    # 中期スイングモデル用 (42日パージ)
    tr_end_l = n_d - 42
    va_st_l  = max(240, tr_end_l - 126)
    X_tr_l, y_tr_l = _gather(X, y_l, trad, np.arange(240, va_st_l, 2))
    X_va_l, y_va_l = _gather(X, y_l, trad, np.arange(va_st_l, tr_end_l, 2))

    # 1. CatBoost Short-Mid (24%)
    m1 = CatBoostRegressor(iterations=550, learning_rate=0.03, depth=5, l2_leaf_reg=25.0, random_seed=42, thread_count=-1, verbose=0)
    m1.fit(X_tr_s, y_tr_s, eval_set=(X_va_s, y_va_s), early_stopping_rounds=40, verbose=False)

    # 2. LightGBM Short-Mid (20%)
    m2 = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.025, num_leaves=15, max_depth=4,
                           min_child_samples=120, subsample=0.75, subsample_freq=1, colsample_bytree=0.45,
                           reg_alpha=4.0, reg_lambda=25.0, random_state=42, n_jobs=-1, verbosity=-1)
    m2.fit(X_tr_s, y_tr_s, eval_set=[(X_va_s, y_va_s)], callbacks=[lgb.early_stopping(40, verbose=False)])

    # 3. XGBoost Short-Mid (20%)
    m3 = xgb.XGBRegressor(n_estimators=600, learning_rate=0.025, max_depth=4, min_child_weight=120,
                          subsample=0.75, colsample_bytree=0.45, reg_alpha=4.0, reg_lambda=25.0,
                          tree_method="hist", early_stopping_rounds=40, random_state=42, n_jobs=-1, verbosity=0)
    m3.fit(X_tr_s, y_tr_s, eval_set=[(X_va_s, y_va_s)], verbose=False)

    # 4. CatBoost Swing 20-40d (16% — 短期ノイズ排除!)
    m4 = CatBoostRegressor(iterations=500, learning_rate=0.03, depth=5, l2_leaf_reg=30.0, random_seed=142, thread_count=-1, verbose=0)
    m4.fit(X_tr_l, y_tr_l, eval_set=(X_va_l, y_va_l), early_stopping_rounds=40, verbose=False)

    # 5. ExtraTrees Bagging (10% — 低相関バギング系!)
    idx_sub = np.arange(0, len(X_al_s), 2)
    m5 = ExtraTreesRegressor(n_estimators=120, max_depth=10, min_samples_leaf=80, max_features=0.35, random_state=42, n_jobs=-1)
    m5.fit(X_al_s[idx_sub], y_al_s[idx_sub])

    # 6. Ridge L2 Linear (10% — 過学習アンカー!)
    m6 = Ridge(alpha=8000.0)
    m6.fit(X_al_s, y_al_s)

    model_specs = [
        ("cat_s", m1, 0.24), ("lgb_s", m2, 0.20), ("xgb_s", m3, 0.20),
        ("cat_l", m4, 0.16), ("et_s",  m5, 0.10), ("rg_s",  m6, 0.10),
    ]
    per_model_latest = {}
    blended = None
    for tag, mod, w in model_specs:
        z_df = _predict_slice(mod, X, trad, pred_idxs, ds["dates"], ds["tickers"])
        per_model_latest[tag] = z_df.iloc[-1]
        blended = (w * z_df) if blended is None else (blended + w * z_df)

    # EMA(span=4) 平滑化でノイズ＆過剰回転を防止
    ens_df = blended.ewm(span=4, min_periods=1).mean()
    final_scores = ens_df.iloc[-1].dropna().sort_values(ascending=False)

    # モデル間一致度（6モデル中何個がプラス評価か）も計算!
    agree_cnt = pd.Series(0, index=final_scores.index)
    for tag in per_model_latest:
        agree_cnt = agree_cnt + (per_model_latest[tag].reindex(final_scores.index).fillna(0) > 0.3).astype(int)
    return final_scores, agree_cnt


def fetch_fundamentals_and_earnings(tickers, today_jst):
    """上位候補・保有銘柄のファンダ品質＆決算発表日（地雷チェック）を並列取得"""
    out = {}
    def _one(tk):
        res = {"earnings_date": None, "earnings_warn": False, "per": None, "pbr": None, "roe_pct": None, "rev_g_pct": None, "div_pct": None, "funda_grade": "B"}
        try:
            t_obj = yf.Ticker(tk)
            info = t_obj.info or {}
            per = info.get("forwardPE") or info.get("trailingPE")
            pbr = info.get("priceToBook")
            roe = info.get("returnOnEquity")
            rev_g = info.get("revenueGrowth")
            div_y = info.get("dividendYield")
            res["per"] = round(float(per), 1) if (per and 0 < per < 500) else None
            res["pbr"] = round(float(pbr), 2) if (pbr and 0 < pbr < 50) else None
            res["roe_pct"] = round(float(roe * 100), 1) if (roe is not None and -1 < roe < 3) else None
            res["rev_g_pct"] = round(float(rev_g * 100), 1) if (rev_g is not None and -1 < rev_g < 5) else None
            if div_y is not None:
                # yfinance sometimes returns pct (e.g. 2.5) or decimal (0.025)
                res["div_pct"] = round(float(div_y if div_y > 0.25 else div_y * 100), 2)

            # ファンダ品質採点 (S / A / B / C)
            pts = 0
            if res["roe_pct"] is not None:
                pts += 2 if res["roe_pct"] >= 12 else (1 if res["roe_pct"] >= 7 else -1)
            if res["rev_g_pct"] is not None:
                pts += 2 if res["rev_g_pct"] >= 10 else (1 if res["rev_g_pct"] >= 3 else -1)
            if res["per"] is not None:
                pts += 1 if res["per"] <= 22 else (-1 if res["per"] > 60 else 0)
            if res["pbr"] is not None and res["pbr"] <= 1.5:
                pts += 1
            res["funda_grade"] = "S" if pts >= 4 else ("A" if pts >= 2 else ("B" if pts >= 0 else "C"))

            # 決算日チェック
            cal = None
            try:
                cal = t_obj.calendar
            except Exception:
                cal = None
            ed = None
            if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
                ed_raw = cal["Earnings Date"][0]
                ed = pd.to_datetime(ed_raw).date()
            if ed is not None:
                res["earnings_date"] = str(ed)
                days_diff = (ed - today_jst.date()).days
                if 0 <= days_diff <= 7:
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


def diagnose_entry_tactic(close_px, sma5, sma25, rsi14, dist_hi240, vol_surge, ret5_pct):
    """プロ基準のエントリー戦術を自動診断（高値掴み・逆張り癖を防止！）"""
    dist5 = (close_px / sma5 - 1.0) * 100.0 if (np.isfinite(sma5) and sma5 > 0) else 0.0
    if dist5 > 5.0 or rsi14 > 75.0:
        limit_px = round(float(sma5 * 1.005), 0) if np.isfinite(sma5) else round(close_px * 0.97, 0)
        return f"⏳ 過熱・押し目待ち（指値目安 ¥{limit_px:,.0f}付近）"
    if dist_hi240 >= -0.03 and vol_surge >= 1.15:
        return "🚀 高値ブレイク初動（寄り付き成行OK）"
    if ret5_pct < -1.0 and close_px >= sma25 * 0.98:
        return "💎 上昇トレンド内の押し目（好エントリー）"
    return "🎯 寄り付き成行OK"


def calc_stops_and_targets(close_px, atr_val, is_short=False):
    atr = atr_val if (np.isfinite(atr_val) and atr_val > 0) else close_px * 0.03
    if not is_short:
        s_dist = np.clip(2.0 * atr, close_px * 0.04, close_px * 0.10)  # 最大 -10% で徹底防御!
        tp1_d  = np.clip(2.0 * atr, close_px * 0.05, close_px * 0.15)
        tp2_d  = np.clip(3.5 * atr, close_px * 0.08, close_px * 0.25)
        return (
            round(float(close_px - s_dist), 1), round(float(-s_dist / close_px * 100), 1),
            round(float(close_px + tp1_d), 1),  round(float(tp1_d / close_px * 100), 1),
            round(float(close_px + tp2_d), 1),  round(float(tp2_d / close_px * 100), 1),
        )
    else:
        s_dist = np.clip(2.0 * atr, close_px * 0.04, close_px * 0.10)
        tp_d   = np.clip(3.0 * atr, close_px * 0.06, close_px * 0.20)
        return (
            round(float(close_px + s_dist), 1), round(float(s_dist / close_px * 100), 1),
            round(float(close_px - tp_d), 1),   round(float(-tp_d / close_px * 100), 1),
        )


def simulate_budget_plan(portfolio_rows, budget_jpy, cash_ratio=0.0):
    """予算（円）に対して100株単元でリアルに買える最適プランを自動生成"""
    usable = budget_jpy * (1.0 - cash_ratio)
    # 評価順 × 比率大の優先順で100株ずつ割り当て
    ranked = sorted(portfolio_rows, key=lambda r: (1 if r.get("earnings_warn") else 0, -(r["weight_pct"] * 0.65 + max(0, 14 - r["rank"]) * 1.4)))
    buys = []
    spent = 0.0
    # Pass 1: 優先順に最低1単元ずつ（予算内・決算警告なし優先）
    for r in ranked:
        lot_cost = r["close"] * 100.0
        if spent + lot_cost <= usable:
            buys.append({"ticker": r["ticker"], "name": r["name"], "shares": 100, "cost": lot_cost, "target_w": r["weight_pct"]})
            spent += lot_cost
            if len(buys) >= 6:
                break
    # Pass 2: 余剰が大きければ上位銘柄に100株追加（比率超過しない範囲）
    for item in buys:
        lot_cost = item["cost"]
        if spent + lot_cost <= usable and (item["cost"] + lot_cost) / max(usable, 1) <= min(0.45, item["target_w"] / 100.0 * 1.8):
            item["shares"] += 100
            item["cost"] += lot_cost
            spent += lot_cost

    if not buys:
        return f"予算 ¥{budget_jpy:,} では単元株（100株）購入不可 → ミニ株（S株/かぶミニ）で本命TOP5に分割投資"
    parts = [f"{b['ticker']} {b['name']} {b['shares']}株(約{b['cost']/1e4:.1f}万)" for b in buys]
    rem = budget_jpy - spent
    return " ＋ ".join(parts) + f" ＝ 計約{spent/1e4:.1f}万円（現金残 約{rem/1e4:.1f}万円）"


def main():
    t0 = time.time()
    now_jst = datetime.now(JST)
    print(f"[AlphaForge-JP Ultimate v4.0] Starting at {now_jst.strftime('%Y-%m-%d %H:%M JST')}")

    univ_map = get_jp_universe()
    jp_tickers = sorted(list(univ_map.keys()))
    print(f"Universe loaded: {len(jp_tickers)} JP stocks")

    jp_panels = download_panels_batched(jp_tickers, start=START_DATE, batch_size=50)
    macro_panels = download_panels_batched(MACRO_TICKERS, start=START_DATE, batch_size=20)
    macro_close = macro_panels["Close"]

    ds = build_jp_ultimate_dataset(jp_panels, macro_close, univ_map)
    print(f"Dataset ready: {len(ds['tickers'])} valid stocks x {ds['n_features']} features (latest: {ds['dates'][-1].date()})")

    # 1. ライブモデル健康診断 (直近60営業日のOOS精度)
    health = run_live_health_check(ds)
    print(f"Model Health Check: {health}")

    # 2. 6系統異種モデル・アンサンブル学習＆最新スコア予測
    scores, agree_cnt = train_6model_ensemble(ds, recent_days=10)
    latest_dt = ds["dates"][-1]

    # 3. 市場コンディション（4段階レジーム＆推奨キャッシュ比率）
    n225 = macro_close["^N225"].dropna()
    topix = macro_close["1306.T"].dropna() if "1306.T" in macro_close.columns else n225
    usdjpy = macro_close["USDJPY=X"].dropna()
    sox = macro_close["^SOX"].dropna()
    vix = macro_close["^VIX"].dropna()
    vix3m = macro_close["^VIX3M"].dropna()

    n225_above_25 = bool(n225.iloc[-1] > n225.rolling(25).mean().iloc[-1])
    n225_above_75 = bool(n225.iloc[-1] > n225.rolling(75).mean().iloc[-1])
    n225_above_200 = bool(n225.iloc[-1] > n225.rolling(200).mean().iloc[-1])
    vix_now = float(vix.iloc[-1])
    vix_ratio = float(vix_now / vix3m.iloc[-1])
    n225_vol20 = float(n225.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252) * 100)

    if vix_now >= 30 or vix_ratio >= 1.05 or (not n225_above_200 and n225_vol20 >= 28):
        regime_label = "🔴 暴落警戒（キャッシュ厚め60%・新規買い見送り推奨）"
        rec_cash_pct = 60
    elif (not n225_above_25) and (not n225_above_75):
        regime_label = "🟡 やや警戒（調整局面：現金30%確保・本命3銘柄＆損切り厳守）"
        rec_cash_pct = 30
    elif n225_above_25 and n225_above_75 and vix_now < 20:
        regime_label = "🟢 強気リスクオン（現物100%フル稼働OK）"
        rec_cash_pct = 0
    else:
        regime_label = "🔵 選別上昇（通常運用・現金10%余裕あり）"
        rec_cash_pct = 10

    market_status = {
        "jp_date": str(n225.index[-1].date()),
        "nikkei225": round(float(n225.iloc[-1]), 1),
        "nikkei225_1d_pct": round(float(n225.pct_change().iloc[-1] * 100), 2),
        "nikkei225_5d_pct": round(float(n225.pct_change(5).iloc[-1] * 100), 2),
        "usdjpy": round(float(usdjpy.iloc[-1]), 2),
        "usdjpy_5d_pct": round(float(usdjpy.pct_change(5).iloc[-1] * 100), 2),
        "sox_1d_pct": round(float(sox.pct_change().iloc[-1] * 100), 2),
        "sox_5d_pct": round(float(sox.pct_change(5).iloc[-1] * 100), 2),
        "vix": round(vix_now, 2),
        "vix_ratio": round(vix_ratio, 3),
        "n225_vol20_ann_pct": round(n225_vol20, 1),
        "n225_above_25": n225_above_25,
        "n225_above_75": n225_above_75,
        "n225_above_200": n225_above_200,
        "regime_label": regime_label,
        "recommended_cash_pct": rec_cash_pct,
    }

    # 4. ポートフォリオ構築（Top-10 / 25位維持ヒステリシス + 同一セクター最大3銘柄上限 + トレイリングストップ監視）
    state_path = os.path.join(SIGNALS_DIR, "state_jp.json")
    prev_state = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                prev_state = json.load(f)
        except Exception:
            prev_state = {}
    sig_date_str = str(latest_dt.date())
    # 同じ営業日の再実行（夕方16:20→翌朝07:05など）では前営業日の保有リストを維持し、売りサイン消失を防止
    if prev_state.get("updated_date") == sig_date_str and "prev_held" in prev_state:
        raw_prev_held = prev_state.get("prev_held", [])
        prev_stops = prev_state.get("prev_trailing_stops", {})
    else:
        raw_prev_held = prev_state.get("held", [])
        prev_stops = prev_state.get("trailing_stops", {})
    prev_held = [t for t in raw_prev_held if t in ds["close"].columns]

    # トレイリング損切りチェック
    stop_triggered = []
    for t in prev_held:
        if t in prev_stops:
            cpx = float(ds["close"].loc[latest_dt, t])
            spx = float(prev_stops[t])
            if np.isfinite(cpx) and cpx < spx:
                nm, sec = univ_map.get(t, (t, "その他"))
                stop_triggered.append({
                    "ticker": t, "name": nm, "sector": sec,
                    "close": round(cpx, 1), "stop_price": round(spx, 1),
                    "reason": f"損切りライン割れ (終値 ¥{cpx:,.1f} < ¥{spx:,.1f})"
                })
    stop_set = set(x["ticker"] for x in stop_triggered)

    TOP_K, KEEP_K, MAX_PER_SECTOR = 10, 25, 3
    keep_set = set(scores.index[:KEEP_K])
    new_held = []
    sec_counts = {}

    # まず既存保有のうちバッファ内＆損切り未発動を維持
    for t in prev_held:
        if t in keep_set and t not in stop_set:
            sec = ds["sectors"].get(t, "その他")
            if sec_counts.get(sec, 0) < MAX_PER_SECTOR:
                new_held.append(t)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

    # 不足分をスコア上位から補充（セクター上限遵守）
    for t in scores.index:
        if len(new_held) >= TOP_K:
            break
        if t in new_held or t in stop_set:
            continue
        sec = ds["sectors"].get(t, "その他")
        if sec_counts.get(sec, 0) < MAX_PER_SECTOR:
            new_held.append(t)
            sec_counts[sec] = sec_counts.get(sec, 0) + 1

    # 逆ボラ＋スコア加重（単一銘柄最大18%・同一セクター最大40%）
    ref_floor = float(scores.iloc[min(len(scores) - 1, KEEP_K)])
    s_vals = np.maximum(scores.loc[new_held].values - ref_floor, 0.1) ** 1.2
    v_vals = ds["vol20"].loc[latest_dt, new_held].clip(lower=0.008, upper=0.12).fillna(0.025).values
    raw_w = s_vals / (v_vals ** 1.0)
    raw_w = raw_w / raw_w.sum()
    for _ in range(6):
        raw_w = np.minimum(raw_w, 0.18)
        # セクター40%上限
        sec_w = {}
        for t, wv in zip(new_held, raw_w):
            sc = ds["sectors"].get(t, "その他")
            sec_w[sc] = sec_w.get(sc, 0.0) + wv
        for idx_i, t in enumerate(new_held):
            sc = ds["sectors"].get(t, "その他")
            if sec_w[sc] > 0.40:
                raw_w[idx_i] *= (0.40 / sec_w[sc])
        raw_w = raw_w / raw_w.sum()

    # 5. 上位22銘柄＋保有銘柄のファンダ品質＆決算日地雷チェックを並列取得
    inspect_tickers = list(dict.fromkeys(new_held + list(scores.index[:22])))
    funda_map = fetch_fundamentals_and_earnings(inspect_tickers, now_jst)

    prev_set = set(prev_held)
    new_set = set(new_held)
    new_buys = [t for t in new_held if t not in prev_set]
    rank_drops = [t for t in prev_held if (t not in new_set and t not in stop_set)]

    rows = []
    new_trailing_stops = {}
    for t, w in sorted(zip(new_held, raw_w), key=lambda x: -x[1]):
        nm, sec = univ_map.get(t, (t, "その他"))
        rk = int(scores.index.get_loc(t)) + 1
        cpx = float(ds["close"].loc[latest_dt, t])
        atr = float(ds["atr14"].loc[latest_dt, t])
        st_px, st_pct, tp1_px, tp1_pct, tp2_px, tp2_pct = calc_stops_and_targets(cpx, atr, is_short=False)
        if t in prev_stops and t not in new_buys:
            st_px = round(max(st_px, float(prev_stops[t])), 1)
            st_pct = round((st_px / cpx - 1.0) * 100.0, 1)
        new_trailing_stops[t] = st_px

        r1 = float(ds["ret1"].loc[latest_dt, t] * 100) if pd.notna(ds["ret1"].loc[latest_dt, t]) else 0.0
        r5 = float(ds["ret5"].loc[latest_dt, t] * 100) if pd.notna(ds["ret5"].loc[latest_dt, t]) else 0.0
        r20 = float(ds["ret20"].loc[latest_dt, t] * 100) if pd.notna(ds["ret20"].loc[latest_dt, t]) else 0.0
        tactic = diagnose_entry_tactic(
            cpx, float(ds["sma5"].loc[latest_dt, t]), float(ds["sma25"].loc[latest_dt, t]),
            float(ds["rsi14"].loc[latest_dt, t]), float(ds["dist_high_240d"].loc[latest_dt, t]),
            float(ds["vol_surge_5_20"].loc[latest_dt, t]), r5
        )
        fm = funda_map.get(t, {})
        if fm.get("earnings_warn"):
            tactic = f"⚠️ 決算跨ぎ注意({fm['earnings_date'][5:]}) / " + tactic

        rows.append({
            "ticker": t, "name": nm, "sector": sec, "rank": rk,
            "action": "NEW_BUY" if (prev_held and t in new_buys) else "HOLD",
            "weight_pct": round(float(w * 100), 1),
            "alpha_z": round(float(scores.loc[t]), 2),
            "model_agree": f"{int(agree_cnt.loc[t])}/6",
            "funda_grade": fm.get("funda_grade", "B"),
            "per": fm.get("per"), "pbr": fm.get("pbr"), "roe_pct": fm.get("roe_pct"), "div_pct": fm.get("div_pct"),
            "earnings_date": fm.get("earnings_date"), "earnings_warn": fm.get("earnings_warn", False),
            "close": round(cpx, 1),
            "lot_100_man_jpy": round(cpx * 100.0 / 10000.0, 1),
            "stop_loss": st_px, "stop_loss_pct": st_pct,
            "tp1": tp1_px, "tp1_pct": tp1_pct, "tp2": tp2_px, "tp2_pct": tp2_pct,
            "entry_tactic": tactic,
            "ret_1d_pct": round(r1, 1), "ret_5d_pct": round(r5, 1), "ret_20d_pct": round(r20, 1),
            "vol20_ann_pct": round(float((ds["vol20"].loc[latest_dt, t] if pd.notna(ds["vol20"].loc[latest_dt, t]) else 0.025) * np.sqrt(252) * 100), 0),
        })

    # 本命 TOP5（決算警告なし優先・比率×順位×モデル一致度）
    top5_picks = sorted(
        rows,
        key=lambda r: (1 if r["earnings_warn"] else 0, -(r["weight_pct"] * 0.65 + max(0, 14 - r["rank"]) * 1.4))
    )[:5]

    # 売却シグナル一覧
    sell_rows = list(stop_triggered)
    for t in rank_drops:
        nm, sec = univ_map.get(t, (t, "その他"))
        rk = int(scores.index.get_loc(t)) + 1 if t in scores.index else 999
        sell_rows.append({"ticker": t, "name": nm, "sector": sec, "current_rank": rk, "reason": f"順位低下 ({rk}位 > {KEEP_K}位枠外)"})

    # 6. セクター強弱ランキング (全18業種)
    sec_df = pd.DataFrame({
        "alpha": scores,
        "sector": [ds["sectors"].get(t, "その他") for t in scores.index],
        "ret5": ds["ret5"].loc[latest_dt, scores.index] * 100,
        "ret20": ds["ret20"].loc[latest_dt, scores.index] * 100,
    })
    sec_agg = sec_df.groupby("sector").agg(
        count=("alpha", "count"),
        mean_alpha=("alpha", "mean"),
        mean_ret5=("ret5", "mean"),
        mean_ret20=("ret20", "mean"),
    )
    sec_agg = sec_agg[sec_agg["count"] >= 3].sort_values("mean_alpha", ascending=False)
    strong_sectors = sec_agg.head(5).reset_index().to_dict("records")
    weak_sectors   = sec_agg.tail(5).iloc[::-1].reset_index().to_dict("records")

    # 7. 空売り警戒・買いNG ワースト10
    worst10 = []
    tot_n = len(scores)
    for t in scores.tail(10).iloc[::-1].index:
        nm, sec = univ_map.get(t, (t, "その他"))
        cpx = float(ds["close"].loc[latest_dt, t])
        atr = float(ds["atr14"].loc[latest_dt, t])
        ss_px, ss_pct, st_px, st_pct = calc_stops_and_targets(cpx, atr, is_short=True)
        worst10.append({
            "rank": int(scores.index.get_loc(t)) + 1, "total": tot_n,
            "ticker": t, "name": nm, "sector": sec,
            "alpha_z": round(float(scores.loc[t]), 2),
            "close": round(cpx, 1),
            "ret_5d_pct": round(float(ds["ret5"].loc[latest_dt, t] * 100) if pd.notna(ds["ret5"].loc[latest_dt, t]) else 0.0, 1),
            "ret_20d_pct": round(float(ds["ret20"].loc[latest_dt, t] * 100) if pd.notna(ds["ret20"].loc[latest_dt, t]) else 0.0, 1),
            "short_stop": ss_px, "short_stop_pct": ss_pct,
            "short_target": st_px, "short_target_pct": st_pct,
        })

    # 8. 次点監視 (11〜20位相当の未保有上位10銘柄)
    watch10 = []
    for t in [c for c in scores.index if c not in new_set][:10]:
        nm, sec = univ_map.get(t, (t, "その他"))
        cpx = float(ds["close"].loc[latest_dt, t])
        fm = funda_map.get(t, {})
        watch10.append({
            "rank": int(scores.index.get_loc(t)) + 1, "ticker": t, "name": nm, "sector": sec,
            "alpha_z": round(float(scores.loc[t]), 2), "funda_grade": fm.get("funda_grade", "B"),
            "close": round(cpx, 1), "lot_100_man_jpy": round(cpx * 100.0 / 10000.0, 1),
            "earnings_warn": fm.get("earnings_warn", False),
        })

    # 9. 予算別シミュレーション (10万 / 30万 / 50万 / 70万 / 90万 / 100万)
    budget_plans = {
        "10万円":  simulate_budget_plan(rows, 100_000, cash_ratio=0.0),
        "30万円":  simulate_budget_plan(rows, 300_000, cash_ratio=rec_cash_pct / 100.0 * 0.5),
        "50万円":  simulate_budget_plan(rows, 500_000, cash_ratio=rec_cash_pct / 100.0 * 0.5),
        "70万円":  simulate_budget_plan(rows, 700_000, cash_ratio=rec_cash_pct / 100.0 * 0.75),
        "90万円":  simulate_budget_plan(rows, 900_000, cash_ratio=rec_cash_pct / 100.0 * 0.9),
        "100万円": simulate_budget_plan(rows, 1_000_000, cash_ratio=rec_cash_pct / 100.0),
    }

    # 状態保存（同日再実行用に前日保有リストも併せて保存）
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({
            "updated_date": sig_date_str,
            "prev_held": prev_held,
            "prev_trailing_stops": prev_stops,
            "held": new_held,
            "trailing_stops": new_trailing_stops,
        }, f, indent=2, ensure_ascii=False)

    payload = {
        "version": "4.0-JP-Ultimate",
        "generated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M:%S JST"),
        "universe_count": len(ds["tickers"]),
        "feature_count": ds["n_features"],
        "models": ["CatBoost-ShortMid", "LightGBM", "XGBoost", "CatBoost-Swing", "ExtraTrees", "Ridge-L2"],
        "market_status": market_status,
        "model_health": health,
        "jp": {
            "signal_date": str(latest_dt.date()),
            "top_k": TOP_K, "keep_k": KEEP_K,
            "is_initial_run": len(prev_held) == 0,
            "new_buys": new_buys, "sell_outs": sell_rows,
            "top5_picks": top5_picks, "top3_picks": top5_picks[:3], "portfolio": rows,
            "budget_plans": budget_plans,
            "strong_sectors": strong_sectors, "weak_sectors": weak_sectors,
            "worst10_short_watch": worst10, "watchlist_next10": watch10,
        }
    }

    for p in [os.path.join(SIGNALS_DIR, "latest.json"), os.path.join(HISTORY_DIR, f"{now_jst.strftime('%Y-%m-%d')}.json")]:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    # Markdown レポート生成（スマホ1画面で5秒で読めるスッキリ型＋詳細は折りたたみ）
    if ("🔴" in regime_label) or ("🔴" in health["status"]):
        conclusion_line = "⚠️ 今日は守り優先・新規買いは最小限または見送り推奨"
    elif ("🟡" in regime_label) or ("🟡" in health["status"]):
        conclusion_line = "🟡 やや慎重相場・本命TOP5から押し目中心に少額エントリー"
    else:
        conclusion_line = "🟢 攻め相場・本命TOP5を中心に通常ルールでエントリーOK"

    reg_short = regime_label.split("（")[0]
    hlth_short = health["status"].split("（")[0]
    upd_short = now_jst.strftime("%m/%d %H:%M JST")

    lines = [
        "# 🇯🇵 AlphaForge-JP v4.0（日本株ブリーフ）",
        f"📅 **{latest_dt.date()} 引け基準**（更新: {upd_short}｜{len(ds['tickers'])}銘柄×{ds['n_features']}特徴量×6モデル）  ",
        f"🚦 **地合い**: {reg_short}（現金{rec_cash_pct}%推奨）｜**モデル**: {hlth_short}（RankIC {health['rank_ic_20d']:+.2f}）  ",
        f"👉 **結論**: **{conclusion_line}**（日経 ¥{market_status['nikkei225']:,.0f} {market_status['nikkei225_1d_pct']:+.1f}%｜ドル円 ¥{market_status['usdjpy']:.2f}｜SOX 5日{market_status['sox_5d_pct']:+.1f}%｜VIX {market_status['vix']}）",
        "",
        "### 🏆 本命 TOP5（100株目安・損切＆利確）",
    ]
    for i_idx, r in enumerate(top5_picks, 1):
        ew = " ⚠️決算" if r.get("earnings_warn") else ""
        lines.append(f"{i_idx}. **{r['ticker']} {r['name']}**｜約{r['lot_100_man_jpy']:.1f}万｜評価{r['funda_grade']}｜{r['model_agree']}一致{ew}  ")
        lines.append(f"　損切 ¥{r['stop_loss']:,.0f} ({r['stop_loss_pct']:+.1f}%) / 利確 ¥{r['tp1']:,.0f}〜¥{r['tp2']:,.0f}（{r['entry_tactic']}）")

    lines += [
        "",
        "### 💰 予算別・100株買い付け目安",
    ]
    for b_label, b_txt in budget_plans.items():
        lines.append(f"- **{b_label}**: {b_txt}")

    if sell_rows:
        sell_txt = " ／ ".join([f"{s['ticker']} {s['name']}（{s['reason']}）" for s in sell_rows])
    else:
        sell_txt = "なし（保有銘柄はキープ）"

    top3_strong = " / ".join([s["sector"] for s in strong_sectors[:3]])
    top3_weak   = " / ".join([s["sector"] for s in weak_sectors[:3]])
    top3_ng     = " / ".join([f"{w['ticker']} {w['name']}" for w in worst10[:3]])
    ew_list = [f"{r['ticker']} {r['name']}(保有)" for r in rows if r.get("earnings_warn")] + [f"{w['ticker']} {w['name']}(次点{w['rank']}位)" for w in watch10 if w.get("earnings_warn")]
    ew_txt = " / ".join(ew_list) if ew_list else "なし"

    lines += [
        "",
        "### 🔴 売りサイン",
        f"- {sell_txt}",
        "",
        "### 📊 相場1行メモ",
        f"- **🔥強い業種**: {top3_strong} ／ **❄️弱い業種**: {top3_weak}",
        f"- **🚫買いNG（空売警戒）**: {top3_ng}",
        f"- **⚠️決算1週間以内**: {ew_txt}",
        "",
        "---",
        "<details>",
        "<summary>📋 詳細データを開く（保有10銘柄・業種フロー・空売り警戒10・次点監視10）</summary>",
        "",
        f"## 📋 日本株 現物 1.0x ポートフォリオ全10銘柄（26位以下または損切割れで機械売却）",
        "| 順位 | コード | 銘柄名 | 業種 | 状態 | 比率 | 100株目安 | 終値 | 損切(-2ATR) | 利確1 / 利確2 | ファンダ | 一致 | エントリー戦術 |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        act = "🆕新規" if r["action"] == "NEW_BUY" else "継続"
        lines.append(
            f"| {r['rank']} | **{r['ticker']}** | {r['name']} | {r['sector']} | {act} | **{r['weight_pct']:.1f}%** | {r['lot_100_man_jpy']:.1f}万 | {r['close']:,.1f} | {r['stop_loss']:,.0f} ({r['stop_loss_pct']:+.1f}%) | {r['tp1']:,.0f} / {r['tp2']:,.0f} | **{r['funda_grade']}** | {r['model_agree']} | {r['entry_tactic']} |"
        )

    lines += [
        "",
        "## 📊 業種（セクター）資金フロー強弱ランキング",
        "- **🔥 資金流入・強い業種 TOP5**: " + " ／ ".join([f"**{s['sector']}** (5日{s['mean_ret5']:+.1f}%, 20日{s['mean_ret20']:+.1f}%)" for s in strong_sectors]),
        "- **❄️ 資金流出・弱い業種 WORST5**: " + " ／ ".join([f"{s['sector']} (5日{s['mean_ret5']:+.1f}%, 20日{s['mean_ret20']:+.1f}%)" for s in weak_sectors]),
        "",
        "## ⚠️ 弱気・空売り警戒ワースト10（買いNG／空売り候補）",
        "| 順位 | コード | 銘柄名 | 業種 | Alpha Z | 終値 | 5日比 | 20日比 | 空売損切上限(+2ATR) | 空売目標(-3ATR) |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for w in worst10:
        lines.append(
            f"| {w['rank']}/{w['total']} | **{w['ticker']}** | {w['name']} | {w['sector']} | {w['alpha_z']:+.2f} | {w['close']:,.1f} | {w['ret_5d_pct']:+.1f}% | {w['ret_20d_pct']:+.1f}% | {w['short_stop']:,.0f} ({w['short_stop_pct']:+.1f}%) | {w['short_target']:,.0f} ({w['short_target_pct']:+.1f}%) |"
        )

    lines += [
        "",
        "## 👀 次点監視リスト（次に繰り上がりそうな注目10銘柄）",
        "| 順位 | コード | 銘柄名 | 業種 | Alpha Z | ファンダ | 100株目安 | 備考 |",
        "|---:|---|---|---|---:|---|---:|---|",
    ]
    for w in watch10:
        note = "⚠️決算1週間以内" if w["earnings_warn"] else "-"
        lines.append(f"| {w['rank']} | **{w['ticker']}** | {w['name']} | {w['sector']} | {w['alpha_z']:+.2f} | {w['funda_grade']} | {w['lot_100_man_jpy']:.1f}万 | {note} |")
    lines += ["", "</details>"]

    with open(os.path.join(SIGNALS_DIR, "latest.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[AlphaForge-JP Ultimate v4.0] Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
