"""
研究リストの予選（2026-12-04 の学習サイクル）。学習期間（in_sample_end まで）の成績だけを見る。

H004 強い業種の中の押し目: 業種の強さを測る期間を 21・63・126日の3通り。
     合格ライン（学習ループと同じ）: 取引200件以上・市場平均との差がプラス・t値2.0以上。
H006 TOPIX連動ETF(1306)のトレンド売買: 終値が N 日移動平均より上なら保有、下なら現金（翌日の寄り付きで売買、
     片道0.1%のコスト）。N は 200・100・50 の3通り。
     合格ライン（結果を見る前に決めた）: 学習期間の年率リターンが持ち続けた場合以上、かつ最大下落が小さい。
     取引回数が少ないため、このシステムの5基準（取引200件以上が前提）では採用の判定はできない。参考扱い。

試した設定はすべて学習ノートの試行数に数える。検証期間の成績はここでは計算しない。
使い方: python scripts/study_h004_h006.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, Panel, simulate, stats
from src.research import load_config
from src.strategies import build_signal


def curve_stats(eq: pd.Series):
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    return float(cagr), float(dd)


def etf_timing(p: Panel, n: int, end: pd.Timestamp, cost: float):
    o, c = p.o[BENCH].ffill(), p.c[BENCH].ffill()
    o = o.where(o > 0, c)
    want = (c > c.rolling(n, min_periods=n).mean())
    start = c.index[200]                       # どの N でも同じ期間で比べる
    cash, units, eq, trades = 1.0, 0.0, [], 0
    idx = c.index[(c.index > start) & (c.index <= end)]
    for d in idx:
        k = c.index.get_loc(d)
        w = bool(want.iloc[k - 1])             # 前日の終値で判断し、当日の寄り付きで売買
        if w and units == 0:
            units, cash, trades = cash * (1 - cost) / o.iloc[k], 0.0, trades + 1
        elif not w and units > 0:
            cash, units = units * o.iloc[k] * (1 - cost), 0.0
        eq.append(cash + units * c.iloc[k])
    eq = pd.Series(eq, index=idx)
    hold = c.loc[idx] / o.loc[idx[0]] * (1 - cost)
    return curve_stats(eq), curve_stats(hold), trades, idx


def main():
    cfg = load_config()
    is_end = pd.Timestamp(cfg["in_sample_end"])
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"データ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 学習期間〜{is_end:%Y-%m-%d}")
    j = journal.load()
    keys, rows = [], []

    print("H004 強い業種の中の押し目")
    for look in (63, 21, 126):
        params = {"look": look, "top": 0.25, "rsi_max": 10}
        sig, score, ex = build_signal(p, base, "sector_pullback", params)
        t = simulate(p, sig, score, ex, cost=cfg["cost_per_side"])
        s = stats(t[t["entry_date"] <= is_end])
        keys.append(journal.key("sector_pullback", params))
        ok = s.get("n", 0) >= 200 and s["avg_excess"] > 0 and s["t_excess"] >= 2.0
        rows.append({"案": f"H004 業種の期間{look}日", **{k: s.get(k) for k in ("n", "win_rate", "avg_ret", "avg_excess", "t_excess", "profit_factor")},
                     "予選": "通過" if ok else "落選"})
        print(f"  期間{look}日: {s.get('n')}件 勝率{s.get('win_rate', 0):.0%} 平均{s.get('avg_ret', 0):+.2%} "
              f"差{s.get('avg_excess', 0):+.2%} t{s.get('t_excess', 0):+.2f} → {rows[-1]['予選']}", flush=True)

    print("H006 TOPIX連動ETFのトレンド売買")
    for n in (200, 100, 50):
        (cagr, dd), (hc, hd), trades, idx = etf_timing(p, n, is_end, cfg["cost_per_side"])
        keys.append(journal.key("etf_timing", {"sma": n}))
        ok = cagr >= hc and dd > hd
        rows.append({"案": f"H006 {n}日線", "n": trades, "年率": cagr, "最大下落": dd, "持ち続け年率": hc, "持ち続け最大下落": hd, "予選": "通過" if ok else "落選"})
        print(f"  {n}日線: 年率{cagr:+.1%} 最大下落{dd:.1%} 売買{trades}回 / 持ち続け 年率{hc:+.1%} 最大下落{hd:.1%} "
              f"({idx[0]:%Y-%m}〜{idx[-1]:%Y-%m}) → {rows[-1]['予選']}", flush=True)

    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h004_h006_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件")


if __name__ == "__main__":
    main()
