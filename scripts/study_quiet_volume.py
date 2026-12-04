"""
「出来高急増・値動き静か」（高出来高プレミアム）の予選（2026-12-04）。学習期間（in_sample_end まで）だけを見る。

合格ライン（学習ループと同じ）: 取引200件以上・市場平均（1306）との差がプラス・t値2.0以上。
参考の対照: 同じ流動性の銘柄を条件なしで同じ日数持った場合の市場平均との差（これを上回らなければ、条件に意味がない）。
設定は 出来高順位1位・20日保有 を既定に、順位5位、保有10日・40日の4通り。試行数に数える。

使い方: python scripts/study_quiet_volume.py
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


def control(p: Panel, base, hold: int, cost: float, end: pd.Timestamp) -> float:
    """条件なし: 流動性を満たす全銘柄を翌日寄り付きで買い hold 日目の翌寄りで売った場合の、市場との差の平均。"""
    liquid = (base & (p.turnover(20) >= 1e8))
    o = p.o.where(p.o > 0)
    r = o.shift(-(hold + 1)) / o.shift(-1) - 1 - 2 * cost
    ex = r.sub(r[BENCH] + 2 * cost, axis=0)
    m = ex.where(liquid)
    return float(m.loc[m.index <= end].stack().mean())


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"データ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 学習期間〜{end:%Y-%m-%d}")
    j = journal.load()
    keys, rows = [], []
    for vol_rank, hold in ((1, 20), (5, 20), (1, 10), (1, 40)):
        params = {"vol_rank": vol_rank, "hold": hold}
        sig, score, ex = build_signal(p, base, "quiet_volume", params)
        t = simulate(p, sig, score, ex, cost=cost)
        s = stats(t[t["entry_date"] <= end])
        ctl = control(p, base, hold, cost, end)
        keys.append(journal.key("quiet_volume", params))
        ok = s.get("n", 0) >= 200 and s["avg_excess"] > 0 and s["t_excess"] >= 2.0
        rows.append({"順位": vol_rank, "保有": hold, **{k: s.get(k) for k in ("n", "win_rate", "avg_ret", "avg_excess", "t_excess", "profit_factor")},
                     "条件なしの差": ctl, "予選": "通過" if ok else "落選"})
        print(f"  出来高{vol_rank}位以内・{hold}日: {s.get('n')}件 勝率{s.get('win_rate', 0):.0%} 平均{s.get('avg_ret', 0):+.2%} "
              f"市場との差{s.get('avg_excess', 0):+.2%} t{s.get('t_excess', 0):+.2f} / 条件なし{ctl:+.2%} → {rows[-1]['予選']}", flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "quiet_volume_prelim.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
