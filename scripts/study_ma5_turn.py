"""
YouTube「【実体験】資金30万から始めるスイングトレードのポイントを3つお話しします。」（【株タン】スイングトレード教室、2026-07-26）
の押し目の型を日足のルールに直し、学習期間（in_sample_end まで）だけで予選する（2026-12-10）。

ルールは src/strategies.py の ma5_turn（動画の説明どおり。週足20週線は日足100日線で代用）。
試すのは動画が示すリスクリワードの範囲の2通りだけ: 1:1.0 と 1:1.5。
合格ライン（結果を見る前に固定。学習ループと同じ）: 取引200件以上・市場平均（1306）との差がプラス・t値2.0以上。

使い方: python scripts/study_ma5_turn.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from src import data, journal
from src.engine import Panel, simulate, stats
from src.research import load_config
from src.strategies import build_signal


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"データ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 学習期間〜{end:%Y-%m-%d}")
    j = journal.load()
    keys, rows = [], []
    for rr in (1.0, 1.5):
        params = {"rr": rr}
        sig, score, ex = build_signal(p, base, "ma5_turn", params)
        t = simulate(p, sig, score, ex, cost=cost)
        t = t[t["entry_date"] <= end]
        s = stats(t)
        keys.append(journal.key("ma5_turn", params))
        ok = s.get("n", 0) >= 200 and s["avg_excess"] > 0 and s["t_excess"] >= 2.0
        reasons = t["reason"].value_counts(normalize=True).round(2).to_dict() if len(t) else {}
        rows.append({"リスクリワード": f"1:{rr}", **{k: s.get(k) for k in ("n", "win_rate", "avg_ret", "avg_excess", "t_excess", "profit_factor", "avg_hold")},
                     "平均の損切り幅": float(t["risk"].mean()) if len(t) else None, "売った理由": reasons,
                     "予選": "通過" if ok else "落選"})
        x = rows[-1]
        print(f"  1:{rr}: {x['n']}件 勝率{x['win_rate']:.0%} 平均{x['avg_ret']:+.2%} 市場との差{x['avg_excess']:+.2%} "
              f"t{x['t_excess']:+.2f} PF{x['profit_factor']:.2f} 保有{x['avg_hold']:.1f}日 損切り幅{x['平均の損切り幅']:.1%} {reasons} → {x['予選']}",
              flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "ma5_turn_prelim.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件")


if __name__ == "__main__":
    main()
