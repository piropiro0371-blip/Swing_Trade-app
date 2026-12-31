"""
足立武志流の精査版（H037）を学習期間（in_sample_end まで）だけで予選する（2026-12-31）。
株価は読み込み直後に in_sample_end までで切り捨てる（検証期間の値は計算に一切入らない。
売りが学習期間の後にかかる取引は数えない。前回の study_adachi_ma25.py はここが甘かった）。

精査の元: 本人署名の楽天証券コラム（2010〜2026年）・ダイヤモンド・オンライン連載・著書の抜粋。
前回（H032）から直した点: 線が上向きであることを必須に／乖離の上限／「線の2%下を割ったら売る」／
買値の10%下の損切り／100日線の長期条件を外す（本人のルールではない）。
ルールは src/strategies.py の adachi_v2。試すのは次の4通りだけ（結果を見る前に固定）:
  1. 25日線・乖離5%以内
  2. 25日線・乖離3%以内（本人の「できれば2〜3%以内」）
  3. 1 に、TOPIX連動ETF（1306）も同じ局面のときだけ、を足す（比較用。本人の明文ルールではない）
  4. 65日線（週足の13週線の代わり）・乖離10%以内
合格ライン（結果を見る前に固定。学習ループと同じ）: 取引200件以上・市場平均（1306）との差がプラス・t値2.0以上。
本人は勝率より「大きく負けない」ことを重視するため、参考に損益の比率（PF）・-10%超の負けの割合・年ごとの差も出す。

使い方: python scripts/study_adachi_v2.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from src import data, journal
from src.engine import Panel, simulate, stats
from src.research import load_config
from src.strategies import build_signal

NAME = "adachi_v2"
VARIANTS = (("25日線・乖離5%以内", {"ma": 25, "dev_max": 0.05, "market": False}),
            ("25日線・乖離3%以内", {"ma": 25, "dev_max": 0.03, "market": False}),
            ("25日線・乖離5%以内・TOPIXも上向き", {"ma": 25, "dev_max": 0.05, "market": True}),
            ("65日線（13週線の代わり）・乖離10%以内", {"ma": 65, "dev_max": 0.10, "market": False}))


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = px[px["date"] <= end]
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d}", flush=True)
    j = journal.load()
    keys, rows = [], []
    for tag, params in VARIANTS:
        sig, score, ex = build_signal(p, base, NAME, params)
        t = simulate(p, sig, score, ex, cost=cost)          # 学習期間内に売れなかった取引は数えない
        s = stats(t)
        keys.append(journal.key(NAME, params))
        ok = s.get("n", 0) >= 200 and s["avg_excess"] > 0 and s["t_excess"] >= 2.0
        r = t["ret"]
        yr = t.groupby(pd.to_datetime(t["entry_date"]).dt.year)["excess"].mean()
        rows.append({"案": tag, **{k: s.get(k) for k in ("n", "win_rate", "avg_ret", "avg_excess", "t_excess", "profit_factor", "avg_hold")},
                     "-10%超の負け": float((r < -0.10).mean()), "+20%超の勝ち": float((r > 0.20).mean()),
                     "最大の勝ち": float(r.max()), "年ごとの差": " ".join(f"{y}:{v:+.2%}" for y, v in yr.items()),
                     "予選": "通過" if ok else "落選"})
        x = rows[-1]
        print(f"  {tag}: {x['n']}件 勝率{x['win_rate']:.0%} 平均{x['avg_ret']:+.2%} 市場との差{x['avg_excess']:+.2%} "
              f"t{x['t_excess']:+.2f} PF{x['profit_factor']:.2f} 保有{x['avg_hold']:.1f}日 "
              f"-10%超{x['-10%超の負け']:.1%} +20%超{x['+20%超の勝ち']:.1%} 最大{x['最大の勝ち']:+.0%} → {x['予選']}", flush=True)
        print(f"     年ごと: {x['年ごとの差']}", flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "adachi_v2_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
