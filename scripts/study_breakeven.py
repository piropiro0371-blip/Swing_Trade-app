"""
「含み益が伸びたら逆指値を建値以上に引き上げる」売り方の予選（2026-12-04）。学習期間（in_sample_end まで）だけを見る。

利確の条件が無い順張りの2戦略（高値ブレイク・窓開け追随）に、次の引き上げを足す。
買い・初期の損切り・引き上げ式の逆指値・最長保有日数は今の設定のまま（引き上げの効果だけを見る）。
  終値が 買値+5% ／ 買値+10% ／ 買値+ATR×1.5 に達したら、逆指値を 買値+往復コスト 以上にする（翌日から有効）

合格ライン（結果を見る前に固定。学習ループと同じ）: 取引200件以上・市場平均（1306）との差がプラス・t値2.0以上。
今のルール（引き上げなし）は比較のために並べるだけで、試行数に数えない。

使い方: python scripts/study_breakeven.py
"""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from src import data, journal
from src.engine import Panel, simulate, stats
from src.research import load_config
from src.strategies import build_signal

VARIANTS = (("+5%", {"be_pct": 0.05}), ("+10%", {"be_pct": 0.10}), ("ATR×1.5", {"be_atr": 1.5}))


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"データ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 学習期間〜{end:%Y-%m-%d}")
    j = journal.load()
    keys, rows = [], []
    for spec in cfg["watch"]:
        if spec["name"] not in ("breakout", "gap_drift"):
            continue
        sig, score, ex0 = build_signal(p, base, spec["name"], spec["params"])
        for tag, kw in (("引き上げなし（今のルール）", {}),) + VARIANTS:
            t = simulate(p, sig, score, dataclasses.replace(ex0, **kw), cost=cost)
            t = t[t["entry_date"] <= end]
            s = stats(t)
            r = t["ret"]
            ok = s.get("n", 0) >= 200 and s["avg_excess"] > 0 and s["t_excess"] >= 2.0
            if kw:
                keys.append(journal.key(spec["name"], {**spec["params"], "exit": f"breakeven_{tag}"}))
            rows.append({"戦略": spec["name"], "案": tag,
                         **{k: s.get(k) for k in ("n", "win_rate", "avg_ret", "avg_excess", "t_excess", "profit_factor", "avg_hold")},
                         "建値付近(±0.5%)の割合": float((r.abs() <= 0.005).mean()),
                         "損(-0.5%未満)の割合": float((r < -0.005).mean()),
                         "+15%超の割合": float((r > 0.15).mean()),
                         "予選": ("通過" if ok else "落選") if kw else "比較用"})
            x = rows[-1]
            print(f"  {spec['name']} {tag}: {x['n']}件 勝率{x['win_rate']:.0%} 平均{x['avg_ret']:+.2%} 差{x['avg_excess']:+.2%} "
                  f"t{x['t_excess']:+.2f} 保有{x['avg_hold']:.1f}日 / 建値付近{x['建値付近(±0.5%)の割合']:.0%} "
                  f"損{x['損(-0.5%未満)の割合']:.0%} +15%超{x['+15%超の割合']:.1%} → {x['予選']}", flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "breakeven_prelim.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
