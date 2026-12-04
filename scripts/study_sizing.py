"""
資金の伸びを物差しにした、リスクの取り方の検証（2026-12-04）。

売買ルール（買い・売り）は今の設定のまま変えず、資金管理だけを変える。
  損失上限 risk_pct: 1回の損切りで失う額を総資産の 1% / 2% / 3% まで
  同時保有数 max_positions: 1 / 2 / 3 銘柄
  戦略: 押し目買い・高値ブレイク・窓開け追随（各 9通り、計27通り）

手順（結果を見る前に固定）:
  1) 学習期間（in_sample_end まで）だけで20万円の推移を計算する。
  2) 各戦略で、最大の落ち込みが -25% 以内の設定のうち、年率の伸びが最も高いものを1つ選ぶ。
     ただし学習期間に同じ期間のTOPIX連動ETF(1306)の伸びを上回らなければ「該当なし」。
  3) 選んだ設定だけを検証期間（in_sample_end の翌日以降）で計算し、
     プラスで終わり・落ち込み -25% 以内・TOPIXを上回る の3つを満たすかを見る。
試した27通りは学習ノートの試行数に数える。

使い方: python scripts/study_sizing.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from src import data, journal
from src.engine import Panel, portfolio, simulate
from src.research import load_config
from src.strategies import build_signal

RISKS = (0.01, 0.02, 0.03)
SLOTS = (1, 2, 3)
MAX_DD = -0.25


def main():
    cfg = load_config()
    end, cost, cap, lot = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"], cfg["capital"], cfg["lot"]
    oos = end + pd.Timedelta(days=1)
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cap / lot, min_turnover=cfg["min_turnover"])
    print(f"データ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 学習期間〜{end:%Y-%m-%d} / 資金{cap:,}円")
    j = journal.load()
    keys, rows, picks = [], [], []
    for spec in cfg["watch"]:
        if spec["name"] not in ("pullback", "breakout", "gap_drift"):
            continue
        sig, score, ex = build_signal(p, base, spec["name"], spec["params"])
        tr = simulate(p, sig, score, ex, cost=cost)
        cand = []
        for rp in RISKS:
            for mp in SLOTS:
                r = portfolio(p, tr, cap, mp, lot, end=end, risk_pct=rp)
                keys.append(journal.key(spec["name"], {**spec["params"], "sizing": f"risk{rp}_slots{mp}"}))
                row = {"戦略": spec["label"], "損失上限": rp, "同時保有": mp, "期間": "学習",
                       "取引": r["trades"], "最終資金": round(r["final"]), "損益": r["total_ret"], "年率": r["cagr"],
                       "最大の落ち込み": r["max_dd"], "TOPIX損益": r["bench_total_ret"], "TOPIX年率": r["bench_cagr"],
                       "1取引で最も減った割合": r["worst_hit"]}
                rows.append(row)
                cand.append(row)
                print(f"  {spec['label']} 損失上限{rp:.0%}・{mp}銘柄: {r['trades']}件 20万→{r['final']:,.0f}円 "
                      f"({r['total_ret']:+.1%}, 年率{r['cagr']:+.1%}) 落ち込み{r['max_dd']:.1%} / TOPIX{r['bench_total_ret']:+.1%}",
                      flush=True)
        ok = [x for x in cand if x["最大の落ち込み"] >= MAX_DD and x["年率"] > x["TOPIX年率"]]
        if not ok:
            picks.append({"戦略": spec["label"], "結果": "該当なし（学習期間にTOPIXを上回る設定が無い）"})
            print(f"  → {spec['label']}: 該当なし", flush=True)
            continue
        best = max(ok, key=lambda x: x["年率"])
        r = portfolio(p, tr, cap, best["同時保有"], lot, start=oos, risk_pct=best["損失上限"])
        good = r["total_ret"] > 0 and r["max_dd"] >= MAX_DD and r["cagr"] > r["bench_cagr"]
        rows.append({**{k: best[k] for k in ("戦略", "損失上限", "同時保有")}, "期間": "検証",
                     "取引": r["trades"], "最終資金": round(r["final"]), "損益": r["total_ret"], "年率": r["cagr"],
                     "最大の落ち込み": r["max_dd"], "TOPIX損益": r["bench_total_ret"], "TOPIX年率": r["bench_cagr"],
                     "1取引で最も減った割合": r["worst_hit"]})
        picks.append({"戦略": spec["label"], "結果": "合格" if good else "不合格"})
        print(f"  → {spec['label']} 選んだ設定 損失上限{best['損失上限']:.0%}・{best['同時保有']}銘柄 / 検証期間: "
              f"20万→{r['final']:,.0f}円 ({r['total_ret']:+.1%}) 落ち込み{r['max_dd']:.1%} TOPIX{r['bench_total_ret']:+.1%} "
              f"→ {picks[-1]['結果']}", flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "sizing.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(picks)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件")


if __name__ == "__main__":
    main()
