"""
YouTube「足立武志の負けない株式投資」の25日移動平均線ルールを日足のルールに直し、学習期間（in_sample_end まで）だけで予選する（2026-12-27）。

参考にした動画（2026-11〜12）:
  「【株の買い時】…株で勝つ人が見ている“たった1本の線“｜25日移動平均線の使い方」
  「【投資中級者必見】なぜ人は株を売れないのか？損切りを先送りしないためのチャートの見方を解説」
  「【失敗を減らす12のコツ】投資銘柄の選び方に迷ったらこの方法で選んでください」
ルールは src/strategies.py の adachi_ma25。試すのは次の3通りだけ（結果を見る前に固定）:
  1. 25日線の上抜けで買う（長い目のトレンドの条件なし）
  2. 25日線の上抜けで買う（終値が100日線より上・100日線が上向き。月足・週足の上向きの代わり）
  3. 上昇中の銘柄の25日線への押し目（線の+2%以内）で買う（2と同じ長い目のトレンドの条件つき）
売りはどれも「終値が25日線を割ったら翌朝売る」。銘柄選びの業績・財務の条件と、時価総額・1銘柄10%の条件は入れない
（財務データが2024-11以降しか無い／資金20万円のため、ユーザーの判断で外す）。
合格ライン（結果を見る前に固定。学習ループと同じ）: 取引200件以上・市場平均（1306）との差がプラス・t値2.0以上。

使い方: python scripts/study_adachi_ma25.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from src import data, journal
from src.engine import Panel, simulate, stats
from src.research import load_config
from src.strategies import build_signal

VARIANTS = (("上抜け（長期条件なし）", {"mode": "cross", "long_trend": False}),
            ("上抜け（長期も上向き）", {"mode": "cross", "long_trend": True}),
            ("押し目（線の+2%以内）", {"mode": "pullback", "long_trend": True}))


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"データ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 学習期間〜{end:%Y-%m-%d}")
    j = journal.load()
    keys, rows = [], []
    for tag, params in VARIANTS:
        sig, score, ex = build_signal(p, base, "adachi_ma25", params)
        t = simulate(p, sig, score, ex, cost=cost)
        t = t[t["entry_date"] <= end]
        s = stats(t)
        keys.append(journal.key("adachi_ma25", params))
        ok = s.get("n", 0) >= 200 and s["avg_excess"] > 0 and s["t_excess"] >= 2.0
        r = t["ret"]
        rows.append({"案": tag, **{k: s.get(k) for k in ("n", "win_rate", "avg_ret", "avg_excess", "t_excess", "profit_factor", "avg_hold")},
                     "+20%超の割合": float((r > 0.20).mean()), "-5%未満の割合": float((r < -0.05).mean()),
                     "最大の勝ち": float(r.max()), "予選": "通過" if ok else "落選"})
        x = rows[-1]
        print(f"  {tag}: {x['n']}件 勝率{x['win_rate']:.0%} 平均{x['avg_ret']:+.2%} 市場との差{x['avg_excess']:+.2%} "
              f"t{x['t_excess']:+.2f} PF{x['profit_factor']:.2f} 保有{x['avg_hold']:.1f}日 "
              f"+20%超{x['+20%超の割合']:.1%} -5%未満{x['-5%未満の割合']:.0%} 最大{x['最大の勝ち']:+.0%} → {x['予選']}", flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "adachi_ma25_prelim.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
