"""
研究リストH005「月末・月初の季節性」の予選（2026-12-04）。学習期間（in_sample_end まで）だけを見る。
（配当・優待の権利取り前の買いは H016 で検証済み・不合格）

対象: TOPIX連動ETF(1306)。月の最後の before 営業日と、翌月の最初の after 営業日を「月の変わり目」とする。
比べる方法（結果を見る前に決めた合格ライン）:
  1) 月の変わり目の1日あたりの騰落が、それ以外の日より高く、月ごとの差の t値が 2.0 以上
  2) 変わり目だけ持つ売買（寄り付きで買い、期間最後の日の翌日寄り付きで売る・往復0.2%）の1回あたり平均がプラス
窓は (before, after) = (1,3) を既定に、(3,2)・(1,5) の3通り。試行数に数える。

使い方: python scripts/study_h005.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, Panel
from src.research import load_config


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    p = Panel(data.load("bt"))
    c = p.c[BENCH].ffill()
    o = p.o[BENCH].where(p.o[BENCH] > 0, c).ffill()
    idx = c.index[c.index <= end]
    c, o = c.loc[idx], o.loc[idx]
    ym = pd.Series(idx.to_period("M"), index=idx)
    from_start = ym.groupby(ym).cumcount() + 1                  # 月初から何日目
    to_end = ym.groupby(ym).cumcount(ascending=False) + 1       # 月末から何日目
    ret = c.pct_change()
    print(f"学習期間 {idx[0]:%Y-%m-%d}〜{idx[-1]:%Y-%m-%d}")
    j = journal.load()
    keys, rows = [], []
    for before, after in ((1, 3), (3, 2), (1, 5)):
        win = (to_end <= before) | (from_start <= after)
        cyc = ym.where(~(to_end <= before), ym + 1)             # 月末の日は翌月の「変わり目」にまとめる
        g = pd.DataFrame({"r": ret, "w": win, "m": cyc}).dropna()
        by = g.groupby(["m", "w"])["r"].mean().unstack()
        diff = (by[True] - by[False]).dropna()
        t = diff.mean() / (diff.std() / np.sqrt(len(diff)))
        trades = []
        for m, days in g[g["w"]].groupby("m"):
            a, b = idx.get_loc(days.index[0]), idx.get_loc(days.index[-1])
            if b + 1 < len(idx):
                trades.append(o.iloc[b + 1] / o.iloc[a] - 1 - 2 * cost)
        trades = np.array(trades)
        w_mean, n_mean = g.loc[g["w"], "r"].mean(), g.loc[~g["w"], "r"].mean()
        ok = w_mean > n_mean and t >= 2.0 and trades.mean() > 0
        keys.append(journal.key("turn_of_month", {"before": before, "after": after}))
        rows.append({"窓": f"月末{before}日+月初{after}日", "変わり目の1日平均": w_mean, "それ以外": n_mean, "t値": t,
                     "売買回数": len(trades), "1回平均(コスト後)": trades.mean(), "勝率": (trades > 0).mean(), "予選": "通過" if ok else "落選"})
        print(f"  月末{before}日+月初{after}日: 変わり目 {w_mean:+.3%}/日, それ以外 {n_mean:+.3%}/日, t{t:+.2f} / "
              f"売買{len(trades)}回 平均{trades.mean():+.2%} 勝率{(trades > 0).mean():.0%} → {rows[-1]['予選']}", flush=True)
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h005_prelim.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件")


if __name__ == "__main__":
    main()
