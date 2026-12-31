"""
研究リスト H031 の予選（2026-12-31、ユーザーの指示）。学習期間（in_sample_end まで）だけを見る。

H031: TOB（公開買付け）などで株価が張り付き、値動きがほぼ無い銘柄を候補から外す。
フォワードの負けのうち3件（5029・4714・7522、いずれも押し目買い）が、TOB価格に張り付いた銘柄だった。
利益の見込みが無いまま1枠を使うので、値幅が極端に小さい銘柄を外せば成績が良くなる、という考え。

絞り込み: シグナルの日の ATR%（14日の平均値幅 ÷ 終値）が 1% 未満の銘柄を外す。
当てる戦略: 今の設定（config/strategy.json）の押し目買い・高値ブレイク・窓開け上昇の3つ。試すのはこの3通りだけ
（結果を見る前に固定。閾値は仮説に書いた1%のまま。ほかの閾値は試さない）。
合格ライン（結果を見る前に固定。学習ループと同じ）: 絞り込んだ後の取引が200件以上・市場平均（1306）との差がプラス・t値2.0以上。
参考として、絞り込む前の成績と、外れた取引の成績も出す（合否には使わない）。

使い方: python scripts/study_h031_low_atr.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from src import data, journal
from src.engine import Panel, simulate, stats
from src.research import load_config
from src.strategies import build_signal

ATR_MIN = 0.01
NAMES = ("pullback", "breakout", "gap_drift")


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    specs = {s["name"]: s for s in cfg.get("adopted", []) + cfg.get("watch", [])}
    px = data.load("bt")
    px = px[px["date"] <= end]          # 検証期間の値は計算に一切入れない
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    atr_pct = p.atr(14) / p.c
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / {len(p.codes)}銘柄")
    j = journal.load()
    keys, rows = [], []

    def line(tag, s):
        if not s.get("n"):
            return f"{tag}: 0件"
        return (f"{tag}: {s['n']}件 勝率{s['win_rate']:.0%} 平均{s['avg_ret']:+.2%} 市場との差{s['avg_excess']:+.2%} "
                f"t{s['t_excess']:+.2f} PF{s['profit_factor']:.2f}")

    for name in NAMES:
        params = specs[name]["params"]
        sig, score, ex = build_signal(p, base, name, params)
        t = simulate(p, sig, score, ex, cost=cost)
        t = t[t["entry_date"] <= end].copy()
        sd = pd.to_datetime(t["signal_date"])
        t["atr_pct"] = [float(atr_pct.at[d, c]) for d, c in zip(sd, t["code"])]
        # 外した銘柄を除いてから売買を再現する（外した銘柄の保有で、後のシグナルが捨てられないように）
        sig_f = sig & (atr_pct >= ATR_MIN)
        tf = simulate(p, sig_f, score, ex, cost=cost)
        tf = tf[tf["entry_date"] <= end]
        s0, s1, sx = stats(t), stats(tf), stats(t[t["atr_pct"] < ATR_MIN])
        keys.append(journal.key(name, params, [{"feature": "atr_pct", "lo": ATR_MIN, "hi": None}]))
        ok = s1.get("n", 0) >= 200 and s1["avg_excess"] > 0 and s1["t_excess"] >= 2.0
        print(f"[{name}]", flush=True)
        print("  " + line("絞り込む前", s0))
        print("  " + line("ATR%1%以上だけ", s1) + f" → {'通過' if ok else '落選'}")
        print("  " + line("外れた取引（参考）", sx) + f" / 外れた割合 {(t['atr_pct'] < ATR_MIN).mean():.1%}")
        rows.append({"戦略": name, "前_件数": s0.get("n"), "前_市場との差": s0.get("avg_excess"), "前_t": s0.get("t_excess"),
                     "後_件数": s1.get("n"), "後_勝率": s1.get("win_rate"), "後_平均": s1.get("avg_ret"),
                     "後_市場との差": s1.get("avg_excess"), "後_t": s1.get("t_excess"), "後_PF": s1.get("profit_factor"),
                     "外れた件数": sx.get("n", 0), "外れた_平均": sx.get("avg_ret"), "予選": "通過" if ok else "落選"})
    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h031_low_atr_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / これまでの試行 {journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
