"""
研究リスト H021・H025 の予選（2026-12-23 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
株価は読み込み直後に in_sample_end までで切り捨てる（検証期間の値は計算に一切入らない。
売りが学習期間の後にかかる取引は数えない）。

H021 年末の節税売り銘柄の年明け反発:
     含み損を抱えた持ち主が税金を減らすために年内に損を確定して売るので、企業価値と関係なく下がった
     銘柄が、売りの止まる年明けに戻りやすいという考え。
     年初来騰落 = シグナル日の終値 / 前年最終営業日の終値 − 1。買える銘柄の中で下位の銘柄を買う。
     (a) 12月20日以前の最後の営業日がシグナル日・下位10%・20営業日保有（1月下旬まで）
     (b) 同じシグナル日・下位5%・10営業日保有（年明け早々まで）
     (c) 年内最終営業日がシグナル日（節税売りが終わった後）・下位10%・10営業日保有
H025 夜間の上げと日中の上げの綱引き（Lou・Polk・Skouras 2019）:
     夜間 = log(当日始値/前日終値)、日中 = log(当日終値/当日始値) を直近20営業日で合計。
     月末にシグナルを出し、翌営業日の寄り付きで買い、20営業日後の寄り付きで売る。
     (a) 日中合計が上位10% かつ 夜間合計が0以下
     (b) 「日中合計の順位 − 夜間合計の順位」（どちらも0〜1の割合順位）が上位10%

共通: 買える銘柄は既存スクリプトと同じ p.tradable。順位はその日の買える銘柄の中で付ける。
     コストは往復 2×cost_per_side。損切りなし（期限で売るだけ）。
     市場平均との差 = コスト後の損益 − 同じ期間（買った日の寄り付き〜売った日の寄り付き）の1306の騰落。

合格ライン（結果を見る前に固定。scripts/study_h022_h024.py と同じ）: 学習期間で
  1) 取引200件以上  2) 市場平均との差の平均がプラス
  3) t値 2.0 以上。t値は「シグナル日ごとに平均した差」の時系列で計算（同じ日の取引を別々の証拠に数えない）。
     参考として「月ごとの平均」のt値も出す。
  H021 はシグナル日が年1回しかなく（学習期間で5〜6回）、t値2.0に届きにくいことは結果を見る前から分かっているが、
  基準は変えない。
5通りすべてを学習ノートの試行数に数える。予選通過があっても本選には進まない。

使い方: python scripts/study_h021_h025.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import Panel
from src.research import load_config
from scripts.study_h022_h024 import run, summarize


def ytd_signal(p: Panel, base: pd.DataFrame, bottom: float, when: str) -> pd.DataFrame:
    d = pd.Series(p.dates, index=p.dates)
    yr = d.dt.year
    last_of_year = d.groupby(yr).max()                       # 各年の最終営業日
    sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
    for y in sorted(yr.unique()):
        if y - 1 not in last_of_year.index:
            continue
        prev_end = last_of_year[y - 1]
        if when == "dec20":
            cand = d[(yr == y) & (d.dt.month == 12) & (d <= pd.Timestamp(y, 12, 20))]
            if len(cand) == 0:
                continue
            sd = cand.max()
        else:
            sd = last_of_year[y]
            if not (sd.month == 12 and sd.day >= 28):            # データの終わりで年末まで無い年は使わない
                continue
        ytd = (p.c.loc[sd] / p.c.loc[prev_end] - 1).where(base.loc[sd])
        sig.loc[sd] = (ytd.rank(pct=True) <= bottom).to_numpy()
    return sig


def month_end_mask(p: Panel) -> np.ndarray:
    m = pd.Series(p.dates.to_period("M"), index=p.dates)
    me = (m != m.shift(-1)).to_numpy().copy()
    me[-1] = False
    return me


def tug_signal(p: Panel, base: pd.DataFrame, mode: str, top: float = 0.10) -> pd.DataFrame:
    o, c = p.o.where(p.o > 0), p.c.where(p.c > 0)
    night = np.log(o / c.shift(1))
    day = np.log(c / o)
    ns = night.rolling(20, min_periods=20).sum().where(base)
    ds = day.rolling(20, min_periods=20).sum().where(base)
    if mode == "a":
        pick = (ds.rank(axis=1, pct=True) > 1 - top) & (ns <= 0)
    else:
        sc = (ds.rank(axis=1, pct=True) - ns.rank(axis=1, pct=True)).where(ds.notna() & ns.notna())
        pick = sc.rank(axis=1, pct=True) > 1 - top
    me = month_end_mask(p)
    return pick & pd.DataFrame(np.repeat(me[:, None], len(p.codes), axis=1), index=p.dates, columns=p.codes)


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = px[px["date"] <= end]                                # 検証期間は読み込み直後に捨てる
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d}")
    j = journal.load()
    before = journal.trials(j)
    keys, rows = [], []

    print("H021 年末の節税売り銘柄の年明け反発")
    for tag, when, bottom, hold in (("a", "dec20", 0.10, 20), ("b", "dec20", 0.05, 10), ("c", "yearend", 0.10, 10)):
        params = {"when": when, "bottom": bottom, "hold": hold}
        t = run(p, ytd_signal(p, base, bottom, when), hold, cost)
        name = "12/20まで" if when == "dec20" else "年内最終日"
        rows.append({"案": f"H021({tag}) {name}・年初来下位{bottom:.0%}・{hold}日", **summarize(t)})
        keys.append(journal.key("tax_loss_rebound", params))

    print("H025 夜間と日中の綱引き")
    for tag in ("a", "b"):
        params = {"look": 20, "top": 0.10, "mode": tag, "hold": 20}
        t = run(p, tug_signal(p, base, tag), 20, cost)
        desc = "日中上位10%かつ夜間0以下" if tag == "a" else "日中順位−夜間順位の上位10%"
        rows.append({"案": f"H025({tag}) {desc}・20日", **summarize(t)})
        keys.append(journal.key("tug_of_war", params))

    for r in rows:
        ok = r["n"] >= 200 and r["avg_excess"] > 0 and r["t_excess_signal"] >= 2.0
        r["予選"] = "通過" if ok else "落選"
        print(f"  {r['案']}: {r['n']}件(シグナル日{r['signal_days']}) 勝率{r['win_rate']:.0%} 平均{r['avg_ret']:+.2%} "
              f"市場との差{r['avg_excess']:+.2%} t(シグナル日){r['t_excess_signal']:+.2f} t(月){r['t_excess_month']:+.2f} → {r['予選']}",
              flush=True)

    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h021_h025_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / 試行数 {before}→{journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
