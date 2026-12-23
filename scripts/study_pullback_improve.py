"""
押し目買い（pullback）の改良案の予選と、通過した案だけの本選（2026-12-23）。

きっかけ: フォワードの決済が30件に達し、ユーザーが改良案の検証を指示した。
案の定義・合格ライン・組み合わせの手順は、結果を見る前に固定してある（結果を見て変えない）。

基準案: config/strategy.json の pullback（RSI(2)<10・損切り ATR×3・最長10日・地合い条件あり・終値>5日線で翌朝売り）

【第1段】基準案に1要素だけ足す（10通り）
 A 指値買い（もう一段の投げ売りを安く引き受ける）: 翌営業日だけ有効な指値。
   A1 = シグナル日の終値 − 0.5×ATR14 / A2 = 終値 − 1.0×ATR14
   始値が指値以下なら始値、そうでなく安値が指値以下なら指値で約定、届かなければ買わない。
   約定した日も逆指値を判定する（安値 ≤ 逆指値ならその日に損切り）。市場平均の起点は当日始値。
 B 損切り幅（反発の前に振り落とされるのを減らす）: B1 = ATR×5 / B2 = 実質なし（1e9。期限と反発だけで売る）
 C 値動きのほぼ無い銘柄を外す（研究リスト H031。TOBなどで張り付いた銘柄は反発しない）: ATR14/終値 ≥ 0.01
 D 市場につられた下げだけ買う（銘柄固有の下げは悪材料で続き、市場につられた下げは戻る）:
   銘柄の5日騰落 − 1306の5日騰落 ≥ −3%
 E 悪材料らしい急落を外す: 直近5営業日（シグナル日を含む）に、1日の終値の下げが前日のATR14の2倍以上の日があれば買わない
 F 1日の候補の優先順位（少資金では1日2銘柄しか買えない）: 基準案の全取引を作ってから、買う日ごとに上位2件だけを残す。
   F1 = 半年騰落率が高い順（現行。比較の基準） / F2 = ATR14/終値が低い順 / F3 = 5日騰落の対市場の下げが小さい順（Dの値が大きい順）

【第2段】組み合わせ
 「差の差」= 同じ月の「市場平均との差」の平均どうしを引いた系列（相手は基準案。F2・F3 は F1）。
 A〜E の各グループから、市場平均との差が基準案より良く、差の差の t ≥ 1.0 のものを1つずつ（グループ内は t が高い方）採用要素とする。
  改良案1 = 採用要素すべて / 改良案2 = 差の差の t が上位2つだけ（採用要素が3つ以上のとき）
  改良案3 = 改良案1 に、F2・F3 のうち F1 より良いもの（差の差の t ≥ 1.0）を付けた上位2銘柄版（該当すれば）

【予選】期間は学習期間（in_sample_end まで。株価は読み込み直後に切り捨てる）。
 合格ライン: 取引200件以上・市場平均との差の平均がプラス・t_excess（engine.stats の月ごとの平均で計算）≥ 2.0

【本選】予選を通った案だけ、t が高い順に最大3案を src/research.py の evaluate と同じ計算の5基準で採点する。
 通過が無ければ、検証期間の成績は計算も表示もしない。

使い方: python scripts/study_pullback_improve.py   結果: data/research/pullback_improve.csv
"""
import dataclasses
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, Panel, portfolio, simulate, stats
from src.research import load_config
from src.strategies import build_signal, grid

PRELIM_T, PRELIM_N, ADOPT_T, TOP = 2.0, 200, 1.0, 2
OUT = os.path.join(ROOT, "data", "research", "pullback_improve.csv")

# 案ごとに足す要素。limit=指値の幅(ATR) / stop_atr / min_atr_pct / rel5_min / no_crash=(日数, ATRの倍数) / rank=上位2件の並べ方
STAGE1 = {
    "A1": ("指値 終値-0.5ATR", {"limit": 0.5}),
    "A2": ("指値 終値-1.0ATR", {"limit": 1.0}),
    "B1": ("損切り ATR×5", {"stop_atr": 5.0}),
    "B2": ("損切り 実質なし", {"stop_atr": 1e9}),
    "C": ("ATR/終値≥1%", {"min_atr_pct": 0.01}),
    "D": ("5日騰落の対市場≥-3%", {"rel5_min": -0.03}),
    "E": ("直近5日に2ATR急落なし", {"no_crash": [5, 2.0]}),
    "F1": ("上位2件 半年騰落率(現行)", {"rank": "ret126"}),
    "F2": ("上位2件 ATR/終値が低い順", {"rank": "low_atr"}),
    "F3": ("上位2件 対市場の下げ小さい順", {"rank": "rel5"}),
}


def rel5(p: Panel) -> pd.DataFrame:
    b = p.c[BENCH]
    return p.ret(5).sub(b / b.shift(5) - 1, axis=0)


def crashed(p: Panel, days: int, mult: float) -> pd.DataFrame:
    """直近 days 営業日に、終値の下げが前日のATR14の mult 倍以上の日があったか"""
    k = f"crash_{days}_{mult}"
    if k not in p._cache:
        big = p.c.diff() <= -mult * p.atr(14).shift(1)
        p._cache[k] = big.astype("float32").rolling(days, min_periods=1).max() > 0
    return p._cache[k]


def trades(p: Panel, base: pd.DataFrame, params: dict, mod: dict, cost: float) -> pd.DataFrame:
    sig, score, ex = build_signal(p, base, "pullback", params)
    if "stop_atr" in mod:
        ex = dataclasses.replace(ex, stop_atr=mod["stop_atr"])
    if "min_atr_pct" in mod:
        sig = sig & (p.atr(14) / p.c >= mod["min_atr_pct"])
    if "rel5_min" in mod:
        sig = sig & (rel5(p) >= mod["rel5_min"])
    if "no_crash" in mod:
        sig = sig & ~crashed(p, *mod["no_crash"])
    lim = p.c - mod["limit"] * p.atr(14) if "limit" in mod else None
    t = simulate(p, sig, score, ex, cost=cost, limit_px=lim)
    if "rank" in mod and len(t):
        i, j = t["i"].to_numpy(), p.codes.get_indexer(t["code"])
        t["pri"] = {"ret126": lambda: t["score"].to_numpy(),
                    "low_atr": lambda: -(p.atr(14) / p.c).to_numpy(dtype="float64")[i, j],
                    "rel5": lambda: rel5(p).to_numpy(dtype="float64")[i, j]}[mod["rank"]]()
        t = (t.sort_values(["entry_date", "pri", "code"], ascending=[True, False, True])
             .groupby("entry_date").head(TOP).reset_index(drop=True))
    return t


def diff(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    """同じ月の「市場平均との差」の平均どうしの差（平均, t値）"""
    m = [x.groupby(x["entry_date"].dt.to_period("M"))["excess"].mean() for x in (a, b)]
    d = (m[0] - m[1]).dropna()
    sd = d.std(ddof=1)
    return float(d.mean()), float(d.mean() / (sd / np.sqrt(len(d)))) if len(d) > 2 and sd > 0 else 0.0


def final(cands: list, cfg: dict, params: dict, t_req: float) -> list[dict]:
    """本選: evaluate と同じ式で、学習・検証の両期間の5基準を採点する。"""
    p = Panel(data.load("bt"))
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    is_end = pd.Timestamp(cfg["in_sample_end"])
    oos, cost = is_end + pd.Timedelta(days=1), cfg["cost_per_side"]
    res = []
    for cid, label, mod in cands:
        fam = [stats(trades(p, base, gp, mod, cost)) for gp in grid("pullback")]
        robust = float(np.mean([bool(s["n"]) and s["avg_ret"] > 0 for s in fam]))
        t = trades(p, base, params, mod, cost)
        s_is, s_oos, s_all = (stats(x) for x in (t[t["entry_date"] <= is_end], t[t["entry_date"] >= oos], t))
        port = portfolio(p, t, cfg["capital"], cfg["max_positions"], cfg["lot"], start=oos, risk_pct=cfg.get("risk_pct"))
        yr = s_all["years_pos"] / s_all["years"]
        checks = {
            "c1": s_is["n"] >= 200 and s_is["avg_excess"] > 0 and s_is["t_excess"] >= t_req,
            "c2": s_oos.get("n", 0) >= 100 and s_oos["avg_ret"] > 0 and s_oos["avg_excess"] > 0,
            "c3": yr >= 0.7, "c4": robust >= 0.7,
            "c5": port.get("total_ret", -1) > 0 and port.get("max_dd", -1) >= -0.25,
        }
        port = {k: v for k, v in port.items() if not k.endswith("curve")}
        res.append({"id": cid, "label": label, "mod": mod, "in_sample": s_is, "out_sample": s_oos, "all": s_all,
                    "robust": robust, "years_pos_ratio": yr, "portfolio_oos": port, "t_required": t_req,
                    "checks": {k: bool(v) for k, v in checks.items()}, "passed": bool(all(checks.values()))})
        print(f"\n[本選 {cid}] {label} {mod}")
        for tag, s in (("学習", s_is), ("検証", s_oos)):
            print(f"  {tag}: n={s['n']} 勝率{s['win_rate']:.1%} 平均{s['avg_ret']:+.3%} 差{s['avg_excess']:+.3%} "
                  f"t{s['t_excess']:+.2f} PF{s['profit_factor']:.2f} 保有{s['avg_hold']:.1f}日")
        print(f"  プラス年 {s_all['years_pos']}/{s_all['years']} 頑健性 {robust:.0%} 資金運用(検証) {port}")
        print(f"  5基準(必要t {t_req}): {res[-1]['checks']} → {'合格' if res[-1]['passed'] else '不合格'}", flush=True)
    return res


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = px[px["date"] <= end]                                # 検証期間は読み込み直後に捨てる
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    params = next(x for x in cfg["watch"] + cfg["adopted"] if x.get("id") == "pullback")["params"]
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / {len(p.codes)}銘柄 / 基準案 {params}")
    j = journal.load()
    before = journal.trials(j)
    T, rows, keys = {}, {}, []

    def run(cid, label, mod, ref):
        t = T[cid] = trades(p, base, params, mod, cost)
        if mod:
            keys.append(journal.key("pullback", {**params, "improve": mod}))
        s = stats(t)
        dm, dt = diff(t, T[ref]) if ref else (np.nan, np.nan)
        ok = s["n"] >= PRELIM_N and s["avg_excess"] > 0 and s["t_excess"] >= PRELIM_T
        orders = t.attrs.get("orders")
        rows[cid] = {"案": cid, "内容": label, "取引": s["n"], "勝率": s["win_rate"], "平均損益": s["avg_ret"],
                     "市場平均との差": s["avg_excess"], "t値": s["t_excess"], "PF": s["profit_factor"],
                     "平均保有": s["avg_hold"], "約定率": s["n"] / orders if orders else np.nan,
                     "損切り率": t["reason"].str.startswith("損切り").mean(),
                     "比較相手": ref or "", "差の差": dm, "差の差t": dt, "予選": "通過" if ok else "落選",
                     **{f"差{y}": v["avg_excess"] for y, v in s["yearly"].items()}, "要素": json.dumps(mod)}
        r = rows[cid]
        print(f"  {cid:4} {label}: {r['取引']}件 勝率{r['勝率']:.1%} 平均{r['平均損益']:+.3%} 差{r['市場平均との差']:+.3%} "
              f"t{r['t値']:+.2f} PF{r['PF']:.2f} 保有{r['平均保有']:.1f}日 約定率{r['約定率']:.0%} 損切り{r['損切り率']:.0%} "
              f"差の差{dm:+.3%}(t{dt:+.2f}) → {r['予選']}\n         年別の差 "
              + " ".join(f"{y}:{v['avg_excess']:+.2%}({v['n']})" for y, v in s["yearly"].items()), flush=True)

    print("第1段")
    run("基準", "現行の押し目買い", {}, None)
    for cid, (label, mod) in STAGE1.items():
        run(cid, label, mod, {"F1": None, "F2": "F1", "F3": "F1"}.get(cid, "基準"))

    def better(cid, ref):
        return (rows[cid]["市場平均との差"] > rows[ref]["市場平均との差"]) and rows[cid]["差の差t"] >= ADOPT_T

    adopted = []
    for g in "ABCDE":
        ok = [c for c in STAGE1 if c[0] == g and better(c, "基準")]
        if ok:
            adopted.append(max(ok, key=lambda c: rows[c]["差の差t"]))
    adopted.sort(key=lambda c: -rows[c]["差の差t"])
    fs = [c for c in ("F2", "F3") if better(c, "F1")]
    best_f = max(fs, key=lambda c: rows[c]["差の差t"]) if fs else None
    print(f"第2段 採用要素 {adopted or 'なし'} / 優先順位 {best_f or 'F1より良いもの無し'}")

    def merge(ids):
        out = {}
        for c in ids:
            out.update(STAGE1[c][1])
        return out

    mods = {c: v for c, v in STAGE1.items()}
    if len(adopted) >= 2:
        mods["改良1"] = ("+".join(adopted), merge(adopted))
    if len(adopted) >= 3:
        mods["改良2"] = ("+".join(adopted[:2]), merge(adopted[:2]))
    if adopted and best_f:
        mods["改良3"] = ("+".join(adopted + [best_f]), merge(adopted + [best_f]))
    if len(adopted) == 1:
        print(f"  採用要素が1個のため、改良案1は第1段の {adopted[0]} と同じ（数え直さない）")
    for cid in ("改良1", "改良2", "改良3"):
        if cid in mods:
            run(cid, *mods[cid], "F1" if cid == "改良3" else "基準")

    new = journal.register(j, keys)
    journal.save(j)
    t_req = journal.t_required(j)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows.values()).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"新たに数えた試行 {new}件 / 試行数 {before}→{journal.trials(j)}件 / 必要t値 {t_req}")

    passed = sorted((c for c in rows if c != "基準" and rows[c]["予選"] == "通過"), key=lambda c: -rows[c]["t値"])[:3]
    if not passed:
        print("予選の通過なし。本選は行わず、検証期間の成績は計算しない。")
        return
    print(f"本選に進む案: {passed}")
    res = final([(c, *mods[c]) for c in passed], cfg, params, t_req)
    with open(OUT.replace(".csv", "_final.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
