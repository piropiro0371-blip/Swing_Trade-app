"""
研究リスト H033・H030 の予選（2026-12-29 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
株価は読み込み直後に in_sample_end までで切り捨てる（検証期間の値は計算に一切入らない。
売りが学習期間の後にかかる取引は数えない）。以下の定義はすべて結果を見る前に決めた。

H033 出来高を伴わない下げの反転（材料の無い下げは、急いで現金化したい売り手に買い手が付かなかっただけなので
     売りが止まれば戻りやすい、という考え）: 月の最終営業日 t の終値でシグナル、20営業日保有。
     対象 = 買える銘柄（p.tradable）で、下の出来高比率が計算できるもの。順位はその中で付ける。
     (1) 直近20営業日の騰落が下位10%
     (2) 出来高比率 = 直近20日（t-19〜t）の平均出来高 ÷ その前の250日（t-269〜t-20）の平均出来高 が下位30%
         （前の250日は225日以上の値があること）
     (a) 基本形 = (1)かつ(2)
     (b) (a)から、直近20日に「出来高がその前の250日平均の3倍以上の日」か「前日比-7%以下の日」が
         1日でもあった銘柄を除く
     (比較用) (1)かつ 出来高比率が上位30%。採用候補ではないが試行数に数える

H030 業種内の大型→小型のリードラグ（業種の情報は注目の多い大型株に先に織り込まれ、小型株に遅れて伝わるという考え）:
     週の最終営業日 t の終値でシグナル。業種は33業種区分（区分の無いETF等は除く。現在の区分を過去にも使う）。
     1) 業種の母集団 = その業種の上場銘柄のうち、過去60日の平均売買代金（終値×出来高、54日以上の値があること）と
        5日騰落が計算できるもの。株価上限・売買代金の下限で買えない銘柄も含める
     2) 大型 = 母集団の中で平均売買代金が上位30%。大型が3銘柄に満たない業種はその週は対象外（順位にも入れない）
     3) 大型の5日騰落の等加重平均を業種の動きとし、対象の業種の中で上位20%（33業種なら6業種）かつプラスの業種を選ぶ
     4) 買う銘柄 = 選んだ業種の、買える銘柄（p.tradable）で、平均売買代金が母集団の下位50%、
        5日騰落が「大型の平均の半分以下」かつ「-2%以上」
     (a) 5営業日保有   (b) 20営業日保有

合計5通り（比較用を含む）。結果を見て案を足したり直したりしない。

共通: 翌営業日の寄り付きで買い、期限の寄り付きで売る。損切りなし。コストは往復 2×cost_per_side。
     市場平均との差 = コスト後の損益 − 同じ期間（買った日の寄り付き〜売った日の寄り付き）の1306の騰落。
     engine.simulate は保有中の銘柄の新しいシグナルを捨てるので、シグナル日を組に分けて別々に計算し、合わせる。
     月次20日保有=2組（run_all）、週次5日保有=4組、週次20日保有=8組（連休で短い週が続いても重ならない数）。

合格ライン（結果を見る前に固定）: 学習期間で
  1) 取引200件以上  2) コスト差引後の市場平均との差の平均がプラス
  3) t値 2.0 以上。シグナル日ごとに平均した差の時系列で計算（H033は月ごと）
  4) H030(b) は保有が重なるので、Newey-West補正（ラグ4 = 重なる週の数）のt値でも 2.0 以上
参考値（合否には使わない）: 往復コスト0.5%の場合の差、買える銘柄すべてを同じ日に買った場合の差と、それを引いた差
     （銘柄選びの効果）、ほかのラグのNewey-West、年別。
予選通過があっても本選には進まない。

修正の記録（2026-12-29）: 1回目の実行の手計算の突き合わせで、祝日（2018-09-17 など）に買った取引が見つかった。
     Yahooのデータに、全銘柄が出来高0・前日と同じ値段の行が2017年7月〜2018年12月の祝日22日分混じっていたため、
     その日を除いて（drop_holidays）計算し直した。売買の条件・合格ラインは変えていない。
     直す前の値は data/research/h030_h033_prelim_before_holiday_fix.csv。

使い方: python scripts/study_h030_h033.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, Panel
from src.research import load_config
from src.universe import load_all_listed
from scripts.study_h021_h025 import month_end_mask
from scripts.study_h022_h024 import run, summarize, tval
from scripts.study_h028_h029 import nw_t, run_all

H33 = {"look": 20, "bottom": 0.10, "vol_n": 20, "vol_base": 250}
H30 = {"look": 5, "turn_n": 60, "large": 0.30, "small": 0.50, "sector_top": 0.20, "ratio": 0.5, "floor": -0.02}
VOL_MIN, TURN_MIN, LARGE_MIN = 225, 54, 3
SPIKE, DROP = 3.0, -0.07
WIDE_COST = 0.005


def drop_holidays(px: pd.DataFrame) -> pd.DataFrame:
    """ほぼ全銘柄（99%以上）の出来高が0の日は、取引所の休みの日とみなして除く。"""
    z = (px["volume"] == 0).groupby(px["date"]).mean()
    bad = z.index[z >= 0.99]
    print(f"休場日の行を除く: {len(bad)}日 {' '.join(d.strftime('%Y-%m-%d') for d in bad)}")
    return px[~px["date"].isin(bad)]


def week_end_mask(p: Panel) -> np.ndarray:
    """週の最終営業日。最後の日はデータの切れ目なので使わない。"""
    w = pd.Series(p.dates.to_period("W-SUN"), index=p.dates)
    m = (w != w.shift(-1)).to_numpy().copy()
    m[-1] = False
    return m


def h033_signals(p: Panel, base: pd.DataFrame) -> dict:
    v0 = p.v.shift(H33["vol_n"]).rolling(H33["vol_base"], min_periods=VOL_MIN).mean()
    vr = p.v.rolling(H33["vol_n"], min_periods=H33["vol_n"]).mean() / v0.where(v0 > 0)
    r = p.ret(H33["look"])
    d1 = p.c / p.c.shift(1) - 1
    out = {k: pd.DataFrame(False, index=p.dates, columns=p.codes) for k in ("a", "b", "cmp", "all")}
    for t in np.flatnonzero(month_end_mask(p)):
        if t < H33["vol_n"] + VOL_MIN:
            continue
        pool = base.iloc[t] & vr.iloc[t].notna() & r.iloc[t].notna()
        if not pool.any():
            continue
        fall = r.iloc[t].where(pool).rank(pct=True) <= H33["bottom"]
        q = vr.iloc[t].where(pool).rank(pct=True)
        win = slice(t - H33["look"] + 1, t + 1)
        news = (p.v.iloc[win] >= SPIKE * v0.iloc[t]).any() | (d1.iloc[win] <= DROP).any()
        out["all"].iloc[t] = pool.to_numpy()
        out["a"].iloc[t] = (fall & (q <= 0.30)).to_numpy()
        out["b"].iloc[t] = (fall & (q <= 0.30) & ~news).to_numpy()
        out["cmp"].iloc[t] = (fall & (q > 0.70)).to_numpy()
    return out


def h030_signal(p: Panel, base: pd.DataFrame, sec: pd.Series, info: dict | None = None) -> pd.DataFrame:
    turn = (p.c * p.v).rolling(H30["turn_n"], min_periods=TURN_MIN).mean()
    r5 = p.ret(H30["look"])
    sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
    for t in np.flatnonzero(week_end_mask(p)):
        g = pd.DataFrame({"sec": sec, "to": turn.iloc[t], "r": r5.iloc[t], "ok": base.iloc[t]}).dropna()
        if g.empty:
            continue
        g["q"] = g.groupby("sec")["to"].rank(pct=True)
        big = g[g["q"] > 1 - H30["large"]].groupby("sec")["r"].agg(["mean", "size"])
        big = big.loc[big["size"] >= LARGE_MIN, "mean"].astype("float64")
        chosen = big[(big.rank(ascending=False) / len(big) <= H30["sector_top"]) & (big > 0)]
        lead = g["sec"].map(chosen)
        pick = lead.notna() & g["ok"].astype(bool) & (g["q"] <= H30["small"]) & \
            (g["r"] <= H30["ratio"] * lead) & (g["r"] >= H30["floor"])
        sig.iloc[t, p.codes.get_indexer(g.index[pick])] = True
        if info is not None:
            info[t] = (len(big), len(chosen), int((g["ok"].astype(bool) & (g["q"] <= H30["small"])).sum()))
    return sig


def run_k(p: Panel, sig: pd.DataFrame, hold: int, cost: float, k: int) -> pd.DataFrame:
    """シグナル日を k 組に分けて run() し、続けて選ばれた銘柄も捨てずに数える（run_all の組数を指定できる形）。"""
    days = np.flatnonzero(sig.any(axis=1).to_numpy())
    parts = []
    for g in range(k):
        s = pd.DataFrame(False, index=sig.index, columns=sig.columns)
        s.iloc[days[g::k]] = sig.iloc[days[g::k]].to_numpy()
        parts.append(run(p, s, hold, cost))
    return pd.concat([x for x in parts if len(x)], ignore_index=True)


def check_lookahead(p: Panel, cfg: dict, sec: pd.Series, s33: dict, s30: pd.DataFrame) -> None:
    """t より後の四本値・出来高をでたらめな値に変えて全部作り直し、t までのシグナルが変わらないことを見る。"""
    me = np.flatnonzero(s33["a"].any(axis=1).to_numpy())
    we = np.flatnonzero(s30.any(axis=1).to_numpy())
    rng = np.random.default_rng(0)
    for t in (me[len(me) // 3], me[-2], we[len(we) // 2]):
        q = copy.copy(p)
        q._cache = {}
        for a in ("o", "h", "l", "c", "v"):
            w = getattr(p, a).copy()
            w.iloc[t + 1:] = (w.iloc[t + 1:] * rng.uniform(0.3, 3.0, (len(w) - t - 1, w.shape[1]))).astype(w.dtypes.iloc[0])
            setattr(q, a, w)
        qb = q.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
        n33, n30 = h033_signals(q, qb), h030_signal(q, qb, sec)
        same = all(n33[k].iloc[: t + 1].equals(s33[k].iloc[: t + 1]) for k in s33) and \
            n30.iloc[: t + 1].equals(s30.iloc[: t + 1])
        moved = not n30.iloc[t + 1:].equals(s30.iloc[t + 1:])
        print(f"検算1 {p.dates[t]:%Y-%m-%d} より後を壊す: それまでのシグナルは{'同じ（先読み無し）' if same else '変わった'}"
              f" / その日のシグナル H033(a){int(s33['a'].iloc[t].sum())} H030 {int(s30.iloc[t].sum())}件"
              f" / 後のシグナルは{'変わった（壊し方は有効）' if moved else '変わらない'}")
        if not same:
            raise SystemExit("先読みがある")


def check_trades(px: pd.DataFrame, p: Panel, sec: pd.Series, name: str, t: pd.DataFrame, hold: int, cost: float) -> None:
    """数件を、縦長の元データから別の書き方で計算し直して突き合わせる。"""
    s = t.sort_values(["signal_date", "code"]).reset_index(drop=True)
    for k in (len(s) // 5, len(s) // 2, len(s) - 1):
        w = s.loc[k]
        x = px[px["code"] == w["code"]].sort_values("date").reset_index(drop=True)
        i = x.index[x["date"] == w["signal_date"]][0]
        en, ex = x.loc[i + 1], x.loc[i + 1 + hold]
        b = px[px["code"] == BENCH].set_index("date")["open"]
        ret = float(ex["open"]) / float(en["open"]) - 1 - 2 * cost
        mkt = float(b[ex["date"]]) / float(b[en["date"]]) - 1
        ok = abs(ret - w["ret"]) < 1e-5 and abs(ret - mkt - w["excess"]) < 1e-5
        if name.startswith("H033"):
            v = x["volume"].to_numpy()
            ratio = v[i - 19: i + 1].mean() / v[max(i - 269, 0): i - 19].mean()
            d = x["close"].pct_change().to_numpy()[i - 19: i + 1]
            cond = (f"20日騰落{x.loc[i, 'close'] / x.loc[i - 20, 'close'] - 1:+.1%} 出来高比率{ratio:.2f} "
                    f"最大の日{v[i - 19: i + 1].max() / v[max(i - 269, 0): i - 19].mean():.1f}倍 最悪の日{d.min():+.1%}")
        else:
            day = list(p.dates).index(w["signal_date"])
            y = px[(px["date"] <= w["signal_date"]) & (px["date"] >= p.dates[day - 59])
                   & px["code"].isin(sec.index[sec == sec[w["code"]]])]
            rows = []
            for c, z in y.groupby("code"):
                cl = z.set_index("date")["close"]
                if len(z) >= TURN_MIN and w["signal_date"] in cl.index and p.dates[day - 5] in cl.index:
                    rows.append((c, (z["close"].astype("float64") * z["volume"]).mean(), cl[w["signal_date"]] / cl[p.dates[day - 5]] - 1))
            z = pd.DataFrame(rows, columns=["c", "to", "r"]).sort_values("to").reset_index(drop=True)
            pos = z.index[z["c"] == w["code"]][0] + 1
            big = z[(z.index + 1) / len(z) > 0.70]["r"].mean()
            me = z.loc[pos - 1, "r"]
            ok = ok and big > 0 and pos / len(z) <= 0.5 and -0.02 <= me <= big / 2
            cond = f"{sec[w['code']]} 大型の平均{big:+.2%} 本人{me:+.2%} 売買代金順位 下から{pos}/{len(z)}"
        print(f"検算2 {name[:7]} {w['signal_date']:%Y-%m-%d} {w['code']}: {cond} | {en['date']:%m-%d}買{en['open']:.1f}→"
              f"{ex['date']:%m-%d}売{ex['open']:.1f} 損益{ret:+.2%}/{w['ret']:+.2%} 差{ret - mkt:+.2%}/{w['excess']:+.2%}"
              f" {'一致' if ok else '不一致（要確認）'}")


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = px[px["date"] <= end]                                # 検証期間は読み込み直後に捨てる
    px = drop_holidays(px)
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    n_day = p.c.notna().sum(axis=1)
    rb = p.c[BENCH].pct_change()
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} {len(p.dates)}日 {len(p.codes)}銘柄 / "
          f"1日の銘柄数 最小{n_day.min()}({n_day.idxmin():%Y-%m-%d}) / 1306の1日騰落 {rb.min():+.1%}〜{rb.max():+.1%}")
    if rb.abs().max() > 0.15:
        raise SystemExit("1306 の騰落が1日15%を超えている。中止する")
    sec = load_all_listed().set_index("code")["sector"].reindex(p.codes)
    sec = sec.where(sec != "-")
    info = {}
    s33, s30 = h033_signals(p, base), h030_signal(p, base, sec, info)
    iv = np.array(list(info.values()))
    print(f"H030 週{len(iv)}回: 対象業種 平均{iv[:, 0].mean():.1f} 選ばれた業種 平均{iv[:, 1].mean():.1f} "
          f"買える小型 平均{iv[:, 2].mean():.0f}銘柄")
    check_lookahead(p, cfg, sec, s33, s30)

    on30 = s30.any(axis=1).to_numpy()
    all30 = base & pd.DataFrame(np.repeat(on30[:, None], len(p.codes), axis=1), index=p.dates, columns=p.codes)
    ref = {"m20": run_all(p, s33["all"], 20, cost), "w5": run_k(p, all30, 5, cost, 4), "w20": run_k(p, all30, 20, cost, 8)}
    plans = (("H033(a) 下げ×出来高比率 下位30%・20日", s33["a"], 20, "m20", "quiet_reversal", {**H33, "vol_side": "low", "exclude_news": False}),
             ("H033(b) 同・材料日のある銘柄を除く・20日", s33["b"], 20, "m20", "quiet_reversal", {**H33, "vol_side": "low", "exclude_news": True}),
             ("H033(比較用) 下げ×出来高比率 上位30%・20日", s33["cmp"], 20, "m20", "quiet_reversal", {**H33, "vol_side": "high", "exclude_news": False}),
             ("H030(a) 業種内リードラグ・5日", s30, 5, "w5", "sector_leadlag", H30),
             ("H030(b) 業種内リードラグ・20日", s30, 20, "w20", "sector_leadlag", H30))
    keys, rows, series = [], [], {}
    for name, sig, hold, rk, key, params in plans:
        t = run_all(p, sig, hold, cost) if rk == "m20" else run_k(p, sig, hold, cost, 4 if hold == 5 else 8)
        lag = 4 if rk == "w20" else 1
        r = {"案": name, "signals": int(sig.to_numpy().sum()), **summarize(t)}
        by = t.groupby("signal_date")["excess"].mean()
        series[name] = by
        vol = p.v.to_numpy()
        r["no_volume_entry"] = int((vol[p.dates.get_indexer(t["entry_date"]), p.codes.get_indexer(t["code"])] == 0).sum())
        r["avg_excess_signal"] = float(by.mean())
        r["t_nw"], r["t_nw_long"] = nw_t(by, lag), nw_t(by, 2 * lag)
        extra = WIDE_COST - 2 * cost
        r["excess_cost05"], r["t_cost05"] = r["avg_excess"] - extra, tval(by - extra)
        a = ref[rk].groupby("signal_date")["excess"].mean().reindex(by.index)
        r["all_excess"], r["all_t"] = float(a.mean()), tval(a)
        r["pick_effect"], r["pick_t"], r["pick_t_nw"] = float((by - a).mean()), tval(by - a), nw_t(by - a, lag)
        r["yearly_excess"] = " ".join(f"{y}:{v:+.2%}" for y, v in by.groupby(by.index.year).mean().items())
        c1 = r["n"] >= 200 and r["avg_excess"] > 0 and r["t_excess_signal"] >= 2.0
        ok = c1 and (rk != "w20" or r["t_nw"] >= 2.0)
        r["予選"] = ("通過" if ok else "落選") if "比較用" not in name else f"対象外（比較用。基準は{'満たす' if ok else '満たさない'}）"
        keys.append(journal.key(key, {**params, "hold": hold}))
        rows.append(r)
        print(f"  {name}: シグナル{r['signals']} 取引{r['n']}件(シグナル日{r['signal_days']}) 勝率{r['win_rate']:.1%} "
              f"平均{r['avg_ret']:+.2%} 市場との差{r['avg_excess']:+.2%}(シグナル日平均{r['avg_excess_signal']:+.2%}) "
              f"t{r['t_excess_signal']:+.2f} NW(ラグ{lag}){r['t_nw']:+.2f} → {r['予選']}\n"
              f"      参考: NW(ラグ{2 * lag}){r['t_nw_long']:+.2f} 往復0.5%なら差{r['excess_cost05']:+.2%}(t{r['t_cost05']:+.2f}) "
              f"買える銘柄すべて{r['all_excess']:+.2%}(t{r['all_t']:+.2f}) 銘柄選びの効果{r['pick_effect']:+.2%}"
              f"(t{r['pick_t']:+.2f} NW{r['pick_t_nw']:+.2f}) 買う日に出来高0 {r['no_volume_entry']}件 年別 {r['yearly_excess']}", flush=True)
        if "比較用" not in name:
            check_trades(px, p, sec, name, t, hold, cost)
    k = list(series)
    d = (series[k[0]] - series[k[2]]).dropna()
    print(f"  参考 H033(a)−比較用: 月平均{d.mean():+.2%} t{tval(d):+.2f} ({len(d)}か月)")

    j = journal.load()                                        # ほかの作業の書き込みを消さないよう、直前に読む
    before = journal.trials(j)
    new = journal.register(j, keys)
    journal.save(j)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h030_h033_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"新たに数えた試行 {new}件 / 試行数 {before}→{journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
