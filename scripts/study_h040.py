"""
研究リスト H040 の予選（2027-01-02 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
株価と配当は読み込み直後に in_sample_end までで切り捨てる（売りが学習期間の後にかかる取引は数えない）。
分割の履歴だけは学習期間より後の分も使う（今の株価から当時の実際の値段へ戻す計算に要るため。成績は見ない）。
定義・打ち切りの基準・合格ラインは、全銘柄の件数と成績を見る前に決めた。

H040 配当利回りが高い銘柄を60営業日持つ（成長の話題が無いために安く放置された会社を、話題の株に乗り換える人から安く買う、という考え）:
  判定: 各月（M月）の最終営業日 t の終値。配当利回り = 権利落ち日が M-14月の初め〜M-3月の終わりの配当の合計 ÷ 配当の調整をしていない t の終値
  対象: 買える銘柄（p.tradable の条件。株価の上限だけは当時の実際の値段×100株 <= 資金）で、利回りが 0%より大きく8%以下
  買い: 翌営業日の寄り付き。売り: 買った日から60営業日後の寄り付き。損切りなし、往復コスト 2×cost_per_side
  (a) 対象の中で利回り上位20%
  (b) (a)のうち、合計した配当が、その前の12か月（M-26月〜M-15月）の合計以上のもの（減配していない会社）
  (比較用) 対象の中で利回り下位20%。採用候補ではないが試行数に数える。合計3通り。結果を見て足したり直したりしない

合格ライン（すべて満たすこと）: 1) 取引200件以上  2) コスト差引後の市場平均（1306、配当込み、同じ期間）との差の平均がプラス
  3) 月ごとの平均の差のt値 2.0以上  4) Newey-West 補正後も 2.0以上（60営業日は約3か月なので、ラグ2とラグ3の両方で）
  5) 比較用の下位20%を上回る（月ごとの差の平均がプラス。研究リストの注意(9)）
  通過しても本選には進まない。

データの打ち切り基準（全銘柄を取る前に決めた。1つでも外れたら成績を計算しない）:
  A) 2014年1月から上場している銘柄のうち、その年に配当のある銘柄の割合が、2015年で2018年の90%以上（古い年ほど欠けていないか）
  B) 前年と翌年に配当があるのに、その年だけ配当が無い銘柄の割合が、2015〜2019年の各年で5%未満（虫食いが無いか）
  C) 分割の前後の配当のうち、基準がそろっていない疑いのあるものが、全配当の5%未満
  D) 手元の配当込み株価（調整後）が、この配当の記録と合っている割合が95%以上

実装で補った点（成績を計算する前に決めた）:
  1) 20銘柄の確認で、分割の権利落ちと同じころの配当に、分割の倍率だけ額がずれた記録が見つかった（4389 の 2019-03-27 は3倍、
     5401 の 2015-09-28 は10倍）。また 8919 の2016年には株価の何倍もの配当があった。次を「疑いのある配当」とする:
       ・1.5倍以上の分割（併合も）の前後10日以内にあり、約1年前か1年後の同じ時期の配当（無ければ前後400日の中央値）との比が、
         1倍より分割の倍率に近いもの   ・1回の配当が、直前の終値（配当調整なし）の20%を超えるもの
     利回りの計算（(b)は前の12か月も）に疑いのある配当が入る銘柄は、その月の対象から外す。
     保有中に疑いのある配当が入る取引は、損益も壊れているので数えない（件数と、入れた場合の数字を報告する）
  2) 配当の取得に失敗した銘柄は、無配とせずに対象から外す
  3) (b) は、M-26月の初めより前から株価のある銘柄だけで判定する（上場前は配当を比べられないため）
  4) 始値なし・出来高0で買えない銘柄は数えない。売る日に始値が無ければ、次に始値の付いた日に売り、1306も同じ日まで測る
  5) 全シグナルを独立の取引として直接計算する（同じ銘柄が続けて選ばれても捨てない）。4組に分けた engine.simulate の件数と突き合わせる

診断（選び直しに使わない）: 年別、同じ業種の買える銘柄の平均との差、2022年のシグナルを除いた数字、コスト差引前、往復0.5%、
  買える銘柄すべてを買った場合との差、3か月おきの重ならない3系列。

結果（2027-01-02、1回だけ実行。定義は変えていない）: 2案とも落選。
     (a) 7,026件・60か月 平均+1.60% 市場平均との差+0.09% t+0.11（Newey-West ラグ3 +0.08）
     (b) 5,800件・60か月 平均+1.42% 市場平均との差+0.09% t+0.15（同 +0.11）
     (比較用) 6,965件 差-0.56% t-0.93。上位は下位を0.8%上回るが、統計的には区別できない（NW3 +0.54）。
     2022年のシグナルを除くと (a)-0.25%・(b)-0.27%。プラスは2017年の3か月と2021・2022年だけ。

使い方: python scripts/study_h026.py fetch   （配当調整なしの終値と分割の履歴。H026 と共用）
        python scripts/study_h040.py fetch   （2014年からの配当）
        python scripts/study_h040.py check   （データの確認と件数、先読みの検算。成績は出さない）
        python scripts/study_h040.py         （全部。docs/data には何も書かない）
"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, Panel
from src.research import load_config
from src.universe import load_all_listed, to_ticker
from scripts.study_h021_h025 import month_end_mask
from scripts.study_h022_h024 import tval
from scripts.study_h026 import OUT, RAW_PATH, SPLIT_PATH, actual_price, trades
from scripts.study_h028_h029 import nw_t
from scripts.study_h030_h033 import WIDE_COST, drop_holidays, run_k

DIV_PATH = os.path.join(data.CACHE_DIR, "dividends_2014.parquet")
FIRST_PATH = os.path.join(data.CACHE_DIR, "first_date_2014.parquet")
SPL_PATH = os.path.join(data.CACHE_DIR, "splits_2014.parquet")
HOLD, TOP, CAP, N_MIN, T_MIN = 60, 0.20, 0.08, 200, 2.0


def fetch() -> None:
    import yfinance as yf
    if os.path.exists(DIV_PATH) and os.path.exists(FIRST_PATH) and os.path.exists(SPL_PATH):
        return
    end = pd.Timestamp(load_config()["in_sample_end"]) + pd.Timedelta(days=1)
    todo = sorted(set(load_all_listed()["code"]) | {BENCH})
    dv, fd, sp = [], [], []
    for attempt in range(2):
        miss = []
        for i in range(0, len(todo), data.BATCH):
            b = todo[i:i + data.BATCH]
            raw = yf.download([to_ticker(c) for c in b], start="2014-01-01", end=end, interval="1d", auto_adjust=False,
                              actions=True, group_by="ticker", threads=True, progress=False)
            for c in b:
                s = raw[to_ticker(c)] if to_ticker(c) in raw.columns.get_level_values(0) else None
                if s is None or s["Close"].notna().sum() == 0:
                    miss.append(c)                            # 2023年以後に上場した銘柄もここに入る
                    continue
                dt = pd.to_datetime(s.index).tz_localize(None).normalize()
                fd.append((c, dt[s["Close"].notna().to_numpy()][0]))
                for col, dst in (("Dividends", dv), ("Stock Splits", sp)):
                    x = s[col].fillna(0).to_numpy()
                    dst += [(c, d, float(v)) for d, v in zip(dt[x > 0], x[x > 0])]
            print(f"  {attempt + 1}回目 {min(i + data.BATCH, len(todo))}/{len(todo)}", flush=True)
            time.sleep(1)
        todo = miss
        if not todo:
            break
    print(f"取れなかった銘柄（2023年以後の上場を含む） {len(todo)}")
    pd.DataFrame(dv, columns=["code", "date", "div"]).to_parquet(DIV_PATH, index=False)
    pd.DataFrame(sp, columns=["code", "date", "ratio"]).to_parquet(SPL_PATH, index=False)
    pd.DataFrame(fd, columns=["code", "first"]).to_parquet(FIRST_PATH, index=False)


def flag(dv: pd.DataFrame, spl: pd.DataFrame, rawl: pd.DataFrame) -> pd.DataFrame:
    """疑いのある配当に印を付ける（定義は冒頭の補った点1）。"""
    dv = dv.sort_values(["date", "code"]).reset_index(drop=True)
    big = spl[np.abs(np.log(spl["ratio"])) >= np.log(1.5) - 1e-9]
    pr = rawl.sort_values("date").rename(columns={"close": "prev"})
    dv["date"], pr["date"] = dv["date"].astype("datetime64[ns]"), pr["date"].astype("datetime64[ns]")
    dv = pd.merge_asof(dv, pr, on="date", by="code", allow_exact_matches=False, tolerance=pd.Timedelta(days=15))
    dv["huge"] = dv["div"] > 0.20 * dv["prev"]
    dv["near"], dv["basis"] = False, False
    g = {c: x for c, x in dv[dv["code"].isin(big["code"])].groupby("code")}
    for c, d, r in big.itertuples(index=False):
        x = g.get(c)
        if x is None:
            continue
        for i in x.index[(x["date"] - d).abs() <= pd.Timedelta(days=10)]:
            dv.loc[i, "near"] = True
            gap = (x["date"] - x.at[i, "date"]).dt.days.abs()
            ref = x.loc[gap.between(330, 400), "div"]
            if ref.empty:
                ref = x.loc[gap.between(1, 400), "div"]
            if len(ref) and abs(np.log(x.at[i, "div"] / ref.median())) > abs(np.log(r)) / 2:
                dv.loc[i, "basis"] = True
    dv["bad"] = dv["huge"] | dv["basis"]
    return dv


def quality(p: Panel, dv: pd.DataFrame, first: pd.Series, rawl: pd.DataFrame) -> None:
    old = first.index[(first <= "2014-01-31") & (first.index != BENCH)]
    has = dv[dv["code"].isin(old)].groupby(["code", dv["date"].dt.year]).size().unstack(fill_value=0).reindex(old, fill_value=0) > 0
    rate = has.mean()
    gaps = {y: float((has[y - 1] & has[y + 1] & ~has[y]).sum() / max((has[y - 1] & has[y + 1]).sum(), 1)) for y in range(2015, 2022)}
    print(f"データ確認A: 2014年1月から上場 {len(old)}銘柄の、配当のある割合 {' '.join(f'{y}:{v:.1%}' for y, v in rate.items())}")
    print(f"データ確認B: 前年と翌年だけ配当がある割合 {' '.join(f'{y}:{v:.1%}' for y, v in gaps.items())}")
    share = dv["bad"].mean()
    print(f"データ確認C: 配当 {len(dv):,}件のうち 分割の前後10日 {int(dv['near'].sum())}件、そのうち基準のずれの疑い {int(dv['basis'].sum())}件 / "
          f"株価の20%超 {int(dv['huge'].sum())}件 / 疑いの合計 {share:.2%}")
    raw = rawl.pivot(index="date", columns="code", values="close").reindex(index=p.dates, columns=p.codes)
    f = p.c.astype("float64") / raw
    step = (f.shift(1) / f).to_numpy()                        # 権利落ち日の段差 = 1 - 配当/前日終値
    x = dv[dv["date"].isin(p.dates) & dv["code"].isin(p.codes) & dv["prev"].notna()]
    got = step[p.dates.get_indexer(x["date"]), p.codes.get_indexer(x["code"])]
    err = np.abs(got - (1 - x["div"] / x["prev"]).to_numpy())
    err = err[np.isfinite(err)]
    fit = float((err < 0.002).mean())
    print(f"データ確認D: 調整後の株価と配当の記録が合う割合 {fit:.1%}（{len(err):,}件、許容0.2%）")
    b = dv[dv["code"] == BENCH]
    print(f"  1306の配当 {' '.join(f'{d:%y-%m}:{v:g}' for d, v in zip(b['date'], b['div']))}")
    ok = {"A": rate[2015] >= 0.9 * rate[2018], "B": all(gaps[y] < 0.05 for y in range(2015, 2020)), "C": share < 0.05, "D": fit >= 0.95}
    print(f"  判断 {ok}")
    if not all(ok.values()):
        raise SystemExit("データの基準を満たさない。成績を計算せずに止める")


def monthly_sums(dv: pd.DataFrame, codes: pd.Index) -> tuple:
    """権利落ち月×銘柄の、配当の合計と、疑いのある配当の件数"""
    m = pd.period_range("2014-01", "2022-12", freq="M")
    k = dv[dv["code"].isin(codes)].assign(m=dv["date"].dt.to_period("M"), bad=dv["bad"].astype(int))
    s = k.pivot_table(index="m", columns="code", values="div", aggfunc="sum").reindex(index=m, columns=codes).fillna(0.0)
    b = k.pivot_table(index="m", columns="code", values="bad", aggfunc="sum").reindex(index=m, columns=codes).fillna(0)
    return s, b


def build(p: Panel, rawc: pd.DataFrame, sp: pd.DataFrame, dv: pd.DataFrame, first: pd.Series, cfg: dict) -> tuple:
    """判定日 t の行に True を置いた表と、利回りの表、月ごとの件数"""
    raw = actual_price(p, rawc, sp)
    base = (raw * cfg["lot"] <= cfg["capital"] + 1) & p.c.notna() & (p.turnover(20) >= cfg["min_turnover"]) & p.sma(200).notna()
    base[BENCH] = False
    px = rawc.reindex(index=p.dates, columns=p.codes)         # 今の株数基準・配当調整なし（配当の額と同じ基準）
    s, b = monthly_sums(dv, p.codes)
    fst = first.reindex(p.codes)
    out = {k: np.zeros(base.shape, dtype=bool) for k in ("a", "b", "low", "all")}
    yld, info = {}, []
    for t in np.flatnonzero(month_end_mask(p)):
        M = p.dates[t].to_period("M")
        now, old = slice(M - 14, M - 3), slice(M - 26, M - 15)
        ok = base.iloc[t]
        if not ok.any():
            continue
        d1, d0 = s.loc[now].sum(), s.loc[old].sum()
        assert len(s.loc[now]) == 12 and len(s.loc[old]) == 12
        y = d1 / px.iloc[t]
        bad1, bad0 = b.loc[now].sum() > 0, b.loc[old].sum() > 0
        pool = ok & fst.notna() & ~bad1 & (y > 0) & (y <= CAP)
        q = y.where(pool).rank(pct=True)
        a = pool & (q > 1 - TOP)
        out["a"][t] = a
        out["b"][t] = a & (d1 >= d0 * (1 - 1e-6)) & ~bad0 & (fst < (M - 26).start_time + pd.Timedelta(days=7))
        out["low"][t] = pool & (q <= TOP)
        out["all"][t] = ok
        yld[t] = y
        info.append({"buyable": ok.sum(), "no_data": (ok & fst.isna()).sum(), "bad": (ok & bad1).sum(), "zero": (ok & (d1 == 0)).sum(),
                     "over8": (ok & ~bad1 & (y > CAP)).sum(), "pool": pool.sum(), "ya": y[a].mean(), "yl": y[out["low"][t]].mean()})
    return {k: pd.DataFrame(v, index=p.dates, columns=p.codes) for k, v in out.items()}, yld, pd.DataFrame(info)


def check_lookahead(p, rawc, sp, dv, first, cfg, sig) -> None:
    """t より後の株価と、M-2月以後の配当を壊しても、t までのシグナルが変わらないこと"""
    rng = np.random.default_rng(0)
    days = np.flatnonzero(sig["a"].any(axis=1).to_numpy())
    for t in (days[len(days) // 2], days[-2]):
        q = copy.copy(p)
        q._cache = {}
        for a in ("o", "h", "l", "c", "v"):
            w = getattr(p, a).copy()
            w.iloc[t + 1:] = (w.iloc[t + 1:] * rng.uniform(0.3, 3, (len(w) - t - 1, w.shape[1]))).astype(w.dtypes.iloc[0])
            setattr(q, a, w)
        rc, d2 = rawc.copy(), dv.copy()
        m = rc.index > p.dates[t]
        rc.loc[m] = rc.loc[m] * rng.uniform(0.3, 3, (m.sum(), rc.shape[1]))
        k = d2["date"] >= (p.dates[t].to_period("M") - 2).start_time
        d2.loc[k, "div"] *= rng.uniform(0.1, 5, k.sum())
        s2 = build(q, rc, sp, d2, first, cfg)[0]
        same = all(s2[n].iloc[: t + 1].equals(sig[n].iloc[: t + 1]) for n in sig)
        print(f"検算1 {p.dates[t]:%Y-%m-%d} より後の株価と M-2月以後の配当を壊す: それまでのシグナルは{'同じ（先読み無し）' if same else '変わった'} / "
              f"後は{'変わった（壊し方は有効）' if not s2['a'].iloc[t + 1:].equals(sig['a'].iloc[t + 1:]) else '変わらない'}")
        if not same:
            raise SystemExit("先読みがある")


def by_hand(px, rawl, sp, dv, name, t, cost) -> None:
    s = t.sort_values(["date", "code"]).reset_index(drop=True)
    bx = px[px["code"] == BENCH].set_index("date")["open"]
    cal = sorted(px["date"].unique())
    for k in (len(s) // 5, len(s) // 2, len(s) - 1):
        w = s.loc[k]
        o = px[px["code"] == w["code"]].set_index("date")["open"]
        D, E = w["date"], w["exit"]
        S = pd.Timestamp(cal[cal.index(D) - 1])
        ret = float(o[E]) / float(o[D]) - 1 - 2 * cost
        dif = ret - (float(bx[E]) / float(bx[D]) - 1)
        c = float(rawl[(rawl["code"] == w["code"]) & (rawl["date"] == S)]["close"].iloc[0])
        yen = c * sp[(sp["code"] == w["code"]) & (sp["date"] > S)]["ratio"].prod()
        m0 = S.replace(day=1)
        x = dv[dv["code"] == w["code"]]
        d1 = x[(x["date"] >= m0 - pd.DateOffset(months=14)) & (x["date"] < m0 - pd.DateOffset(months=2))]["div"].sum()
        d0 = x[(x["date"] >= m0 - pd.DateOffset(months=26)) & (x["date"] < m0 - pd.DateOffset(months=14))]["div"].sum()
        ok = abs(ret - w["ret"]) < 1e-5 and abs(dif - w["excess"]) < 1e-5 and abs(d1 / c - w["yld"]) < 1e-6 and yen * 100 <= 200_001 \
            and cal.index(E) - cal.index(D) >= HOLD and S.month != D.month and ("(b)" not in name or d1 >= d0 * (1 - 1e-6))
        print(f"   検算2 {S:%Y-%m-%d} {w['code']} 当時{yen:.0f}円 配当{d0:g}→{d1:g} 利回り{d1 / c:.2%} {D:%m-%d}買→{E:%Y-%m-%d}売 "
              f"損益{ret:+.2%}/{w['ret']:+.2%} 差{dif:+.2%}/{w['excess']:+.2%} {'一致' if ok else '不一致（要確認）'}")


def main(check_only: bool) -> None:
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = drop_holidays(px[px["date"] <= end])
    p = Panel(px)
    sp, rawl = pd.read_parquet(SPLIT_PATH), pd.read_parquet(RAW_PATH)
    rawl = rawl[rawl["date"] <= end]
    first = pd.read_parquet(FIRST_PATH).drop_duplicates("code").set_index("code")["first"]
    dv = pd.read_parquet(DIV_PATH)
    dv = flag(dv[dv["date"] <= end], pd.read_parquet(SPL_PATH), rawl)
    quality(p, dv, first, rawl)
    rawc = rawl.pivot(index="date", columns="code", values="close")
    sig, yld, info = build(p, rawc, sp, dv, first, cfg)
    print(f"学習期間 {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} / 判定 {len(info)}か月 / 1か月の平均: {info.mean().round(4).to_dict()}")
    check_lookahead(p, rawc, sp, dv, first, cfg, sig)
    for n in ("a", "b", "low"):
        k = sig[n].sum(axis=1)
        print(f"  {n}: シグナル {int(k.sum()):,}件 {int((k > 0).sum())}か月 1か月{k[k > 0].min()}〜{k[k > 0].max()}銘柄")
    if check_only:
        return

    sec = load_all_listed().set_index("code")["sector"]
    bad = {c: np.sort(x["date"].to_numpy()) for c, x in dv[dv["bad"]].groupby("code")}

    def run60(s: pd.DataFrame) -> tuple:
        t, cnt = trades(p, s.shift(1, fill_value=False).to_numpy(dtype=bool), HOLD, cost)        # 買う日の行へ1日ずらす
        t["bad"] = [c in bad and bool(((bad[c] > d.to_datetime64()) & (bad[c] <= e.to_datetime64())).any())
                    for c, d, e in zip(t["code"], t["date"], t["exit"])]
        pos = p.dates.get_indexer(t["date"]) - 1
        Y = np.full((len(p.dates), len(p.codes)), np.nan)
        for i, y in yld.items():
            Y[i] = y.to_numpy(dtype="float64")
        t["yld"] = Y[pos, p.codes.get_indexer(t["code"])]
        t["sec"] = t["code"].map(sec)
        return t, cnt

    allt = run60(sig["all"])[0]
    allt = allt[~allt["bad"]]
    am = allt.groupby("date")["excess"].mean()
    sg = allt.groupby(["date", "sec"])["ret"].agg(["mean", "size"])
    sg = sg["mean"].where(sg["size"] >= 3)
    rows, keys, by_all = [], [], {}
    res = {}
    for name, n in (("H040(a) 利回り上位20%", "a"), ("H040(b) 同・減配なし", "b"), ("比較用 利回り下位20%", "low")):
        full, cnt = run60(sig[n])
        res[n] = (name, full, cnt)
        by_all[n] = full[~full["bad"]].groupby("date")["excess"].mean()
    for n, (name, full, cnt) in res.items():
        t, by = full[~full["bad"]].copy(), by_all[n]
        eng = run_k(p, sig[n], HOLD, cost, 4)
        t1, n2, n3 = tval(by), nw_t(by, 2), nw_t(by, 3)
        vs = (by - by_all["low"]).dropna()
        ok = len(t) >= N_MIN and t["excess"].mean() > 0 and min(t1, n2, n3) >= T_MIN and vs.mean() > 0
        t["sx"] = t["ret"] - sg.reindex(pd.MultiIndex.from_frame(t[["date", "sec"]])).to_numpy()
        sx = t.groupby("date")["sx"].mean()
        sm = by.index.map(lambda d: p.dates[p.dates.get_loc(d) - 1].year)                        # 判定日の年
        x22 = by[sm != 2022]
        al = (by - am.reindex(by.index))
        fb = full.groupby("date")["excess"].mean()
        r = {"案": name, "n": len(t), "months": len(by), "win_rate": (t["ret"] > 0).mean(), "beat_rate": (t["excess"] > 0).mean(),
             "avg_ret": t["ret"].mean(), "avg_excess": t["excess"].mean(), "month_excess": by.mean(), "t": t1, "t_nw2": n2, "t_nw3": n3,
             "gross_excess": t["excess"].mean() + 2 * cost, "cost05": t["excess"].mean() - (WIDE_COST - 2 * cost), "vs_low": vs.mean(), "vs_low_nw3": nw_t(vs, 3),
             "sector_ex": sx.mean(), "sector_nw3": nw_t(sx, 3), "ex2022": x22.mean(), "ex2022_t": tval(x22), "ex2022_nw3": nw_t(x22, 3),
             "all_excess": am.mean(), "pick": al.mean(), "pick_nw3": nw_t(al, 3), "yld": t["yld"].mean(), "bad_hold": int(full["bad"].sum()),
             "with_bad": full["excess"].mean(), "with_bad_nw3": nw_t(fb, 3), "engine_n": len(eng), **cnt,
             "yearly": " ".join(f"{y}:{v:+.2%}({k})" for (y, v), k in zip(by.groupby(sm).mean().items(), by.groupby(sm).size())),
             "予選": ("通過" if ok else "落選") if n != "low" else "対象外（比較用）"}
        rows.append(r)
        keys.append(journal.key("dividend_yield", {"side": "low" if n == "low" else "high", "pct": TOP, "cap": CAP, "no_cut": n == "b",
                                                   "lag_months": 3, "hold": HOLD}))
        print(f"\n{name}: 取引{r['n']:,}件・{r['months']}か月 勝率{r['win_rate']:.1%} 平均{r['avg_ret']:+.2%} 市場との差{r['avg_excess']:+.2%}"
              f"(月平均{r['month_excess']:+.2%}) t{t1:+.2f} NW(2){n2:+.2f} NW(3){n3:+.2f} → {r['予選']}\n"
              f"   コスト前{r['gross_excess']:+.2%} 往復0.5%{r['cost05']:+.2%} / 下位20%との差{r['vs_low']:+.2%}(NW3 {r['vs_low_nw3']:+.2f}) / 同じ業種との差{r['sector_ex']:+.2%}(NW3 {r['sector_nw3']:+.2f})\n"
              f"   2022年を除く{r['ex2022']:+.2%}(t{r['ex2022_t']:+.2f} NW3 {r['ex2022_nw3']:+.2f}, {len(x22)}か月) / 買える銘柄すべて{r['all_excess']:+.2%} → 選ぶ効果{r['pick']:+.2%}(NW3 {r['pick_nw3']:+.2f})\n"
              f"   市場に勝った割合{r['beat_rate']:.1%} 平均利回り{r['yld']:.2%} / 疑いの配当で外した{r['bad_hold']}件（入れると{r['with_bad']:+.2%}, NW3 {r['with_bad_nw3']:+.2f}） / {cnt} engineの件数{len(eng)}(外す前{len(full)})\n"
              f"   年別（判定月） {r['yearly']}\n   重ならない3系列 {' '.join(f'{by.iloc[g::3].mean():+.2%}(t{tval(by.iloc[g::3]):+.2f},{len(by.iloc[g::3])})' for g in range(3))}\n"
              f"   業種の多い順 {' '.join(f'{a}{b:.0%}' for a, b in t['sec'].value_counts(normalize=True).head(6).items())}", flush=True)
        by_hand(px, rawl, sp, dv, name, t, cost)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "h040_prelim.csv"), index=False, encoding="utf-8-sig")
    print(f"\n試した設定 {len(keys)}通り（学習ノートには書き込まない）。登録済みと重複 {len(set(keys) & set(journal.load()['keys']))}")
    for x in keys:
        print("  " + x)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "fetch":
        fetch()
    else:
        main(mode == "check")
