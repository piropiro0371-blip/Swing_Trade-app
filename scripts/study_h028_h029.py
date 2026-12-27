"""
研究リスト H028・H029 の予選（2026-12-27 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
株価は読み込み直後に in_sample_end までで切り捨てる（検証期間の値は計算に一切入らない。
売りが学習期間の後にかかる取引は数えない）。

共通の形成期間: シグナル日 t（月の最終営業日）に対し、終値 t-252 〜 t-21 の値動き（日々の騰落231個。
     過去12か月から直近1か月を除いたもの）。t より後の値は使わない。先頭の252営業日は形成期間に使うため、
     最初のシグナルはデータの始まりから約1年後になる。
     売買の無かった日は5営業日まで前の終値で埋め（騰落0とみなす）、騰落が95%以上そろう銘柄だけを使う。

H028 残差モメンタム（市場に連動しない上げが大きく安定している銘柄は、情報の織り込みが遅く上げが続くという考え）:
     形成期間の日々の騰落を 1306 の騰落に回帰（r = α + β×市場 + e）。
     点数 = α ÷ e の標準偏差。（同じ期間で回帰すると e の合計は必ず0になるので、
     「市場で説明できない上げ」は α に出る。それを固有の値動きの荒さで割り「大きく、しかも安定」を測る）
     (a) 点数の上位10%・20営業日保有
     (b) 形成期間に1日+10%超の上げがある銘柄を除いた中で、点数の上位10%・20営業日保有
H029 じわじわ上げた銘柄（少しずつ届く情報には投資家の反応が遅れるという考え、Frog in the Pan）:
     形成期間の騰落が上位20%かつプラスの銘柄の中で、
     情報の断続性 ID = 騰落の符号 ×（下げた日の割合 − 上げた日の割合）が小さい方から20%を買う。
     (a) 20営業日保有   (b) 40営業日保有
合計4通り。結果を見て案を足したり直したりしない。

共通: 買える銘柄は既存スクリプトと同じ p.tradable。順位はその日の買える銘柄の中で付ける。
     翌営業日の寄り付きで買い、期限の寄り付きで売る。損切りなし。コストは往復 2×cost_per_side。
     市場平均との差 = コスト後の損益 − 同じ期間（買った日の寄り付き〜売った日の寄り付き）の1306の騰落。
     engine.simulate は保有中の銘柄の新しいシグナルを捨てる。月次では同じ銘柄が続けて選ばれるため、
     そのままだと「続けて選ばれた銘柄」だけが抜け落ちる。シグナル月を2組（40日保有は3組）に分けて
     別々に run() し、合わせることで、毎月の選定をすべて数える。

合格ライン（結果を見る前に固定。これまでの予選と同じ）: 学習期間で
  1) 取引200件以上  2) 市場平均との差の平均がプラス
  3) t値 2.0 以上。t値は「シグナル日ごとに平均した差」の時系列で計算。
参考値（合否には使わない）:
  - 月ごとの平均のt値
  - 保有期間の重なりを補正したt値（Newey-West。ラグは20日保有=1、40日保有=2）
  - 40日保有は、1か月おきに分けて重ならないようにした2組それぞれのt値
  - 買える銘柄すべてを毎月買った場合の差（銘柄選びの効果と、対象銘柄群そのものの差を分けて見るため。戦略ではない）
4通りすべてを学習ノートの試行数に数える。予選通過があっても本選には進まない。

使い方: python scripts/study_h028_h029.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, Panel
from src.research import load_config
from scripts.study_h021_h025 import month_end_mask
from scripts.study_h022_h024 import run, summarize, tval

LOOK, SKIP, COVER, JUMP = 252, 21, 0.95, 0.10


def nw_t(s: pd.Series, lag: int) -> float:
    """Newey-West のt値（保有期間の重なりで隣どうしの値が似ることによる水増しを補正する）"""
    x = s.dropna().to_numpy(dtype="float64")
    n = len(x)
    if n <= lag + 2:
        return 0.0
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / (n - 1))) if v > 0 else 0.0


def features(p: Panel) -> dict:
    """月末ごとに、形成期間（t-252〜t-21）だけから各銘柄の値を計算する。"""
    C = p.c.ffill(limit=5).to_numpy(dtype="float64")
    R = np.full_like(C, np.nan)
    R[1:] = C[1:] / C[:-1] - 1
    b = p.codes.get_loc(BENCH)
    out = {}
    for t in np.flatnonzero(month_end_mask(p)):
        if t < LOOK:
            continue
        r = R[t - LOOK + 1: t - SKIP + 1]                 # 終値 t-252→t-251 から t-22→t-21 まで
        m = r[:, [b]]
        ok = np.isfinite(r) & np.isfinite(m)
        n = ok.sum(axis=0)
        r0, m0 = np.where(ok, r, 0.0), np.where(ok, m, 0.0)
        with np.errstate(all="ignore"):
            rm, mm = r0.sum(0) / n, m0.sum(0) / n
            beta = ((r0 * m0).sum(0) / n - rm * mm) / ((m0 ** 2).sum(0) / n - mm ** 2)
            alpha = rm - beta * mm
            res = np.where(ok, r - alpha - beta * m, 0.0)
            sd = np.sqrt((res ** 2).sum(0) / (n - 2))
            score = np.where(sd > 0, alpha / sd, np.nan)
            pret = C[t - SKIP] / C[t - LOOK] - 1
            idisc = np.sign(pret) * ((ok & (r < 0)).sum(0) - (ok & (r > 0)).sum(0)) / n
            jump = (ok & (r > JUMP)).any(axis=0)
        good = n >= COVER * len(r)
        out[t] = pd.DataFrame({"alpha": alpha, "beta": beta, "sd": sd, "score": score,
                               "pret": pret, "id": idisc, "jump": jump}, index=p.codes).where(pd.Series(good, index=p.codes), axis=0)
    return out


def signal(p: Panel, base: pd.DataFrame, feats: dict, kind: str) -> pd.DataFrame:
    sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
    for t, f in feats.items():
        g = f[base.iloc[t].to_numpy()].dropna()
        if kind == "all":
            pick = g.index
        elif kind in ("resid", "resid_nojump"):
            if kind == "resid_nojump":
                g = g[~g["jump"].astype(bool)]
            pick = g.index[g["score"].rank(pct=True) > 0.90]
        else:
            w = g[(g["pret"].rank(pct=True) > 0.80) & (g["pret"] > 0)]
            pick = w.index[w["id"].rank(pct=True) <= 0.20]
        sig.iloc[t, p.codes.get_indexer(pick)] = True
    return sig


def run_all(p: Panel, sig: pd.DataFrame, hold: int, cost: float) -> pd.DataFrame:
    """シグナル月を組に分けて run() し、続けて選ばれた銘柄も捨てずに数える。"""
    k = 2 if hold <= 20 else 3
    days = np.flatnonzero(sig.any(axis=1).to_numpy())
    parts = []
    for g in range(k):
        s = pd.DataFrame(False, index=sig.index, columns=sig.columns)
        s.iloc[days[g::k]] = sig.iloc[days[g::k]].to_numpy()
        parts.append(run(p, s, hold, cost))
    return pd.concat([x for x in parts if len(x)], ignore_index=True)


def check(p: Panel, feats: dict, sig: pd.DataFrame) -> None:
    """市場リターン・残差・先読みの検算"""
    b = p.c[BENCH]
    rb = b.pct_change()
    print(f"検算1 1306: 欠損{int(b.isna().sum())}日 騰落の最小{rb.min():+.2%}({rb.idxmin():%Y-%m-%d}) "
          f"最大{rb.max():+.2%}({rb.idxmax():%Y-%m-%d}) 騰落0の日{int((rb == 0).sum())}日 期間騰落{b.iloc[-1] / b.iloc[0] - 1:+.1%}")
    if rb.abs().max() > 0.15:
        raise SystemExit("1306 の騰落が1日15%を超えている。分割の未調整などを疑い、中止する")
    ts = list(feats)
    for t, code in ((ts[0], "7203"), (ts[len(ts) // 2], "8306"), (ts[-1], "9432"), (ts[-1], "5401")):
        if code not in p.codes or not np.isfinite(feats[t].at[code, "score"]):
            print(f"検算2 {code}: データ無し")
            continue
        c = p.c[[code, BENCH]].iloc[: t + 1].ffill(limit=5).iloc[-(LOOK + 1): -SKIP]   # t までを切り出し別の方法で計算
        r = c.pct_change().dropna()
        X = np.column_stack([np.ones(len(r)), r[BENCH]])
        (a, be), *_ = np.linalg.lstsq(X, r[code].to_numpy(dtype="float64"), rcond=None)
        e = r[code] - a - be * r[BENCH]
        sc = a / np.sqrt((e ** 2).sum() / (len(r) - 2))
        f = feats[t].loc[code]
        print(f"検算2 {p.dates[t]:%Y-%m-%d} {code}: n={len(r)} β {f['beta']:.4f}/{be:.4f} "
              f"点数 {f['score']:.5f}/{sc:.5f} 形成期間騰落 {f['pret']:+.2%}/{c[code].iloc[-1] / c[code].iloc[0] - 1:+.2%} "
              f"残差と市場の相関 {np.corrcoef(e, r[BENCH])[0, 1]:+.1e}")
    t = ts[len(ts) // 2]                                  # t より後を壊しても値が変わらなければ先読みは無い
    q = Panel.__new__(Panel)
    q.c, q.dates, q.codes = p.c.copy(), p.dates, p.codes
    q.c.iloc[t + 1:] = 1.0
    same = np.allclose(features(q)[t].astype("float64"), feats[t].astype("float64"), equal_nan=True)
    print(f"検算3 {p.dates[t]:%Y-%m-%d} より後の株価を1円に置き換えても点数は{'同じ（先読み無し）' if same else '変わった（先読みあり）'}")
    if not same:
        raise SystemExit("先読みがある")


def main():
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = px[px["date"] <= end]                                # 検証期間は読み込み直後に捨てる
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} {len(p.codes)}銘柄")
    feats = features(p)
    ts = list(feats)
    print(f"シグナル月 {p.dates[ts[0]]:%Y-%m-%d}〜{p.dates[ts[-1]]:%Y-%m-%d} {len(ts)}回 / 買える銘柄（形成期間あり）"
          f" 1回平均 {np.mean([len(f[base.iloc[t].to_numpy()].dropna()) for t, f in feats.items()]):.0f}銘柄")
    j = journal.load()
    before = journal.trials(j)
    keys, rows = [], []
    allsig = signal(p, base, feats, "all")
    check(p, feats, allsig)

    form = {"look": LOOK, "skip": SKIP, "cover": COVER}
    plans = (("H028(a) 残差モメンタム上位10%・20日", "resid", 20, "residual_momentum", {**form, "top": 0.10, "jump_max": None}),
             ("H028(b) 同・+10%超の日がある銘柄を除く・20日", "resid_nojump", 20, "residual_momentum",
              {**form, "top": 0.10, "jump_max": JUMP}),
             ("H029(a) 上昇率上位20%×じわじわ上位20%・20日", "frog", 20, "frog_in_pan", {**form, "top": 0.20, "id_low": 0.20}),
             ("H029(b) 同・40日", "frog", 40, "frog_in_pan", {**form, "top": 0.20, "id_low": 0.20}),
             ("参考 買える銘柄すべて・20日", "all", 20, None, None),
             ("参考 買える銘柄すべて・40日", "all", 40, None, None))
    for name, kind, hold, key, params in plans:
        sig = allsig if kind == "all" else signal(p, base, feats, kind)
        t = run_all(p, sig, hold, cost)
        r = {"案": name, "signals": int(sig.to_numpy().sum()), **summarize(t)}
        by = t.groupby("signal_date")["excess"].mean()
        r["avg_excess_signal"] = float(by.mean())
        r["t_nw"] = nw_t(by, 1 if hold <= 20 else 2)
        r["autocorr1"] = float(by.autocorr(1))
        ent = t.groupby("signal_date")["entry_date"].min()
        ex = t.groupby("signal_date")["exit_date"].min()
        r["overlap_pairs"] = int((ent.shift(-1) < ex).sum())
        r["t_even"], r["t_odd"] = tval(by.iloc[::2]), tval(by.iloc[1::2])
        r["yearly_excess"] = " ".join(f"{y}:{v:+.2%}" for y, v in by.groupby(by.index.year).mean().items())
        if key:
            ok = r["n"] >= 200 and r["avg_excess"] > 0 and r["t_excess_signal"] >= 2.0
            r["予選"] = "通過" if ok else "落選"
            keys.append(journal.key(key, {**params, "hold": hold}))
        else:
            r["予選"] = "参考"
        rows.append(r)
        print(f"  {name}: シグナル{r['signals']} 取引{r['n']}件(シグナル日{r['signal_days']}) 勝率{r['win_rate']:.1%} "
              f"平均{r['avg_ret']:+.2%} 市場との差{r['avg_excess']:+.2%}(シグナル日平均{r['avg_excess_signal']:+.2%}) "
              f"t(シグナル日){r['t_excess_signal']:+.2f} t(月){r['t_excess_month']:+.2f} → {r['予選']}\n"
              f"      参考: 重なり補正t{r['t_nw']:+.2f} 1か月おきの2組t{r['t_even']:+.2f}/{r['t_odd']:+.2f} "
              f"自己相関{r['autocorr1']:+.2f} 次の買いと重なる回{r['overlap_pairs']} 年別 {r['yearly_excess']}", flush=True)

    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h028_h029_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / 試行数 {before}→{journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
