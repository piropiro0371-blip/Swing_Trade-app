"""
研究リスト H035・H036 の予選（2027-01-01 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
株価と為替は読み込み直後に in_sample_end までで切り捨てる（売りが学習期間の後にかかる取引は数えない）。
分割の履歴だけは学習期間より後の分も使う。今の株価から「その日の実際の値段」へ戻す計算に要るため（成績は見ない）。
以下の定義・設定・打ち切りの基準・合格ラインは、件数も成績も見る前に決めた。

H035 株式分割の直後に買う（100株の金額が下がって新しい買い手が加わり、数週間〜数か月かけて広がるという考え）:
     E日 = 1株を1.5株以上に分ける分割の権利落ち日（Yahooの日付。取引の無い日なら次の営業日）。
     E日の終値で判定し、翌営業日の寄り付きで買う。次をすべて満たすもの:
       (1) E日の実際の値段×100株 <= 資金20万円
           実際の値段 = 配当の調整をしていない終値 × splits.raw_factor（E日より後の分割を戻す倍率）
       (2) 売買代金20日中央値が min_turnover 以上、200日平均が計算できる（p.tradable と同じ。株価の上限だけ(1)に替える）
       (3) 調整後の株価のE日の前日比が±40%以内（超えるものは分割の調整誤りとみなして除き、件数を報告する）
     (a) 20営業日保有   (b) 60営業日保有
     (比較用1・2) (a)を、分割前日の実際の値段×100株が50万円以上の組と未満の組に分けたもの（20営業日保有）。
         予算の条件は(a)と同じ。採用候補ではないが試行数に数える
     件数の打ち切り: (a)で数えられる取引が200件未満ならH035の成績は一切計算しない。
         (a)が200件以上で(b)だけ200件未満なら(b)を計算しない
     t値は E日の月ごとに平均した差で計算。(b)は隣の月と重なるので Newey-West（ラグ3か月）でも 2.0 以上が必要

H036 為替の遅れ（為替による増益が業績予想に反映されるのは後になるという考え）: 月の最終営業日 t の終値でシグナル。
     ドル円 = Yahoo の JPY=X の終値（上がる＝円安）。各営業日 d の値は「d より前の日付の最後の終値」だけを使う
     感応度 = t までに終わった直近52週の週次騰落を、切片・1306の週次騰落・ドル円の週次騰落で回帰した、ドル円の係数。
         週は月〜日、週の最終営業日の終値どうしの騰落。52週のうち47週以上の値がある銘柄だけ
     点数 = 感応度 × 直近63営業日のドル円の騰落率。買える銘柄（p.tradable）で感応度のある中の上位10%を、
         翌営業日の寄り付きで買い、20営業日後の寄り付きで売る
     (a) 基本形   (b) (a)のうち、直近63営業日の1306との差が買える銘柄の中央値より低いもの
     感応度が保たれるかの判断（先に計算し、駄目なら成績を計算せず打ち切る）:
         隣の月の感応度は52週のうち約48週が同じデータなので、そのまま比べると保たれて見えるのが当たり前。
         そこで、月末 t の感応度の上位10%を、計算に使っていない次の1か月の週次騰落で測り直す:
         次の月末までの各週に「上位10%の等加重平均 − 買える銘柄の等加重平均」を作り、全期間をつないで
         1306とドル円で回帰する。次の両方を満たせば「保たれる」とする
           基準1) ドル円の係数がプラスで、t値 2.0 以上
           基準2) その係数が、選んだ時点の感応度の差（上位10%の平均 − 全体の平均。月の平均）の25%以上
         参考（判断に使わない）: 下位10%の同じ数字、翌月も上位10%に残る割合、12か月後の感応度との順位相関
     参考値: 2022年のシグナルを除いた数字、同じ業種（33業種・買える銘柄3つ以上）の平均との差

成績を見る設定は最大6通り（H035 4通り・H036 2通り）。結果を見て案を足したり直したりしない。

共通: 損切りなし。コストは往復 2×cost_per_side。市場平均との差 = コスト後の損益 − 同じ期間（寄り付き〜寄り付き）の1306。
     engine.simulate は保有中の銘柄の新しいシグナルを捨てるので、H036はシグナル月を2組に分けて全件数える。
     H035は同じ銘柄の分割が保有期間中に重ならないことを件数の一致で確かめる。

合格ライン: 1) 取引200件以上  2) コスト差引後の市場平均との差の平均がプラス  3) シグナル月ごとの平均差のt値 2.0 以上
     4) H035(b) は Newey-West 補正後も 2.0 以上。本選の基準とは別で、通過しても本選には進まない。
参考値（合否に使わない）: 往復コスト0.5%の場合、買える銘柄すべてを同じ日に買った場合の差、年別。

結果（2027-01-01）: どちらも成績を計算せずに終了（試行数は増やしていない）。
     H035: 数えられる取引が(a)197件・(b)193件で、200件に届かず件数不足。定義は緩めていない。
     H036: 感応度の上位10%の差は、選んだ時点の+1.65が次の1か月で+0.071（t+0.95、残った割合4%）。保たれない。
後から分かったこと（定義は変えていない）: Yahoo の JPY=X の日足は終値が始値とほぼ同じ（差の中央値0.01%）で、日付 d の終値は
     実際には d の朝ごろの値だった（2022-12-20 の急落が 12-21 の行に出る）。「d より前の日付の終値」は決めたつもりより
     1日古い。先読みにはならない。1日新しくして測り直しても t+1.09・残った割合4%で、判断は変わらない。

使い方: python scripts/study_h035_h036.py fetch   （分割の履歴・配当調整なしの株価・為替を取る）
        python scripts/study_h035_h036.py check   （データの品質、件数、感応度が保たれるか。成績は出さない）
        python scripts/study_h035_h036.py         （全部）
"""
import copy
import logging
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal, splits
from src.engine import BENCH, Panel
from src.research import load_config
from src.universe import load_all_listed, to_ticker
from scripts.study_h021_h025 import month_end_mask
from scripts.study_h022_h024 import tval
from scripts.study_h028_h029 import nw_t
from scripts.study_h030_h033 import WIDE_COST, drop_holidays, run_k, week_end_mask

SPLIT_PATH = os.path.join(data.CACHE_DIR, "splits_all10y.parquet")   # 既存の splits.parquet とは別
RAW_PATH = os.path.join(data.CACHE_DIR, "close_nodiv.parquet")
FX_PATH = os.path.join(data.CACHE_DIR, "usdjpy.parquet")
RATIO_MIN, JUMP, AMOUNT = 1.5, 0.40, 500_000
WEEKS, WEEKS_MIN, FXN, TOP = 52, 47, 63, 0.10
GATE_T, GATE_KEEP = 2.0, 0.25
N_MIN = 200


# ---------------------------------------------------------------- 取得
class Failed(logging.Handler):
    """yfinance のエラーログから、取得に失敗した銘柄を拾う（splits.fetch は失敗を黙って飛ばすため）。"""
    def __init__(self):
        super().__init__(logging.ERROR)
        self.codes = set()

    def emit(self, rec):
        self.codes |= set(re.findall(r"'(\w+)\.T'", rec.getMessage()))


def fetch() -> None:
    import yfinance as yf
    log = Failed()
    logging.getLogger("yfinance").addHandler(log)
    codes = sorted(load_all_listed()["code"])
    if not os.path.exists(SPLIT_PATH):
        parts = []
        for i in range(0, len(codes), data.BATCH):
            b = codes[i:i + data.BATCH]
            parts.append(splits.fetch(b, period="10y"))
            time.sleep(1)
        failed = sorted(log.codes)
        log.codes = set()
        print(f"取得に失敗 {len(failed)}銘柄 → 取り直す")
        if failed:
            parts.append(splits.fetch(failed, period="10y"))
            print(f"取り直しても失敗: {sorted(log.codes)}")
        df = pd.concat([x for x in parts if len(x)], ignore_index=True).drop_duplicates()
        df.to_parquet(SPLIT_PATH, index=False)
        print(f"分割 {len(df)}件 / {df['code'].nunique()}銘柄")
    if not os.path.exists(RAW_PATH):
        sc = sorted(pd.read_parquet(SPLIT_PATH)["code"].unique())
        out = []
        for i in range(0, len(sc), data.BATCH):
            b = sc[i:i + data.BATCH]
            raw = yf.download([to_ticker(c) for c in b], period="10y", interval="1d", auto_adjust=False,
                              group_by="ticker", threads=True, progress=False)
            for c in b:
                s = raw[to_ticker(c)]["Close"].dropna()
                out.append(pd.DataFrame({"date": pd.to_datetime(s.index).tz_localize(None).normalize(),
                                         "code": c, "close": s.to_numpy()}))
            time.sleep(1)
        df = pd.concat(out, ignore_index=True)
        df.to_parquet(RAW_PATH, index=False)
        print(f"配当調整なしの終値 {df['code'].nunique()}/{len(sc)}銘柄")
    if not os.path.exists(FX_PATH):
        x = yf.download("JPY=X", period="10y", interval="1d", auto_adjust=False, progress=False)
        if isinstance(x.columns, pd.MultiIndex):
            x.columns = x.columns.get_level_values(0)
        x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
        x = x[["Open", "High", "Low", "Close"]].rename(columns=str.lower).rename_axis("date").reset_index()
        x.to_parquet(FX_PATH, index=False)
        print(f"ドル円 {len(x)}行")


# ---------------------------------------------------------------- H035
def h035_events(p: Panel, sp: pd.DataFrame, rawc: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """分割1件ごとに、E日の位置・実際の値段・条件を満たすかを並べる。sp は全期間の分割、rawc は配当調整なしの終値。"""
    raw = rawc.reindex(index=p.dates, columns=p.codes) * splits.raw_factor(p.dates, p.codes)
    liq = (p.turnover(20) >= cfg["min_turnover"]) & p.sma(200).notna()
    d1 = p.c / p.c.shift(1) - 1
    rows = []
    for code, d, r in sp[(sp["ratio"] >= RATIO_MIN) & (sp["date"] <= p.dates[-1])].itertuples(index=False):
        t = p.dates.searchsorted(pd.Timestamp(d))
        if code not in p.codes:
            rows.append({"code": code, "date": d, "ratio": r, "in_panel": False})
            continue
        j = p.codes.get_loc(code)
        prev = raw.iloc[:t, j].dropna()
        rows.append({"code": code, "date": d, "ratio": r, "in_panel": True, "t": t, "on_day": p.dates[t] == d,
                     "raw": raw.iat[t, j], "raw_prev": prev.iloc[-1] if len(prev) else np.nan, "jump": d1.iat[t, j],
                     "budget": raw.iat[t, j] * cfg["lot"] <= cfg["capital"] + 1, "liq": bool(liq.iat[t, j])})
    ev = pd.DataFrame(rows).sort_values(["date", "code"]).reset_index(drop=True)
    ev["ok"] = (ev["in_panel"] & ev["budget"].eq(True) & ev["liq"].eq(True) & (ev["jump"].abs() <= JUMP))
    ev["big"] = ev["raw_prev"] * cfg["lot"] >= AMOUNT
    return ev


def h035_signal(p: Panel, ev: pd.DataFrame) -> pd.DataFrame:
    s = np.zeros((len(p.dates), len(p.codes)), dtype=bool)
    g = ev[ev["ok"]]
    s[g["t"].astype(int), p.codes.get_indexer(g["code"])] = True
    return pd.DataFrame(s, index=p.dates, columns=p.codes)


def h035_quality(p: Panel, sp: pd.DataFrame, ev: pd.DataFrame) -> None:
    a = sp[sp["date"] <= p.dates[-1]]
    print(f"H035 分割データ: 学習期間の記録 {len(a)}件（1.5倍以上 {len(ev)}、1〜1.5倍 {((a.ratio > 1) & (a.ratio < 1.5)).sum()}、"
          f"併合 {(a.ratio < 1).sum()}） / 学習期間より後 {len(sp) - len(a)}件（値段を戻す計算だけに使う）")
    x = ev[ev["in_panel"]]
    print(f"  株価の表に無い銘柄（誤データ除去などで対象外） {(~ev['in_panel']).sum()}件 / 取引日でない日付 {(x['on_day'].eq(False)).sum()}件 / "
          f"E日の前日比±40%超 {(x['jump'].abs() > JUMP).sum()}件 / 前日比が計算できない {x['jump'].isna().sum()}件 / "
          f"同じ銘柄で60日以内の重複 {(ev.groupby('code')['date'].diff().dt.days <= 60).sum()}件")
    print(f"  倍率の内訳 {ev['ratio'].round(2).value_counts().head(10).to_dict()}")
    # 権利落ち日は、基準日（月末が多い）の1営業日前（2019-07-16より前は2営業日前）になるはず
    d = pd.Series(np.arange(len(p.dates)), index=p.dates)
    last = d.groupby(p.dates.to_period("M")).max()
    k = [int(last[p.dates[int(t)].to_period("M")] - t) for t in x["t"]]
    new = x["date"].ge("2019-07-16").to_numpy()
    k = pd.Series(k)
    print(f"  E日が月の最終営業日の何営業日前か: 2019-07-16より前 {k[~new].value_counts().head(4).to_dict()}（2が制度どおり） / "
          f"以後 {k[new].value_counts().head(4).to_dict()}（1が制度どおり）")


# ---------------------------------------------------------------- H036
def fx_known(p: Panel, fx: pd.Series) -> np.ndarray:
    """各営業日 d に対し、d より前の日付の最後のドル円。"""
    pos = fx.index.searchsorted(p.dates, side="left") - 1
    return np.where(pos >= 0, fx.to_numpy()[np.maximum(pos, 0)], np.nan)


def weekly(p: Panel, fx: pd.Series):
    """週の最終営業日の位置 w と、w[k-1]→w[k] の騰落（銘柄・1306・ドル円）。"""
    w = np.flatnonzero(week_end_mask(p))
    c = p.c.ffill(limit=4).to_numpy(dtype="float64")[w]
    f = fx_known(p, fx)[w]
    R = np.full_like(c, np.nan)
    R[1:] = c[1:] / c[:-1] - 1
    F = np.full(len(w), np.nan)
    F[1:] = f[1:] / f[:-1] - 1
    return w, R, R[:, p.codes.get_loc(BENCH)], F


def betas(p: Panel, fx: pd.Series) -> dict:
    """月末 t ごとの感応度（t までに終わった52週だけ）。"""
    w, R, M, F = weekly(p, fx)
    out = {}
    for t in np.flatnonzero(month_end_mask(p)):
        k = int(np.searchsorted(w, t, side="right"))          # w[:k] は t 以前
        if k < WEEKS + 1:
            continue
        sl = slice(k - WEEKS, k)
        X = np.column_stack([np.ones(WEEKS), M[sl], F[sl]])
        if not np.isfinite(X).all():
            continue
        y = R[sl]
        ok = np.isfinite(y)
        use = ok.sum(axis=0) >= WEEKS_MIN
        W = ok[:, use].astype(float)
        A = np.einsum("ti,tj,tn->nij", X, X, W)
        b = np.einsum("ti,tn->ni", X, np.where(ok, y, 0.0)[:, use])
        s = pd.Series(np.nan, index=p.codes)
        s[use] = np.linalg.solve(A, b[:, :, None])[:, 2, 0]
        out[t] = s
    return out


def h036_signals(p: Panel, base: pd.DataFrame, fx: pd.Series, be: dict) -> dict:
    f = fx_known(p, fx)
    r63 = p.ret(FXN)
    out = {k: pd.DataFrame(False, index=p.dates, columns=p.codes) for k in ("a", "b")}
    for t, s in be.items():
        ok = base.iloc[t]
        g = (s * (f[t] / f[t - FXN] - 1)).where(ok)
        a = g.rank(pct=True) > 1 - TOP
        rel = (r63.iloc[t] - r63[BENCH].iloc[t]).where(ok)
        out["a"].iloc[t] = a.to_numpy()
        out["b"].iloc[t] = (a & (rel < rel.median())).to_numpy()
    return out


def ols_fx(y: np.ndarray, m: np.ndarray, f: np.ndarray):
    """切片・1306・ドル円の回帰で、ドル円の係数とt値（不均一分散に強い White の標準誤差）"""
    X = np.column_stack([np.ones(len(y)), m, f])
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    e = y - X @ b
    V = inv @ (X.T * e ** 2) @ X @ inv * len(y) / (len(y) - 3)
    return b[2], b[2] / np.sqrt(V[2, 2])


def h036_gate(p: Panel, base: pd.DataFrame, fx: pd.Series, be: dict) -> bool:
    w, R, M, F = weekly(p, fx)
    ts = np.array(sorted(be))
    form = {"上位": [], "下位": []}
    y = {"上位": [], "下位": []}
    idx, stay, rho = [], [], []
    grp = {}
    for i, t in enumerate(ts):
        g = be[t].where(base.iloc[t]).dropna()
        q = g.rank(pct=True)
        grp[t] = {"上位": g.index[q > 1 - TOP], "下位": g.index[q <= TOP], "全体": g.index}
        for n in form:
            form[n].append(g[grp[t][n]].mean() - g.mean())
        if i and len(grp[ts[i - 1]]["上位"]):
            old = grp[ts[i - 1]]["上位"].intersection(g.index)
            stay.append((q[old] > 1 - TOP).mean())
        if i >= 12:
            both = pd.concat([be[ts[i - 12]].where(base.iloc[ts[i - 12]]), g], axis=1).dropna()
            rho.append(both.rank().corr().iloc[0, 1])
    for k in range(len(w)):                                   # 週 k は、週の終わりより前の最後の月末の組で測る
        j = int(np.searchsorted(ts, w[k], side="left")) - 1
        if j < 0:
            continue
        g = grp[ts[j]]
        r = pd.Series(R[k], index=p.codes)
        for n in y:
            y[n].append(r[g[n]].mean() - r[g["全体"]].mean())
        idx.append(k)
    res = {}
    for n in y:
        b, t = ols_fx(np.array(y[n]), M[idx], F[idx])
        res[n] = (b, t, float(np.mean(form[n])))
        print(f"  感応度の{n}10%（全体との差）: 選んだ時点 {res[n][2]:+.2f} → 計算に使っていない次の1か月 {b:+.3f} (t{t:+.2f}) 残った割合 {b / res[n][2]:.0%}")
    b, t, f0 = res["上位"]
    ok = bool(b > 0 and t >= GATE_T and b / f0 >= GATE_KEEP)
    print(f"  {len(ts)}か月・{len(idx)}週 / 参考: 翌月も上位10%に残る割合 {np.mean(stay):.0%}（計算期間の大半が同じなので高くて当然） "
          f"/ 12か月後の感応度との順位相関 平均{np.mean(rho):+.2f}")
    print(f"  判断: {'保たれる → 成績を計算する' if ok else '保たれない → 成績を計算せず打ち切る'}（基準 t>=2.0 かつ 残った割合>=25%）")
    return ok


def fx_quality(fx: pd.DataFrame, p: Panel) -> None:
    s = fx.set_index("date")["close"]
    bd = pd.bdate_range(s.index[0], s.index[-1])
    miss = bd.difference(s.index)
    r = s.pct_change()
    bad = ((fx["high"] < fx[["open", "close"]].max(axis=1) - 0.01) | (fx["low"] > fx[["open", "close"]].min(axis=1) + 0.01)).sum()
    print(f"H036 ドル円: {s.index[0]:%Y-%m-%d}〜{s.index[-1]:%Y-%m-%d} {len(s)}行 値{s.min():.2f}〜{s.max():.2f} 欠損{s.isna().sum()} "
          f"重複{s.index.duplicated().sum()} 平日の欠け{len(miss)}日 {[d.strftime('%Y-%m-%d') for d in miss[:12]]} "
          f"土日{(s.index.dayofweek >= 5).sum()} 高安の矛盾{bad}行 前日と同値{(r == 0).sum()}日")
    print(f"  1日の騰落の大きい日: {', '.join(f'{d:%Y-%m-%d}{r[d]:+.1%}' for d in r.abs().nlargest(6).index)} / "
          f"最長の空き {s.index.to_series().diff().dt.days.max():.0f}日")
    print(f"  年末の終値 {', '.join(f'{y}:{v:.1f}' for y, v in s.groupby(s.index.year).last().items())}")
    f = fx_known(p, s)
    print(f"  営業日に対して使う値の古さ: 最大{max((d - s.index[s.index.searchsorted(d) - 1]).days for d in p.dates[5:])}日 / 値なし{np.isnan(f).sum()}日")


# ---------------------------------------------------------------- 検算と集計
def shock(p: Panel, t: int, rng) -> Panel:
    q = copy.copy(p)
    q._cache = {}
    for a in ("o", "h", "l", "c", "v"):
        w = getattr(p, a).copy()
        w.iloc[t + 1:] = (w.iloc[t + 1:] * rng.uniform(0.5, 2.0, (len(w) - t - 1, w.shape[1]))).astype(w.dtypes.iloc[0])
        setattr(q, a, w)
    return q


def check_h035(p, sp, rawc, cfg, sig) -> None:
    """(1) t より後の株価を壊す (2) 全銘柄に将来の架空の3分割を足す。t までのシグナルが変わらないこと。"""
    rng = np.random.default_rng(0)
    t = int(np.flatnonzero(sig.any(axis=1).to_numpy())[sig.any(axis=1).sum() // 2])
    q = shock(p, t, rng)
    rc = rawc.copy()
    m = rc.index > p.dates[t]
    rc.loc[m] = rc.loc[m] * rng.uniform(0.5, 2.0, (m.sum(), rc.shape[1]))
    s1 = h035_signal(q, h035_events(q, sp, rc, cfg))
    a = s1.iloc[:t + 1].equals(sig.iloc[:t + 1])
    print(f"検算1 H035 {p.dates[t]:%Y-%m-%d} より後の株価を壊す: それまでのシグナル{int(sig.iloc[:t + 1].to_numpy().sum())}件は"
          f"{'同じ' if a else '変わった'} / 後は{'変わった（壊し方は有効）' if not s1.iloc[t + 1:].equals(sig.iloc[t + 1:]) else '変わらない'}")
    keep = splits.load
    fake = pd.concat([sp, pd.DataFrame({"code": p.codes, "date": pd.Timestamp("2026-06-29"), "ratio": 3.0})], ignore_index=True)
    try:
        splits.load = lambda: fake
        q = copy.copy(p)
        q._cache = {}
        for k in ("o", "h", "l", "c"):
            setattr(q, k, (getattr(p, k) / 3).astype("float32"))
        q.v = p.v * 3
        s2 = h035_signal(q, h035_events(q, sp, rawc / 3, cfg))
    finally:
        splits.load = keep
    b = s2.equals(sig)
    print(f"検算1 H035 学習期間の後に架空の3分割を足す: シグナルは{'同じ（将来の分割に左右されない）' if b else f'変わった（{int((s2 != sig).to_numpy().sum())}件）'}")
    if not (a and b):
        raise SystemExit("先読みがある")


def check_h036(p, cfg, fx, be, s36) -> None:
    rng = np.random.default_rng(1)
    for t in (sorted(be)[len(be) // 3], sorted(be)[-2]):
        q = shock(p, t, rng)
        f = fx.copy()
        m = f.index >= p.dates[t]                             # 判定日当日のドル円も壊す
        f[m] = f[m] * rng.uniform(0.8, 1.25, m.sum())
        qb = q.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
        n = h036_signals(q, qb, f, betas(q, f))
        same = all(n[k].iloc[:t + 1].equals(s36[k].iloc[:t + 1]) for k in s36)
        moved = not n["a"].iloc[t + 1:].equals(s36["a"].iloc[t + 1:])
        print(f"検算1 H036 {p.dates[t]:%Y-%m-%d} より後の株価と、当日以後のドル円を壊す: それまでのシグナルは{'同じ（先読み無し）' if same else '変わった'}"
              f" / 後は{'変わった（壊し方は有効）' if moved else '変わらない'}")
        if not same:
            raise SystemExit("先読みがある")


def by_hand(px, name, t, hold, cost, cond) -> None:
    s = t.sort_values(["signal_date", "code"]).reset_index(drop=True)
    b = px[px["code"] == BENCH].set_index("date")["open"]
    for k in (len(s) // 5, len(s) // 2, len(s) - 1):
        w = s.loc[k]
        x = px[px["code"] == w["code"]].sort_values("date").reset_index(drop=True)
        i = x.index[x["date"] == w["signal_date"]][0]
        en, ex = x.loc[i + 1], x.loc[i + 1 + hold]
        ret = float(ex["open"]) / float(en["open"]) - 1 - 2 * cost
        dif = ret - (float(b[ex["date"]]) / float(b[en["date"]]) - 1)
        ok = abs(ret - w["ret"]) < 1e-5 and abs(dif - w["excess"]) < 1e-5
        txt, c = cond(w, x, i)
        print(f"検算2 {name[:7]} {w['signal_date']:%Y-%m-%d} {w['code']}: {txt} | {en['date']:%m-%d}買{en['open']:.1f}→{ex['date']:%m-%d}売{ex['open']:.1f} "
              f"損益{ret:+.2%}/{w['ret']:+.2%} 差{dif:+.2%}/{w['excess']:+.2%} {'一致' if ok and c else '不一致（要確認）'}")


def fwd(p: Panel, hold: int) -> np.ndarray:
    o = p.o.where(p.o > 0).to_numpy(dtype="float64")
    f = np.full_like(o, np.nan)
    f[: len(o) - hold - 1] = o[hold + 1:] / o[1: len(o) - hold] - 1
    return f


def evaluate(p, base, sec, name, sig, hold, k, cost, nw_lag, need_nw) -> tuple:
    t = run_k(p, sig, hold, cost, k)
    n_sig = int(sig.to_numpy().sum())
    fits = int(sig.iloc[: len(p.dates) - hold - 1].to_numpy().sum())
    mon = t["signal_date"].dt.to_period("M")
    by = t.groupby(mon)["excess"].mean()
    # 参考: 同じ日・同じ期間の、買える銘柄すべて／同じ業種の買える銘柄の平均（コストは同じだけ引く）
    F = fwd(p, hold)
    B = base.to_numpy()
    sv = sec.to_numpy()
    allr, secr = {}, {}
    for d in np.unique(t["i"]):
        f = np.where(B[d], F[d], np.nan)
        allr[d] = np.nanmean(f) - 2 * cost
        g = pd.Series(f).groupby(sv).agg(["mean", "count"])
        secr[d] = g["mean"].where(g["count"] >= 3) - 2 * cost
    t["vs_all"] = t["ret"] - t["i"].map(allr)
    t["vs_sec"] = t["ret"] - [secr[i].get(sec.get(c), np.nan) for i, c in zip(t["i"], t["code"])]
    va, vs = t.groupby(mon)["vs_all"].mean(), t.groupby(mon)["vs_sec"].mean().dropna()
    ex = WIDE_COST - 2 * cost
    x = t[t["signal_date"].dt.year != 2022]
    bx = x.groupby(x["signal_date"].dt.to_period("M"))["excess"].mean()
    r = {"案": name, "signals": n_sig, "countable": fits, "n": len(t), "months": len(by), "win_rate": (t["ret"] > 0).mean(),
         "avg_ret": t["ret"].mean(), "median_ret": t["ret"].median(), "avg_excess": t["excess"].mean(), "avg_excess_month": by.mean(),
         "t_month": tval(by), "nw_lag": nw_lag, "t_nw": nw_t(by, nw_lag), "t_nw_long": nw_t(by, 2 * nw_lag),
         "excess_cost05": t["excess"].mean() - ex, "t_cost05": tval(by - ex),
         "vs_all": t["vs_all"].mean(), "t_vs_all": tval(va), "vs_sector": t["vs_sec"].mean(), "t_vs_sector": tval(vs),
         "ex2022_n": len(x), "ex2022_excess": x["excess"].mean(), "ex2022_t": tval(bx),
         "ex2022_vs_sector": x["vs_sec"].mean(),
         "yearly": " ".join(f"{y}:{v:+.2%}({c})" for y, v, c in
                            t.groupby(t["signal_date"].dt.year)["excess"].agg(["mean", "size"]).itertuples())}
    ok = r["n"] >= N_MIN and r["avg_excess"] > 0 and r["t_month"] >= 2.0 and (not need_nw or r["t_nw"] >= 2.0)
    r["予選"] = ("通過" if ok else "落選") if "比較用" not in name else f"対象外（比較用。基準は{'満たす' if ok else '満たさない'}）"
    print(f"  {name}: シグナル{n_sig}（期間内に売れる{fits}） 取引{r['n']}件({r['months']}か月) 勝率{r['win_rate']:.1%} 平均{r['avg_ret']:+.2%} "
          f"中央値{r['median_ret']:+.2%} 市場との差{r['avg_excess']:+.2%}(月平均{r['avg_excess_month']:+.2%}) t{r['t_month']:+.2f} "
          f"NW(ラグ{nw_lag}){r['t_nw']:+.2f} → {r['予選']}\n"
          f"      参考: NW(ラグ{2 * nw_lag}){r['t_nw_long']:+.2f} 往復0.5%なら{r['excess_cost05']:+.2%}(t{r['t_cost05']:+.2f}) "
          f"買える銘柄の平均との差{r['vs_all']:+.2%}(t{r['t_vs_all']:+.2f}) 同業種平均との差{r['vs_sector']:+.2%}(t{r['t_vs_sector']:+.2f}) "
          f"2022年を除く{r['ex2022_n']}件{r['ex2022_excess']:+.2%}(t{r['ex2022_t']:+.2f}) 同業種差{r['ex2022_vs_sector']:+.2%}\n"
          f"      年別 {r['yearly']}", flush=True)
    return r, t


def main(mode: str) -> None:
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = drop_holidays(px[px["date"] <= end])                 # 検証期間は読み込み直後に捨てる
    p = Panel(px)
    base = p.tradable(max_price=cfg["capital"] / cfg["lot"], min_turnover=cfg["min_turnover"])
    rb = p.c[BENCH].pct_change()
    print(f"学習期間のデータ {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} {len(p.dates)}日 {len(p.codes)}銘柄 / 1306の1日騰落 {rb.min():+.1%}〜{rb.max():+.1%}")
    if rb.abs().max() > 0.15:
        raise SystemExit("1306 の騰落が1日15%を超えている。中止する")
    sec = load_all_listed().set_index("code")["sector"].reindex(p.codes)
    sec = sec.where(sec != "-")

    # --- H035 件数
    splits.PATH = SPLIT_PATH                                  # raw_factor に研究用の履歴を読ませる（既存ファイルは触らない）
    sp = splits.load()
    rc = pd.read_parquet(RAW_PATH)
    rawc = rc[rc["date"] <= end].pivot(index="date", columns="code", values="close")
    ev = h035_events(p, sp, rawc, cfg)
    h035_quality(p, sp, ev)
    s35 = h035_signal(p, ev)
    g = ev[ev["ok"]]
    n20, n60 = (int((g["t"] + 1 + h < len(p.dates)).sum()) for h in (20, 60))
    x = ev[ev["in_panel"]]
    print(f"  件数: 1.5倍以上 {len(ev)} → 株価の表にある {len(x)} → 売買代金・上場後日数 {int(x['liq'].sum())} → 予算内 {int((x['liq'].eq(True) & x['budget'].eq(True)).sum())} "
          f"→ 前日比の異常を除く {len(g)} / 期間内に売れる 20日{n20}・60日{n60} / 分割前50万円以上 {int(g['big'].sum())}・未満 {int((~g['big']).sum())} "
          f"/ 分割前の値段が不明 {int(g['raw_prev'].isna().sum())}")
    pm = g.groupby(g["date"].dt.to_period("M")).size()
    print(f"  月ごと（{len(pm)}か月）: {' '.join(f'{m}:{v}' for m, v in pm.items())}")
    print(f"  2018年10月（売買単位100株に統一）より前 {int((g['date'] < '2018-10-01').sum())}件")
    cap = np.array([bool(ok) and bool(base.iat[int(t), p.codes.get_loc(c)]) for c, t, ok in zip(ev["code"], ev["t"].fillna(0), ev["in_panel"])])
    print(f"  参考: p.tradable の株価上限（調整後の株価）をそのまま使っていたら: 実際は予算を超えるのに買えたことになる "
          f"{int((cap & ~ev['ok'].to_numpy(dtype=bool)).sum())}件 / 逆に漏れる {int((~cap & ev['ok'].to_numpy(dtype=bool)).sum())}件")
    check_h035(p, sp, rawc, cfg, s35)
    do_a, do_b = n20 >= N_MIN, n60 >= N_MIN
    if not do_a:
        print("  → (a)が200件未満。H035は件数不足で、成績を計算しない")

    # --- H036 品質と感応度
    fxd = pd.read_parquet(FX_PATH)
    fxd = fxd[fxd["date"] <= end].sort_values("date").reset_index(drop=True)
    fx_quality(fxd, p)
    fx = fxd.set_index("date")["close"].dropna()
    be = betas(p, fx)
    s36 = h036_signals(p, base, fx, be)
    check_h036(p, cfg, fx, be, s36)
    gate = h036_gate(p, base, fx, be)
    print(f"  H036 シグナル (a){int(s36['a'].to_numpy().sum())} (b){int(s36['b'].to_numpy().sum())} / {len(be)}か月")
    if mode == "check":
        return

    # --- 成績
    keys, rows = [], []
    if do_a:
        big = h035_signal(p, ev[ev["big"]])
        def cond35(w, x, i):
            e = sp[(sp["code"] == w["code"]) & (sp["date"] <= w["signal_date"])].sort_values("date", ascending=False)["ratio"]
            later = sp[(sp["code"] == w["code"]) & (sp["date"] > w["signal_date"])]["ratio"].prod()
            z = rc[(rc["code"] == w["code"])].set_index("date")["close"]
            a = z[w["signal_date"]] * later * 100
            b = z[x.loc[i - 1, "date"]] * later * float(e.iloc[0]) * 100
            return f"1→{e.iloc[0]:g}株 100株の金額 {b:,.0f}円→{a:,.0f}円 その後の分割{later:g}倍", a <= cfg["capital"] + 1
        plans = [("H035(a) 分割の翌日に買う・20日", s35, 20, 1, False, {"group": "all"})]
        if do_b:
            plans.append(("H035(b) 同・60日", s35, 60, 3, True, {"group": "all"}))
        else:
            print("  → (b)は200件未満。件数不足で成績を計算しない")
        plans += [("H035(比較用1) 分割前50万円以上・20日", big, 20, 1, False, {"group": "big"}),
                  ("H035(比較用2) 分割前50万円未満・20日", s35 & ~big, 20, 1, False, {"group": "small"})]
        for name, sig, hold, lag, nw, q in plans:
            r, t = evaluate(p, base, sec, name, sig, hold, 1, cost, lag, nw)
            rows.append(r)
            keys.append(journal.key("split_after", {"ratio_min": RATIO_MIN, "hold": hold, **q}))
            if r["n"] != r["countable"]:
                print(f"      注意: 数えられるはずの{r['countable']}件と取引{r['n']}件が違う（売買の無い日があって売りがずれた、または買えなかった分）")
            if "比較用" not in name:
                by_hand(px, name, t, hold, cost, cond35)
    if gate:
        wk = pd.Series(p.dates.to_period("W-SUN"), index=p.dates)

        def cond36(w, x, i):
            d = w["signal_date"]
            ends = pd.DatetimeIndex([g.index[-1] for _, g in wk[wk.index <= d + pd.Timedelta(days=7)].groupby(wk) if g.index[-1] <= d])[-53:]
            y = x.set_index("date")["close"].astype("float64").reindex(ends).pct_change()
            m = px[px["code"] == BENCH].set_index("date")["close"].astype("float64").reindex(ends).pct_change()
            f = pd.Series([fx[fx.index < e].iloc[-1] for e in ends], index=ends).pct_change()
            z = pd.concat([y, m, f], axis=1).dropna().to_numpy()
            b = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z[:, 1:]]), z[:, 0], rcond=None)[0][2]
            k = list(p.dates).index(d)
            mv = fx[fx.index < d].iloc[-1] / fx[fx.index < p.dates[k - FXN]].iloc[-1] - 1
            got = be[k][w["code"]]
            return f"{len(z)}週 感応度{b:+.3f}/{got:+.3f} ドル円63日{mv:+.1%} 点数{b * mv:+.3f}", abs(b - got) < 1e-3
        for name, k in (("H036(a) 感応度×ドル円の上位10%・20日", "a"), ("H036(b) 同・まだ上がっていない銘柄・20日", "b")):
            r, t = evaluate(p, base, sec, name, s36[k], 20, 2, cost, 1, False)
            rows.append(r)
            keys.append(journal.key("fx_lag", {"weeks": WEEKS, "fx_n": FXN, "top": TOP, "hold": 20, "lagging": k == "b"}))
            top = sec.reindex(t["code"]).value_counts(normalize=True).head(5)
            print(f"      業種の内訳 {' '.join(f'{a}{v:.0%}' for a, v in top.items())}")
            by_hand(px, name, t, 20, cost, cond36)
    if not keys:
        return
    j = journal.load()                                        # ほかの作業の書き込みを消さないよう、直前に読む
    before = journal.trials(j)
    new = journal.register(j, keys)
    journal.save(j)
    out = os.path.join(data.CACHE_DIR, "..", "research", "h035_h036_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"新たに数えた試行 {new}件 / 試行数 {before}→{journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "all"
    fetch() if m == "fetch" else main(m)
