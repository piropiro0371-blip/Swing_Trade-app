"""
研究リスト H026 の予選（2027-01-02 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
日本・米国の株価は読み込み直後に in_sample_end までで切り捨てる（売りが学習期間の後にかかる取引は数えない）。
分割の履歴だけは学習期間より後の分も使う。今の株価から「その日の実際の値段」へ戻す計算に要るため（成績は見ない）。
以下の定義・合格ラインは、件数も成績も見る前に決めた。

H026 日米業種リードラグ（米国市場は日本の取引時間の後に閉まる。日本の投資家が前夜の米国の業種の動きを
     寄り付きだけで織り込みきれず、日中から数日かけて追いつくなら、寄り付きで買って遅れの分を取れる、という考え）:
  合図: 米国の営業日 u の業種ETF10本（XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE）の騰落（終値どうし）から SPY の騰落を引き、
        10業種中の上位2つ、かつ +1.0% 以上
  買い: u の引けより後に来る最初の日本の営業日 D の寄り付き。合図の業種に対応する東証業種の、買える銘柄すべて
  (a) D の引けで売る   (b) D の5営業日後の寄り付きで売る   損切りなし、往復コスト 2×cost_per_side（0.2%）
  (比較用 a・b) 下位2つかつ -1.0% 以下の業種を同じ形で買う。採用候補ではないが試行数に数える
  成績を見る設定は合計4通り。結果を見て案を足したり直したりしない。

合格ライン: 1) 取引200件以上  2) コスト差引後の市場平均（1306、同じ時間帯）との差の平均がプラス
     3) 買う日ごとに平均した差の時系列のt値 2.0 以上。(b) は保有が重なるので Newey-West（ラグ4）のt値で判定する
     通過しても本選には進まない。

実装で補った点（成績を計算する前に決めた）:
  1) 日付の対応: D の合図は「D より前の日付で最後の米国営業日 u」。u の引け（ニューヨーク16時）は日本時間の翌朝5〜6時なので、
     日付が D より前なら D の9時より前に確定している。u が前の日本の営業日より前の日付（米国だけが休み）なら、
     その合図は前の営業日に使い終わっているので D には合図なし。日本の休場が挟まるときは最後の米国1営業日だけを使う
  2) 米国の騰落は配当込み（調整後の終値）。権利落ちの見かけの下げを合図にしないため
  3) 買える銘柄: D の前の営業日の終値時点で p.tradable と同じ条件（売買代金20日中央値・200日平均が計算できる）。株価の上限だけ、
     当時の実際の値段（配当調整なしの終値 × その日より後の分割の倍率）×100株 <= 資金 で判定する
  4) D に始値が無い・出来高0（売買が成立していない）銘柄は、買えないので取引に数えない（件数は報告する）
  5) (b) で売る日に始値が無い銘柄は、次に始値の付いた日に売る。1306 も同じ日まで測る
  6) (b) では同じ銘柄が別の日に続けて選ばれても全件を独立の取引として数える（重なりは Newey-West で補正）。
     ラグ4は「合図のある日」で4つ分。合図の無い日が挟まるので、暦の上の重なり（4営業日）は必ず覆える
  7) 対応表（SECTOR_MAP）は事業内容だけで決めた。総合的で1つに決めにくい6業種（繊維製品・金属製品・精密機器・その他製品・
     卸売業・サービス業）は除く。33業種区分は現在のものを過去にも使う

診断（案の選び直しには使わない）: 前日終値→寄り付きの差、コスト差引前の差、年別、往復コスト0.5%の場合、
     対応表にある買える銘柄すべてを同じ日に買った場合との差（業種選びの効果）、上位−下位の差。

結果（2027-01-02、1回だけ実行。定義は変えていない）: 2案とも落選。
     (a) 40,819件・678日 勝率46.8% 平均-0.07% 市場平均との差-0.09% t-3.76
     (b) 40,796件・676日 勝率51.1% 平均+0.28% 市場平均との差-0.20% t-1.37（Newey-West）
     遅れて追いつく動き自体は日中にあるが（コスト前+0.08%、t+2.38）、往復コスト0.2%に届かない。
     市場平均を上回る分の約8割（+0.31%）は前日終値→寄り付きの窓で付き、寄り付きで買う形では取れない。

使い方: python scripts/study_h026.py fetch   （米国ETF、配当調整なしの終値と分割の履歴を取る）
        python scripts/study_h026.py check   （データの品質・日付の対応・件数・先読みの検算。成績は出さない）
        python scripts/study_h026.py         （全部。docs/data には何も書かない）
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
from scripts.study_h022_h024 import tval
from scripts.study_h028_h029 import nw_t
from scripts.study_h030_h033 import WIDE_COST, drop_holidays

ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE"]
SPY = "SPY"
TOP, THR, HOLD, NW_LAG, N_MIN, T_MIN = 2, 0.01, 5, 4, 200, 2.0
US_PATH = os.path.join(data.CACHE_DIR, "us_sector_etf.parquet")
RAW_PATH = os.path.join(data.CACHE_DIR, "close_nodiv_all10y.parquet")
SPLIT_PATH = os.path.join(data.CACHE_DIR, "splits_h026_all10y.parquet")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research")

SECTOR_MAP = {
    "水産・農林業": "XLP", "食料品": "XLP",                       # 生活必需品
    "鉱業": "XLE", "石油・石炭製品": "XLE",                       # エネルギー（鉱業は石油・ガス開発が中心）
    "化学": "XLB", "パルプ・紙": "XLB", "ガラス・土石製品": "XLB", "鉄鋼": "XLB", "非鉄金属": "XLB",   # 素材
    "医薬品": "XLV",                                              # ヘルスケア
    "機械": "XLI", "建設業": "XLI", "陸運業": "XLI", "海運業": "XLI", "空運業": "XLI", "倉庫・運輸関連業": "XLI",  # 資本財・運輸
    "電気機器": "XLK", "情報・通信業": "XLK",                     # テクノロジー（情報・通信はソフト・ITサービスが大半）
    "輸送用機器": "XLY", "ゴム製品": "XLY", "小売業": "XLY",      # 一般消費財（自動車・タイヤ・小売）
    "電気・ガス業": "XLU",                                        # 公益
    "銀行業": "XLF", "証券、商品先物取引業": "XLF", "保険業": "XLF", "その他金融業": "XLF",   # 金融
    "不動産業": "XLRE",                                           # 不動産
}
EXCLUDED = ["繊維製品", "金属製品", "精密機器", "その他製品", "卸売業", "サービス業"]


# ---------------------------------------------------------------- 取得
def fetch() -> None:
    import yfinance as yf
    end = pd.Timestamp(load_config()["in_sample_end"])
    if not os.path.exists(US_PATH):
        x = yf.download(ETFS + [SPY], start="2016-06-01", end=end + pd.Timedelta(days=1), interval="1d",
                        auto_adjust=True, progress=False)["Close"]
        x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
        x.to_parquet(US_PATH)
        print(f"米国ETF {x.shape}")
    if not (os.path.exists(RAW_PATH) and os.path.exists(SPLIT_PATH)):
        todo = sorted(load_all_listed()["code"])
        raws, sps = [], []
        for attempt in range(2):                              # 取れなかった銘柄は1回だけ取り直す
            miss = []
            for i in range(0, len(todo), data.BATCH):
                b = todo[i:i + data.BATCH]
                raw = yf.download([to_ticker(c) for c in b], period="10y", interval="1d", auto_adjust=False,
                                  actions=True, group_by="ticker", threads=True, progress=False)
                for c in b:
                    s = raw[to_ticker(c)] if to_ticker(c) in raw.columns.get_level_values(0) else None
                    if s is None or s["Close"].notna().sum() == 0:
                        miss.append(c)
                        continue
                    dt = pd.to_datetime(s.index).tz_localize(None).normalize()
                    k = s["Close"].notna().to_numpy() & (dt <= end)          # 終値は学習期間だけ保存
                    raws.append(pd.DataFrame({"date": dt[k], "code": c, "close": s["Close"].to_numpy()[k]}))
                    r = s["Stock Splits"].fillna(0).to_numpy()
                    sps.append(pd.DataFrame({"date": dt[r > 0], "code": c, "ratio": r[r > 0]}))
                print(f"  {attempt + 1}回目 {min(i + data.BATCH, len(todo))}/{len(todo)}", flush=True)
                time.sleep(1)
            todo = miss
            if not todo:
                break
        print(f"取れなかった銘柄 {len(todo)}: {todo[:20]}")
        pd.concat(raws, ignore_index=True).to_parquet(RAW_PATH, index=False)
        sp = pd.concat(sps, ignore_index=True)
        sp.to_parquet(SPLIT_PATH, index=False)
        print(f"配当調整なしの終値 {len(raws)}銘柄 / 分割 {len(sp)}件")


# ---------------------------------------------------------------- 合図
def actual_price(p: Panel, rawc: pd.DataFrame, sp: pd.DataFrame) -> pd.DataFrame:
    """その日に実際に付いていた終値 = 配当調整なしの終値 × その日より後の分割の倍率"""
    f = np.ones((len(p.dates), len(p.codes)))
    for d, c, r in sp[["date", "code", "ratio"]].itertuples(index=False):
        if c in p.codes:
            f[: p.dates.searchsorted(d), p.codes.get_loc(c)] *= r
    return rawc.reindex(index=p.dates, columns=p.codes) * f


def buyable(p: Panel, raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """行 D に「D の前の営業日の終値時点で買える銘柄か」を置いた表"""
    ok = (raw * cfg["lot"] <= cfg["capital"] + 1) & p.c.notna() & (p.turnover(20) >= cfg["min_turnover"]) & p.sma(200).notna()
    ok[BENCH] = False
    return ok.shift(1, fill_value=False).astype(bool)


def us_day(p: Panel, us: pd.DataFrame) -> np.ndarray:
    """日本の営業日 D ごとに、合図に使う米国営業日の位置。使えるものが無ければ -1"""
    k = us.index.searchsorted(p.dates, side="left") - 1       # D より前の日付で最後の米国営業日
    out = np.full(len(p.dates), -1)
    for i in range(1, len(p.dates)):
        if k[i] >= 1 and us.index[k[i]] >= p.dates[i - 1]:    # 前の日本の営業日の引けより後に閉まったもの
            out[i] = k[i]
    return out


def signals(p: Panel, base: pd.DataFrame, us: pd.DataFrame, etf: pd.Series) -> tuple:
    """買う日 D の行に True を置いた表（上位・下位）と、D ごとの選ばれた業種"""
    r = us / us.shift(1) - 1
    rel = r[ETFS].sub(r[SPY], axis=0)
    rk = rel.rank(axis=1, ascending=False)
    up = (rk <= TOP) & (rel >= THR)
    dn = (rk > len(ETFS) - TOP) & (rel <= -THR)
    k = us_day(p, us)
    E = etf.to_numpy()
    B = base.to_numpy()
    out = {}
    for name, w in (("top", up), ("bottom", dn)):
        s = np.zeros(B.shape, dtype=bool)
        for i in np.flatnonzero(k >= 0):
            if rel.iloc[k[i]].notna().all():
                ch = [e for e in ETFS if w.iat[k[i], w.columns.get_loc(e)]]
                if ch:
                    s[i] = B[i] & np.isin(E, ch)
        out[name] = s
    days = np.zeros(B.shape, dtype=bool)
    days[k >= 0] = B[k >= 0] & pd.notna(E)
    out["all"] = days
    return out, k, up, dn


# ---------------------------------------------------------------- 取引
def trades(p: Panel, sig: np.ndarray, hold: int, cost: float) -> tuple:
    """hold=0 は D の引けで、hold>0 は hold 営業日後の寄り付きで売る。"""
    o = p.o.where(p.o > 0).to_numpy(dtype="float64")
    c, v = p.c.to_numpy(dtype="float64"), p.v.to_numpy()
    pc = p.c.ffill(limit=5).shift(1).to_numpy(dtype="float64")
    b = p.codes.get_loc(BENCH)
    n = len(o)
    i, j = np.nonzero(sig)
    can = np.isfinite(o[i, j]) & (v[i, j] > 0)
    nofill = int((~can).sum())
    i, j = i[can], j[can]
    late = over = 0
    if hold == 0:
        x = i
        out, mout = c[i, j], c[i, b]
    else:
        nx = pd.DataFrame(np.where(np.isfinite(o), np.arange(n)[:, None], np.nan)).bfill().to_numpy()   # 次に始値のある日
        inside = i + hold < n
        x = np.full(len(i), np.nan)
        x[inside] = nx[i[inside] + hold, j[inside]]
        keep = np.isfinite(x)
        over = int((~keep).sum())
        i, j, x = i[keep], j[keep], x[keep].astype(int)
        late = int((x > i + hold).sum())
        out, mout = o[x, j], o[x, b]
    t = pd.DataFrame({"date": p.dates[i], "exit": p.dates[x], "code": p.codes[j], "open": o[i, j],
                      "gross": out / o[i, j] - 1, "mkt": mout / o[i, b] - 1,
                      "gap": o[i, j] / pc[i, j] - 1, "gap_mkt": o[i, b] / pc[i, b] - 1})
    t["ret"] = t["gross"] - 2 * cost
    t["excess"] = t["ret"] - t["mkt"]
    t["gap_ex"] = t["gap"] - t["gap_mkt"]
    return t, {"買えず": nofill, "期間外": over, "遅れて売り": late}


# ---------------------------------------------------------------- 検算
def check_dates(p: Panel, us: pd.DataFrame, k: np.ndarray) -> None:
    """時差を時刻で確かめる: 前の営業日の15時 < 米国の引け < D の9時（日本時間）"""
    i = np.flatnonzero(k >= 0)
    close = (us.index[k[i]] + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("Asia/Tokyo")
    a = close < (p.dates[i] + pd.Timedelta(hours=9)).tz_localize("Asia/Tokyo")
    b = close > (p.dates[i - 1] + pd.Timedelta(hours=15)).tz_localize("Asia/Tokyo")
    dup = len(k[i]) - len(set(k[i]))
    skip = np.array([us.index.searchsorted(p.dates[q]) - us.index.searchsorted(p.dates[q - 1]) for q in i])
    print(f"検算0 合図のある日本の営業日 {len(i)}/{len(p.dates)}日: 米国の引けがDの9時より前 {a.all()} / 前営業日の15時より後 {b.all()} / "
          f"同じ米国日の使い回し {dup} / 休場で米国の日が2つ以上挟まったD {(skip > 1).sum()}日")
    if not (a.all() and b.all() and dup == 0):
        raise SystemExit("日付の対応がおかしい")
    # 米国の日付が1日ずれていないか: 1306 の寄り付きの窓は、直前の米国の騰落と強く、同じ日付の米国の騰落とは弱く連動するはず
    r = (us[SPY] / us[SPY].shift(1) - 1)
    gap = (p.o[BENCH] / p.c[BENCH].shift(1) - 1).astype("float64")
    prev = pd.Series(r.to_numpy()[k[i]], index=p.dates[i])
    print(f"  1306の窓（前日終値→寄り付き）との相関: 直前のSPY {gap.corr(prev):+.2f} / 同じ日付のSPY（Dの後に決まる） {gap.corr(r.reindex(p.dates)):+.2f}")


def check_lookahead(p, raw, cfg, us, etf, sig) -> None:
    """D 以後の日本の値と D 以後の日付の米国の値を壊しても、D までの買いが変わらないこと（D の日本の値も使っていないこと）"""
    rng = np.random.default_rng(0)
    days = np.flatnonzero(sig["top"].any(axis=1))
    for i in (days[len(days) // 3], days[len(days) // 2], days[-2]):
        q = copy.copy(p)
        q._cache = {}
        for a in ("o", "h", "l", "c", "v"):
            w = getattr(p, a).copy()
            w.iloc[i:] = (w.iloc[i:] * rng.uniform(0.3, 3, (len(w) - i, w.shape[1]))).astype(w.dtypes.iloc[0])
            setattr(q, a, w)
        rw = raw.copy()
        rw.iloc[i:] = rw.iloc[i:] * rng.uniform(0.3, 3, (len(rw) - i, rw.shape[1]))
        u = us.copy()
        m = u.index >= p.dates[i]
        u[m] = u[m] * rng.uniform(0.9, 1.1, (m.sum(), u.shape[1]))
        s = signals(q, buyable(q, rw, cfg), u, etf)[0]
        same = all((s[n][: i + 1] == sig[n][: i + 1]).all() for n in s)
        moved = (s["top"][i + 1:] != sig["top"][i + 1:]).any()
        u2 = us.copy()
        u2.iloc[u2.index.searchsorted(p.dates[i]) - 1] *= rng.uniform(0.9, 1.1, u2.shape[1])      # 直前の米国日を壊すと変わるはず
        on = (signals(p, buyable(p, raw, cfg), u2, etf)[0]["top"][i] != sig["top"][i]).any()
        print(f"検算1 {p.dates[i]:%Y-%m-%d} 以後を日米とも壊す: その日までの買い{'は同じ（先読み無し）' if same else 'が変わった'} / "
              f"後は{'変わった' if moved else '変わらない'} / 直前の米国日を壊すとその日の買いは{'変わる' if on else '変わらない（偶然もある）'}")
        if not same:
            raise SystemExit("先読みがある")


def by_hand(px, us, sp, rawl, sec, name, t, hold, side, cost) -> None:
    """数件を、縦長の元データから別の書き方で計算し直して突き合わせる。"""
    s = t.sort_values(["date", "code"]).reset_index(drop=True)
    bx = px[px["code"] == BENCH].set_index("date")
    cal = sorted(px["date"].unique())
    for k in (len(s) // 5, len(s) // 2, len(s) - 1):
        w = s.loc[k]
        x = px[px["code"] == w["code"]].set_index("date").sort_index()
        D, E = w["date"], w["exit"]
        col = "close" if hold == 0 else "open"
        ret = float(x.at[E, col]) / float(x.at[D, "open"]) - 1 - 2 * cost
        dif = ret - (float(bx.at[E, col]) / float(bx.at[D, "open"]) - 1)
        prev = cal[cal.index(D) - 1]
        yen = float(rawl[(rawl["code"] == w["code"]) & (rawl["date"] == prev)]["close"].iloc[0]) * \
            sp[(sp["code"] == w["code"]) & (sp["date"] > prev)]["ratio"].prod()
        u = us[us.index < D]
        rel = ((u.iloc[-1] / u.iloc[-2] - 1) - (u[SPY].iloc[-1] / u[SPY].iloc[-2] - 1))[ETFS].sort_values(ascending=side == "bottom")
        e = SECTOR_MAP[sec[w["code"]]]
        held = cal.index(E) - cal.index(D)
        ok = abs(ret - w["ret"]) < 1e-5 and abs(dif - w["excess"]) < 1e-5 and e in rel.index[:2] and abs(rel[e]) >= THR \
            and yen * 100 <= 200_001 and held >= hold
        print(f"検算2 {name[:8]} 米{u.index[-1]:%Y-%m-%d} {e}{rel[e]:+.2%}(順位{list(rel.index).index(e) + 1}) → {D:%m-%d} {w['code']} {sec[w['code']]} "
              f"前日の実際の値段{yen:.0f}円 保有{held}日 損益{ret:+.2%}/{w['ret']:+.2%} 差{dif:+.2%}/{w['excess']:+.2%} {'一致' if ok else '不一致（要確認）'}")


def main(check_only: bool) -> None:
    cfg = load_config()
    end, cost = pd.Timestamp(cfg["in_sample_end"]), cfg["cost_per_side"]
    px = data.load("bt")
    px = drop_holidays(px[px["date"] <= end])                 # 検証期間は読み込み直後に捨てる
    us = pd.read_parquet(US_PATH)
    us = us[us.index <= end]
    p = Panel(px)
    sp, rawl = pd.read_parquet(SPLIT_PATH), pd.read_parquet(RAW_PATH)
    raw = actual_price(p, rawl.pivot(index="date", columns="code", values="close"), sp)
    sec = load_all_listed().set_index("code")["sector"].reindex(p.codes)
    unknown = set(sec.dropna()) - set(SECTOR_MAP) - set(EXCLUDED)
    print(f"学習期間 {p.dates[0]:%Y-%m-%d}〜{p.dates[-1]:%Y-%m-%d} {len(p.dates)}日 {len(p.codes)}銘柄 / 米国 {us.index[0]:%Y-%m-%d}〜{us.index[-1]:%Y-%m-%d} "
          f"{len(us)}日 欠け{int(us.isna().sum().sum())} / 対応表 {len(SECTOR_MAP)}業種・除外{len(EXCLUDED)}・表に無い業種{sorted(unknown)}")
    d1, oc = p.c[BENCH].pct_change(), p.c[BENCH] / p.o[BENCH] - 1
    print(f"1306 1日の騰落 {d1.min():+.1%}〜{d1.max():+.1%} / 寄り付き→引け {oc.min():+.1%}〜{oc.max():+.1%} / "
          f"出来高0の日 {(p.v[BENCH].fillna(0) == 0).sum()} / 始値=高値=安値=終値の日 {((p.h[BENCH] == p.l[BENCH])).sum()}")
    if d1.abs().max() > 0.15:
        raise SystemExit("1306 の騰落が1日15%を超えている。中止する")
    etf = sec.map(SECTOR_MAP)
    base = buyable(p, raw, cfg)
    adj = p.tradable(cfg["capital"] / cfg["lot"], cfg["min_turnover"]).shift(1, fill_value=False).astype(bool)
    print(f"買える銘柄（のべ）: 当時の値段 {int(base.to_numpy().sum()):,} / 調整後の値段なら {int(adj.to_numpy().sum()):,} / "
          f"調整後だけ買える {int((adj & ~base).to_numpy().sum()):,} / 実際の値段が無い銘柄 {int(raw.isna().all().sum())}")
    sig, k, up, dn = signals(p, base, us, etf)
    check_dates(p, us, k)
    check_lookahead(p, raw, cfg, us, etf, sig)
    used = us.index[k[k >= 0]]
    for n, w in (("上位", up), ("下位", dn)):
        print(f"  {n}の業種の回数 {w.loc[used].sum().to_dict()}")
    for n in ("top", "bottom"):
        print(f"  {n}: 買う日 {int(sig[n].any(axis=1).sum())}日 のべ{int(sig[n].sum()):,}件 1日平均{sig[n].sum(axis=1)[sig[n].any(axis=1)].mean():.0f}銘柄")
    if check_only:
        return

    ref = {h: trades(p, sig["all"], h, cost)[0].groupby("date")[["excess", "gap_ex"]].mean() for h in (0, HOLD)}
    rows, keys, series = [], [], {}
    for name, side, hold in (("H026(a) 上位・当日の引け", "top", 0), ("H026(b) 上位・5営業日", "top", HOLD),
                             ("比較用(a) 下位・当日の引け", "bottom", 0), ("比較用(b) 下位・5営業日", "bottom", HOLD)):
        t, cnt = trades(p, sig[side], hold, cost)
        g = t.groupby("date")
        by, gap = g["excess"].mean(), g["gap_ex"].mean()
        pre = by + 2 * cost
        series[(side, hold)] = (by, gap)
        t_use = tval(by) if hold == 0 else nw_t(by, NW_LAG)
        ok = len(t) >= N_MIN and t["excess"].mean() > 0 and t_use >= T_MIN
        a = ref[hold]["excess"].reindex(by.index)
        pick = by - a                                   # どちらもコスト差引後なので、差はコストの影響を受けない
        f = (lambda s: tval(s)) if hold == 0 else (lambda s: nw_t(s, NW_LAG))
        r = {"案": name, "n": len(t), "days": len(by), "win_rate": (t["ret"] > 0).mean(), "avg_ret": t["ret"].mean(),
             "avg_excess": t["excess"].mean(), "day_excess": by.mean(), "t_simple": tval(by), "t_nw4": nw_t(by, NW_LAG), "t_used": t_use,
             "gross_trade": t["excess"].mean() + 2 * cost, "gross_day": pre.mean(), "gross_t": f(pre),
             "gap_day": gap.mean(), "gap_t": tval(gap), "gap_raw": g["gap"].mean().mean(), "gap_mkt": g["gap_mkt"].mean().mean(),
             "share_in_open": gap.mean() / (gap.mean() + pre.mean()),
             "all_gross": a.mean() + 2 * cost, "pick": pick.mean(), "pick_t": f(pick),
             "gap_pick": (gap - ref[hold]["gap_ex"].reindex(gap.index)).mean(),
             "cost05": t["excess"].mean() - (WIDE_COST - 2 * cost), "max_ret": t["ret"].max(), "min_ret": t["ret"].min(), **cnt,
             "yearly": " ".join(f"{y}:{v:+.2%}({m})" for (y, v), m in zip(by.groupby(by.index.year).mean().items(), by.groupby(by.index.year).size())),
             "yearly_gap": " ".join(f"{y}:{v:+.2%}" for y, v in gap.groupby(gap.index.year).mean().items())}
        r["予選"] = ("通過" if ok else "落選") if side == "top" else f"対象外（比較用。基準は{'満たす' if ok else '満たさない'}）"
        rows.append(r)
        keys.append(journal.key("us_sector_leadlag", {"side": side, "top": TOP, "thr": THR, "hold": "close" if hold == 0 else hold, "entry": "next_open"}))
        print(f"\n{name}: 取引{r['n']:,}件・{r['days']}日 勝率{r['win_rate']:.1%} 平均{r['avg_ret']:+.3%} 市場との差{r['avg_excess']:+.3%}"
              f"(日平均{r['day_excess']:+.3%}) t{r['t_simple']:+.2f} NW(4){r['t_nw4']:+.2f} 判定のt{t_use:+.2f} → {r['予選']}\n"
              f"   コスト前の差 日平均{r['gross_day']:+.3%}(t{r['gross_t']:+.2f}) 取引平均{r['gross_trade']:+.3%} / 窓（前日終値→寄り付き）の1306との差{r['gap_day']:+.3%}(t{r['gap_t']:+.2f})"
              f"（銘柄{r['gap_raw']:+.3%}・1306 {r['gap_mkt']:+.3%}） 寄り付きで終わっている割合{r['share_in_open']:.0%}\n"
              f"   対応業種の買える銘柄すべて コスト前の差{r['all_gross']:+.3%} → 業種選びの効果{r['pick']:+.3%}(t{r['pick_t']:+.2f}) 窓での業種選びの効果{r['gap_pick']:+.3%}"
              f" / 往復0.5%なら{r['cost05']:+.3%} / 1件の損益{r['min_ret']:+.1%}〜{r['max_ret']:+.1%} {cnt}\n"
              f"   年別（コスト後・日数） {r['yearly']}\n   年別の窓 {r['yearly_gap']}", flush=True)
        by_hand(px, us, sp, rawl, sec, name, t, hold, side, cost)
    print()
    for h in (0, HOLD):
        (a, ga), (b, gb) = series[("top", h)], series[("bottom", h)]
        d, gd = (a - b).dropna(), (ga - gb).dropna()
        print(f"参考 上位−下位（両方ある{len(d)}日・コスト前）{'寄り付き→引け' if h == 0 else '寄り付き→5日後'} {d.mean():+.3%} t{tval(d) if h == 0 else nw_t(d, NW_LAG):+.2f}"
              f" / 窓 {gd.mean():+.3%} t{tval(gd):+.2f}")
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "h026_prelim.csv"), index=False, encoding="utf-8-sig")
    j = journal.load()
    print(f"試した設定 {len(keys)}通り（学習ノートには書き込まない。今の試行数 {journal.trials(j)}・必要t値 {journal.t_required(j)}・登録済みと重複 {len(set(keys) & set(j['keys']))}）")
    for x in keys:
        print("  " + x)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "fetch":
        fetch()
    else:
        main(mode == "check")
