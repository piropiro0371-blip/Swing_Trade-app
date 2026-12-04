"""
研究リスト H022・H024 の予選（2026-12-04 の学習サイクル）。学習期間（in_sample_end まで）だけを見る。
株価は読み込み直後に in_sample_end までで切り捨てる（検証期間の値は計算に一切入らない。
売りが学習期間の後にかかる取引は数えない）。

H022 市場全体の急落時の投げ売りを引き受ける:
     TOPIX連動ETF(1306)の5日騰落が -5% 以下の日をシグナル日とし、その日に5日騰落が下位10%の銘柄を
     翌日寄り付きで買い、hold 営業日後の寄り付きで売る。hold は 5・10・20 の3通り。
     同じ急落局面で連日シグナルが出る場合は、最初の日から保有期間が終わるまで次のシグナルを取らない。
H024 業種内の相対的な売られすぎ（業種で調整した短期リバーサル）:
     月末に「直近20営業日の騰落 − その銘柄の33業種の等加重平均騰落」を計算し、下位の銘柄を翌営業日の
     寄り付きで買い、20営業日後の寄り付きで売る。
     (a) 下位5% (b) 下位10% (c) 下位5%かつ業種平均の騰落自体はプラス の3通り。

共通: 買える銘柄は既存スクリプトと同じ p.tradable（株価が資金/単元以内・売買代金20日中央値が min_turnover 以上・
     上場約1年以上）。順位はその日の買える銘柄の中で付ける。業種平均は 33業種区分のある全銘柄で計算（H004 と同じ）。
     コストは往復 2×cost_per_side。損切りなし（期限で売るだけ）。
     市場平均との差 = コスト後の損益 − 同じ期間（買った日の寄り付き〜売った日の寄り付き）の1306の騰落。

合格ライン（結果を見る前にメインが固定）: 学習期間で
  1) 取引200件以上  2) 市場平均との差の平均がプラス
  3) t値 2.0 以上。t値は「シグナル日ごとに平均した差」の時系列で計算（同じ日の取引を別々の証拠に数えない）。
     参考として、engine.stats と同じ「月ごとの平均」のt値も出す。
6通りすべてを学習ノートの試行数に数える。予選通過があっても本選には進まない。

使い方: python scripts/study_h022_h024.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from src import data, journal
from src.engine import BENCH, ExitSpec, Panel, simulate
from src.research import load_config
from src.universe import load_all_listed


def tval(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 2 and s.std(ddof=1) > 0 else 0.0


def run(p: Panel, sig: pd.DataFrame, hold: int, cost: float) -> pd.DataFrame:
    """シグナル翌日の寄り付きで買い、hold 営業日後の寄り付きで売る（損切りなし）。"""
    ex = ExitSpec(stop_atr=1e9, max_hold=hold)
    t = simulate(p, sig, sig.astype("float64"), ex, cost=cost)
    if len(t) == 0:
        return t
    bo = p.o[BENCH].where(p.o[BENCH] > 0).ffill()
    t["mkt"] = bo.loc[t["exit_date"]].to_numpy() / bo.loc[t["entry_date"]].to_numpy() - 1
    t["excess"] = t["ret"] - t["mkt"]
    return t


def summarize(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return {"n": 0, "signal_days": 0, "win_rate": np.nan, "avg_ret": np.nan, "avg_excess": np.nan,
                "t_excess_signal": 0.0, "t_excess_month": 0.0}
    by_sig = t.groupby("signal_date")["excess"].mean()
    by_m = t.groupby(t["entry_date"].dt.to_period("M"))["excess"].mean()
    return {"n": int(len(t)), "signal_days": int(len(by_sig)), "win_rate": float((t["ret"] > 0).mean()),
            "avg_ret": float(t["ret"].mean()), "avg_excess": float(t["excess"].mean()),
            "t_excess_signal": tval(by_sig), "t_excess_month": tval(by_m)}


def h022_signal(p: Panel, base: pd.DataFrame, hold: int, bottom: float = 0.10) -> pd.DataFrame:
    b5 = p.c[BENCH] / p.c[BENCH].shift(5) - 1
    crash = (b5 <= -0.05).to_numpy()
    r5 = p.ret(5).where(base)
    pick = r5.rank(axis=1, pct=True) <= bottom
    sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
    nxt = -1
    for i in np.flatnonzero(crash):
        if i < nxt:
            continue                                      # 前のシグナルの保有期間中は取らない
        sig.iloc[i] = pick.iloc[i].to_numpy()
        nxt = i + 1 + hold                                # 買い(i+1)から hold 日後の売りの日以降に解禁
    return sig


def h024_signal(p: Panel, base: pd.DataFrame, bottom: float, sector_up: bool) -> pd.DataFrame:
    sec = load_all_listed().set_index("code")["sector"].reindex(p.codes)
    ok = sec.notna() & (sec != "-")
    r20 = p.ret(20)
    r = r20.loc[:, ok.to_numpy()]
    by = r.T.groupby(sec[ok]).mean().T                        # 日付×業種の等加重平均騰落
    sec_ret = pd.DataFrame(np.nan, index=p.dates, columns=p.codes)
    for name, codes in sec[ok].groupby(sec[ok]).groups.items():
        sec_ret[list(codes)] = np.repeat(by[name].to_numpy()[:, None], len(codes), axis=1)
    rel = (r20 - sec_ret).where(base & sec_ret.notna())
    month_end = pd.Series(p.dates.to_period("M"), index=p.dates)
    month_end = (month_end != month_end.shift(-1)).to_numpy().copy()
    month_end[-1] = False                                     # 最後の日は月末と限らない（データの終わり）
    pick = rel.rank(axis=1, pct=True) <= bottom
    if sector_up:
        pick &= sec_ret > 0
    sig = pick & pd.DataFrame(np.repeat(month_end[:, None], len(p.codes), axis=1), index=p.dates, columns=p.codes)
    return sig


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

    print("H022 市場急落時の投げ売り引き受け")
    for hold in (5, 10, 20):
        params = {"bench_drop5": -0.05, "bottom": 0.10, "hold": hold}
        t = run(p, h022_signal(p, base, hold), hold, cost)
        rows.append({"案": f"H022 急落時・下位10%・{hold}日", **summarize(t)})
        keys.append(journal.key("crash_capitulation", params))

    print("H024 業種内の相対的な売られすぎ")
    for tag, bottom, up in (("a", 0.05, False), ("b", 0.10, False), ("c", 0.05, True)):
        params = {"look": 20, "bottom": bottom, "sector_up": up, "hold": 20}
        t = run(p, h024_signal(p, base, bottom, up), 20, cost)
        rows.append({"案": f"H024({tag}) 業種調整・下位{bottom:.0%}" + ("・業種プラス" if up else "") + "・20日", **summarize(t)})
        keys.append(journal.key("sector_rel_reversal", params))

    for r in rows:
        ok = r["n"] >= 200 and r["avg_excess"] > 0 and r["t_excess_signal"] >= 2.0
        r["予選"] = "通過" if ok else "落選"
        print(f"  {r['案']}: {r['n']}件(シグナル日{r['signal_days']}) 勝率{r['win_rate']:.0%} 平均{r['avg_ret']:+.2%} "
              f"市場との差{r['avg_excess']:+.2%} t(シグナル日){r['t_excess_signal']:+.2f} t(月){r['t_excess_month']:+.2f} → {r['予選']}",
              flush=True)

    new = journal.register(j, keys)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "research", "h022_h024_prelim.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    journal.save(j)
    print(f"新たに数えた試行 {new}件 / 試行数 {before}→{journal.trials(j)}件 / 必要t値 {journal.t_required(j)}")


if __name__ == "__main__":
    main()
