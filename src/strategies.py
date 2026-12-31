"""
売買ルール（戦略）の定義。

どの戦略も「買いシグナルの表（日付×銘柄の True/False）」「優先順位スコア」「売りルール」を返す。
パラメータ（数値の設定）は config/strategy.json と、検証用の GRID から渡される。

戦略の考え方:
- pullback : 長期では上昇トレンドの銘柄が、短期的に売られた所を買い、反発したら売る（押し目買い）
- breakout : 出来高を伴って過去N日の高値を更新した銘柄を買い、逆指値を引き上げながら伸ばす（順張り）
- gap_drift: 大きな窓を開けて上昇し、出来高急増のまま高く引けた銘柄を買う
             （好決算などの材料が出た後もしばらく上がり続けやすい、という傾向を狙う）
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .engine import BENCH, ExitSpec, Panel


def _regime_mask(p: Panel, sig: pd.DataFrame, use: bool) -> pd.DataFrame:
    if not use:
        return sig
    return sig & p.regime(200).to_numpy()[:, None]


def pullback(p: Panel, base: pd.DataFrame, rsi_max=10, stop_atr=3.0, max_hold=7, regime=True,
             target_pct=None, rebound_exit=True, **_):
    """target_pct: 買値の+○%に利確の指値を置く（2026-11-27 追加。日本株の短期反転に合わせ、早めに利益を確定する）
    rebound_exit: 終値が5日線を上回ったら売る（従来の出口）。利確の指値と置き換えるときは False"""
    c = p.c
    sig = base & (c > p.sma(200)) & (p.sma(50) > p.sma(200)) & (p.rsi(2) < rsi_max)
    sig = _regime_mask(p, sig, regime)
    score = p.ret(126)  # 半年の上昇率が高い銘柄を優先
    return sig, score, ExitSpec(stop_atr=stop_atr, exit_above_sma=5 if rebound_exit else None,
                                target_pct=target_pct, max_hold=max_hold)


def breakout(p: Panel, base: pd.DataFrame, lookback=60, vol_mult=2.0, stop_atr=2.0, trail_atr=3.0,
             max_hold=30, regime=True, **_):
    c = p.c
    vr = p.v / p.vol_avg(20)
    sig = base & (c > p.prior_high(lookback)) & (vr >= vol_mult) & (c > p.sma(200))
    # 1日で上がり過ぎた銘柄（+15%超）は翌日の高値づかみになりやすいので除外
    sig = sig & (p.ret(1) < 0.15)
    sig = _regime_mask(p, sig, regime)
    return sig, vr, ExitSpec(stop_atr=stop_atr, trail_atr=trail_atr, max_hold=max_hold)


def gap_drift(p: Panel, base: pd.DataFrame, gap=0.04, vol_mult=3.0, stop_atr=2.0, trail_atr=3.0,
              max_hold=20, regime=False, **_):
    pc = p.c.shift(1)
    vr = p.v / p.vol_avg(20)
    gap_up = p.o / pc - 1
    rng = (p.h - p.l).replace(0, np.nan)
    close_pos = (p.c - p.l) / rng  # その日の値幅の中で終値がどの位置か（1に近いほど高値引け）
    sig = base & (gap_up >= gap) & (p.c >= p.o) & (close_pos >= 0.6) & (vr >= vol_mult)
    sig = sig & (p.ret(1) < 0.20)
    sig = _regime_mask(p, sig, regime)
    return sig, vr, ExitSpec(stop_atr=stop_atr, trail_atr=trail_atr, max_hold=max_hold)


def value(p: Panel, base: pd.DataFrame, pbr_max=0.6, per_max=None, stop_atr=4.0, max_hold=60, **_):
    """割安株: PBR（株価÷1株純資産）が低い銘柄を買い、1〜3か月持つ。

    PBRは config/fundamentals.csv（J-Quants由来・このPCだけにある）の最新値から計算する。
    過去の各時点の値は持っていないので、この関数の結果で正しいのは「最新の日」だけ。
    そのためバックテストには使わず、フォワードテスト専用とする（売買の再現は台帳から行う）。

    株式分割への対応: 決算の開示より後に分割があった銘柄は、1株あたりの数字を今の株数基準に直す。
    直さないと、分割した銘柄が極端に割安に見えてしまう（2026-11-16 に判明）。
    """
    from . import fundamentals, splits
    f = fundamentals.load()
    none = pd.DataFrame(False, index=p.dates, columns=p.codes)
    zero = pd.DataFrame(0.0, index=p.dates, columns=p.codes)
    ex = ExitSpec(stop_atr=stop_atr, max_hold=max_hold)
    if f.empty:
        return none, zero, ex
    f = f.reindex(p.codes)
    adj = splits.since(f["asof"])                   # 開示より後の分割の倍率
    c = p.c.iloc[-1]                                # 最新の日の終値（銘柄ごと）
    eps, bps, div = f["eps"] / adj, f["bps"] / adj, f["div"] / adj
    per = (c / eps).where(eps > 0)
    pbr = (c / bps).where(bps > 0)
    # 補正しきれなかった異常値を除く（配当利回り8%超・PBR0.1倍未満は、分割の取りこぼしを疑う）
    sane = (pbr > 0.1) & ~((div / c) > 0.08)
    ok = base.iloc[-1] & sane & (pbr < pbr_max)
    if per_max:
        ok = ok & (per > 1) & (per < per_max)
    sig, score = none.copy(), zero.copy()
    sig.iloc[-1] = ok.fillna(False).to_numpy(dtype=bool)
    # 順位は日付から決まる乱数で付ける。調査で差が出たのは「低PBRの銘柄全体」なので、
    # 極端に低い銘柄（経営不振が多い）に偏らないよう、条件に合う銘柄から偏りなく選ぶ。
    rng = np.random.default_rng(int(p.dates[-1].strftime("%Y%m%d")))
    score.iloc[-1] = rng.random(len(p.codes))
    return sig, score, ex


def _rs(p: Panel) -> pd.DataFrame:
    """RS（相対的強さ）の代わり: IBD方式に近い12か月の重み付き騰落率の、全銘柄内での順位（0〜100）。
    直近3か月を40%、その前の3四半期を各20%で重み付けする。"""
    k = "rs_rank"
    if k not in p._cache:
        c = p.c
        r = (0.4 * (c / c.shift(63)) + 0.2 * (c.shift(63) / c.shift(126)) + 0.2 * (c.shift(126) / c.shift(189))
             + 0.2 * (c.shift(189) / c.shift(252)))
        p._cache[k] = r.rank(axis=1, pct=True) * 100
    return p._cache[k]


def trend_vcp(p: Panel, base: pd.DataFrame, rs_min=70, contract=0.6, range_max=0.10, vol_mult=1.4,
              stop_pct=0.07, exit_sma=50, max_hold=60, **_):
    """ミネルヴィニ流: トレンドテンプレート（8条件）を満たす銘柄が、値幅と出来高が細った後に
    出来高を伴って直近20日の高値を上抜けたら買う。-7%で損切り、50日移動平均を割ったら売る。（2026-11-27 調査）"""
    c, s50, s150, s200 = p.c, p.sma(50), p.sma(150), p.sma(200)
    lo52 = p.l.rolling(250, min_periods=120).min()
    hi52 = p.h.rolling(250, min_periods=120).max()
    template = ((c > s150) & (c > s200) & (s150 > s200) & (s200 > s200.shift(21)) & (s50 > s150) & (c > s50)
                & (c >= lo52 * 1.30) & (c >= hi52 * 0.75) & (_rs(p) >= rs_min))
    prev = lambda x: x.shift(1)
    calm = prev(p.atr(10)) <= contract * prev(p.atr(50))                                    # 値幅が縮んでいる
    tight = prev(p.h.rolling(10).max() / p.l.rolling(10).min() - 1) <= range_max           # 直近10日のもみ合いが狭い
    dry = prev(p.vol_avg(10)) < prev(p.vol_avg(50))                                         # 出来高が枯れている
    brk = (c > p.prior_high(20)) & (p.v >= vol_mult * prev(p.vol_avg(50))) & (p.ret(1) <= 0.07)
    sig = base & template & calm & tight & dry & brk
    return sig, _rs(p), ExitSpec(stop_pct=stop_pct, exit_below_sma=exit_sma, max_hold=max_hold)


def qulla(p: Panel, base: pd.DataFrame, top_pct=0.02, min_ret=0.30, base_len=20, base_range=1.25, atr_cap=1.0,
          exit_sma=10, max_hold=60, **_):
    """クラマギー流のブレイクアウト（日足版・分割利食いなし）: 直近3か月の上昇率が全銘柄の上位で+30%以上の銘柄が、
    上向きの10日・20日線の上で安値を切り上げながらもみ合った後、もみ合いの高値を上抜けたら買う。
    損切りはシグナル日の安値（幅がATRを超えるものは買わない）、終値で10日線を割ったら売る。（2026-11-27 調査）"""
    c = p.c
    r63 = p.ret(63)
    strong = (r63 >= min_ret) & (r63.rank(axis=1, pct=True) >= 1 - top_pct)
    hh = p.h.rolling(base_len).max().shift(1)
    ll = p.l.rolling(base_len).min().shift(1)
    half = base_len // 2
    higher_lows = p.l.rolling(half).min().shift(1) > p.l.rolling(half).min().shift(1 + half)
    consolid = (hh / ll <= base_range) & higher_lows
    s10, s20 = p.sma(10), p.sma(20)
    trend = (c > s10) & (c > s20) & (s10 > s10.shift(1)) & (s20 > s20.shift(1))
    brk = (c > hh) & ((c - p.l) <= atr_cap * p.atr(20))
    sig = base & strong & consolid & trend & brk
    return sig, r63, ExitSpec(stop_low=True, exit_below_sma=exit_sma, max_hold=max_hold)


def bnf_reversal(p: Panel, base: pd.DataFrame, dev_min=-0.25, retrace=0.5, max_hold=3, stop_pct=None, **_):
    """BNF流の逆張り: 25日移動平均からの乖離率が dev_min 以下まで売り込まれた銘柄を買い、
    乖離の retrace（既定は半分）が戻る値段に利確の指値を置く。届かなければ max_hold 営業日目の終値の翌朝に売る。
    本人は固定の損切りを使っていないため、既定は期限で撤退するだけ（stop_pct で比較用の損切りを付けられる）。（2026-11-27 調査）"""
    s25 = p.sma(25)
    d = p.c / s25 - 1
    sig = base & (d <= dev_min)
    target = s25 * (1 + d * (1 - retrace))     # 例: -35%で買い、半分戻した -17.5% の値段で売る
    return sig, -d, ExitSpec(stop_pct=stop_pct or 0.9, target_px=target, max_hold=max_hold)


def _last_buy_days(p: Panel) -> list[int]:
    """3月末・9月末の権利付き最終日（その日に持っていれば配当・優待の権利が付く最後の日）の位置。
    2019年7月の決済期間の短縮より前は月末の3営業日前、以後は2営業日前。"""
    out = []
    d = pd.Series(range(len(p.dates)), index=p.dates)
    for (y, m), g in d.groupby([p.dates.year, p.dates.month]):
        if m not in (3, 9):
            continue
        last = int(g.iloc[-1])
        lag = 2 if pd.Timestamp(year=y, month=m, day=1) >= pd.Timestamp("2019-07-16") else 3
        if g.index[-1].day >= 25:          # その月のデータが月末までそろっているときだけ
            out.append(last - lag)
    return out


def record_runup(p: Panel, base: pd.DataFrame, lead=60, sell_before=5, years=3, need=3, stop_pct=None, **_):
    """権利取りの先回り（夕凪・羽根英樹・望戸/野瀬2015）: 3月・9月の権利付き最終日の lead 営業日前に買い、
    sell_before 営業日前の寄り付きで売る（権利を取らずに、権利取りの買いが集まる所で売る）。
    優待の有無のデータが無いので、過去 years 回の同じ月に「権利付き最終日の終値 > lead日前の終値」が need 回以上の銘柄に絞る。"""
    sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
    c = p.c.to_numpy(dtype="float64")
    lasts = _last_buy_days(p)
    months = {k: p.dates[k].month for k in lasts}
    for k in lasts:
        prev = [q for q in lasts if q < k and months[q] == months[k]][-years:]
        if len(prev) < years or k - lead - 1 < 0:
            continue
        ups = sum((c[q] > c[q - lead]).astype(int) for q in prev if q - lead >= 0)
        row = k - lead - 1                   # シグナルの日（翌営業日の寄り付きで買う）
        sig.iloc[row] = (ups >= need) & base.iloc[row].to_numpy()
    score = pd.DataFrame(0.0, index=p.dates, columns=p.codes)
    return sig, score, ExitSpec(stop_pct=stop_pct or 0.9, max_hold=lead - sell_before)


def kahanshin(p: Panel, base: pd.DataFrame, max_hold=5, **_):
    """相場師朗の「下半身」（日足版）: 5日>20日>60日線の並び（PPP）で100日線が上向きのとき、
    直前3日は5日線の下にあった株価が、上向きの5日線を陽線で上抜けた（実体の半分以上が5日線の上）初動を買う。
    損切りはシグナル日の安値、max_hold 営業日で手仕舞う（散弾銃法の「2日〜1週間で利確」）。（2026-11-27 調査）"""
    c, o, s5 = p.c, p.o, p.sma(5)
    ppp = (s5 > p.sma(20)) & (p.sma(20) > p.sma(60)) & (p.sma(100) > p.sma(100).shift(5))
    below = (c.shift(1) < s5.shift(1)) & (c.shift(2) < s5.shift(2)) & (c.shift(3) < s5.shift(3))
    kah = (c > o) & ((c + o) / 2 >= s5) & (s5 >= s5.shift(1))
    sig = base & ppp & below & kah
    return sig, p.ret(126), ExitSpec(stop_low=True, max_hold=max_hold)


def ma5_turn(p: Panel, base: pd.DataFrame, rr=1.5, low_look=5, max_hold=20, **_):
    """株タン（YouTube「資金30万から始めるスイングトレード」2026-07）の押し目の型（日足に直したもの）:
    100日線より上・100日線が上向き（週足20週線の右肩上がりの代わり）・20日線より上で、前日まで5日線の下にあった株価が、
    上向きの5日線を、実体のしっかりした陽線（実体が値幅の半分以上）の終値で上抜けた日に買いシグナル。
    銘柄の条件: 20日平均出来高30万株以上・1日の値幅（ATR）が株価の2〜5%。
    損切り: 直近 low_look 日の安値を下回ったら（逆指値）、または終値が20日線を割ったら翌朝売る。
    利確: 買値＋（買値−損切り）×rr の指値（リスクリワード1:rr）。max_hold 営業日で手仕舞う。（2026-12-10 調査）"""
    c, o, h, l, s5 = p.c, p.o, p.h, p.l, p.sma(5)
    s20, s100 = p.sma(20), p.sma(100)
    trend = (c > s100) & (s100 > s100.shift(5)) & (c > s20)
    cross = (c.shift(1) <= s5.shift(1)) & (c > s5) & (s5 > s5.shift(1))
    rng = (h - l).replace(0, np.nan)
    body = (c > o) & ((c - o) / rng >= 0.5)
    atrp = p.atr(14) / c
    liq = (p.vol_avg(20) >= 300_000) & (atrp >= 0.02) & (atrp <= 0.05)
    sig = base & trend & cross & body & liq
    stop = l.rolling(low_look, min_periods=low_look).min()
    # 翌朝の寄り付きで買う前提なので、利確の値段は終値を買値の目安にして決める
    target = c + (c - stop) * rr
    return sig, p.ret(126), ExitSpec(stop_px=stop, target_px=target.where(stop < c), exit_below_sma=20, max_hold=max_hold)


def reversal(p: Panel, base: pd.DataFrame, look=5, bottom=0.05, hold=5, **_):
    """短期リバーサル（日本株で学術的に確認されている、売られすぎた株の反発。Iihara・Kato・Tokunaga 2004 など）:
    買える銘柄の中で、直近 look 日の下落率が下位 bottom（既定5%）に入った銘柄を買い、hold 営業日持って売る。
    損切りは置かない（反発を待つ手法のため。期限で撤退）。（2026-11-27 調査）"""
    r = p.ret(look).where(base)
    pct = r.rank(axis=1, pct=True)
    sig = base & (pct <= bottom)
    return sig, -r, ExitSpec(stop_pct=0.9, max_hold=hold)


def lowvol(p: Panel, base: pd.DataFrame, look=60, bottom=0.10, hold=20, **_):
    """低ボラティリティ効果（値動きの小さい株ほど、リスクの割に報われやすい現象）:
    毎月最初の営業日に、買える銘柄の中で直近 look 日の値動き（日次騰落の標準偏差）が下位 bottom の銘柄を買い、hold 営業日持つ。"""
    vol = p.c.pct_change().rolling(look, min_periods=look).std().where(base)
    pct = vol.rank(axis=1, pct=True)
    first = pd.Series(p.dates.month, index=p.dates).diff().fillna(0) != 0       # 月が変わった最初の営業日
    sig = base & (pct <= bottom) & first.to_numpy()[:, None]
    return sig, -vol, ExitSpec(stop_pct=0.9, max_hold=hold)


def value_yf(p: Panel, base: pd.DataFrame, pbr_max=0.6, stop_atr=4.0, max_hold=60, **_):
    """割安株（Yahoo Finance版）: PBR（株価÷1株純資産）が低い銘柄を買い、1〜3か月持つ。フォワードテスト専用。

    1株純資産は src/yfund.py が取得した最新値なので、この関数の結果で正しいのは「最新の日」だけ。
    直近半年に株式分割した銘柄は、1株あたりの数字が分割後の基準に直っていないことがあるので使わない。"""
    from . import yfund
    f = yfund.load()
    none = pd.DataFrame(False, index=p.dates, columns=p.codes)
    zero = pd.DataFrame(0.0, index=p.dates, columns=p.codes)
    ex = ExitSpec(stop_atr=stop_atr, max_hold=max_hold)
    if f.empty:
        return none, zero, ex
    f = f.reindex(p.codes)
    c = p.c.iloc[-1]
    pbr = (c / f["bps"]).where(f["bps"] > 0)
    split = pd.to_datetime(f["last_split"]) >= p.dates[-1] - pd.Timedelta(days=183)
    # PBR0.1倍未満・配当利回り8%超は、分割の取りこぼしや異常値を疑って除く
    sane = (pbr > 0.1) & ~((f["div"].fillna(0) / c) > 0.08) & ~split.fillna(False)
    sig, score = none.copy(), zero.copy()
    sig.iloc[-1] = (base.iloc[-1] & sane & (pbr < pbr_max)).fillna(False).to_numpy(dtype=bool)
    rng = np.random.default_rng(int(p.dates[-1].strftime("%Y%m%d")))     # 偏りなく選ぶ（順位は日付で決まる乱数）
    score.iloc[-1] = rng.random(len(p.codes))
    return sig, score, ex


def adachi(p: Panel, base: pd.DataFrame, max_hold=250, **_):
    """足立武志流（フォワード専用。2026-12-27 ユーザーの指示、2026-12-31 本人の記事から精査した形に変更）:
    値動き: 「終値が25日線より上」かつ「25日線が上向き（前日より上）」の局面に入った最初の日で、
            25日線からの上への乖離が5%以内（離れすぎた位置では買わない）。学習期間の予選は落選（H037）。
    業績・財務: src/yquality.py の条件をすべて満たす（過去分のデータが無いので、フォワードテストでだけ確かめる）。
    売り: 終値が25日線の2%下を割ったら翌朝売る（「明確に割ったら売る」）。損切りは買値の10%下に逆指値。
    結果で正しいのは「最新の日」だけ（業績・財務は最新の値のため）。過去の売買は台帳の記録から再現する。
    （2026-12-27〜30 の旧ルール: 25日線の上抜け＋100日線も上向き、逆指値はシグナルの日の25日線の1%下）"""
    from . import yquality
    c, s25 = p.c, p.sma(25)
    phase1 = (c > s25) & (s25 > s25.shift(1))
    tech = base & phase1 & ~phase1.shift(1, fill_value=False) & (c / s25 - 1 <= 0.05)
    sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
    last = tech.iloc[-1]
    codes = list(last.index[last.to_numpy(dtype=bool)])
    if codes:
        ok = yquality.passes(yquality.ensure(codes)).reindex(p.codes).fillna(False)
        sig.iloc[-1] = (last & ok).to_numpy(dtype=bool)
    return sig, p.ret(126), ExitSpec(stop_pct=0.10, exit_below_sma=25, sb_buf=0.02, max_hold=max_hold)


def _sector_strong(p: Panel, look: int, top: float) -> pd.DataFrame:
    """銘柄が属する業種（33業種）の直近 look 日の平均騰落率が、全業種の上位 top に入っていれば True。"""
    k = f"sector_strong_{look}_{top}"
    if k not in p._cache:
        from .universe import load_all_listed
        sec = load_all_listed().set_index("code")["sector"].reindex(p.codes)
        ok = sec.notna() & (sec != "-")
        r = p.ret(look).loc[:, ok.to_numpy()]
        by = r.T.groupby(sec[ok]).mean().T                       # 日付×業種の平均騰落率
        strong = (by.rank(axis=1, pct=True) >= 1 - top)
        out = pd.DataFrame(False, index=p.dates, columns=p.codes)
        for name, codes in sec[ok].groupby(sec[ok]).groups.items():
            out[list(codes)] = np.repeat(strong[name].to_numpy()[:, None], len(codes), axis=1)
        p._cache[k] = out
    return p._cache[k]


def sector_pullback(p: Panel, base: pd.DataFrame, look=63, top=0.25, rsi_max=10, stop_atr=3.0, max_hold=10, **_):
    """強い業種の中の押し目（研究リストH004）: 直近 look 日の業種平均騰落率が上位 top の業種で、
    200日線より上の銘柄が短期的に売られた所（2日RSI）を買い、終値が5日線を上回ったら売る。（2026-12-04 調査）"""
    c = p.c
    sig = base & (c > p.sma(200)) & (p.rsi(2) < rsi_max) & _sector_strong(p, look, top)
    sig = _regime_mask(p, sig, True)
    return sig, p.ret(126), ExitSpec(stop_atr=stop_atr, exit_above_sma=5, max_hold=max_hold)


def quiet_volume(p: Panel, base: pd.DataFrame, vol_rank=1, window=50, hold=20, min_turnover=1e8, **_):
    """出来高急増・値動き静か（高出来高プレミアム。Kaniel・Ozoguz・Starks 2012）: 当日の出来高が直近 window 日で
    上位 vol_rank 位以内なのに、当日の騰落（市場との差）が全銘柄の中ほど60%に収まる銘柄を買い、hold 営業日持つ。
    損切りは置かない（期限で売る）。（2026-12-04 調査）"""
    from .engine import BENCH
    liquid = base & (p.turnover(20) >= min_turnover)
    top = p.v.rolling(window, min_periods=window).rank(ascending=False) <= vol_rank
    r = p.ret(1)
    rank = r.sub(r[BENCH], axis=0).rank(axis=1, pct=True)
    sig = liquid & top & (rank > 0.2) & (rank < 0.8)
    score = p.v / p.vol_avg(window)
    return sig, score, ExitSpec(stop_pct=0.9, max_hold=hold)


def adachi_ma25(p: Panel, base: pd.DataFrame, mode="cross", long_trend=True, near=0.02, max_hold=250, **_):
    """足立武志（YouTube「足立武志の負けない株式投資」2026-11〜12の動画）の25日移動平均線ルールを日足に直したもの:
    mode="cross": 前日の終値が25日線以下で、今日の終値が25日線を上回った日に買いシグナル（下げ止まって上昇に転じた形）。
    mode="pullback": 上昇中（25日線が上向き・直近20日に終値が25日線の+5%以上まで上がった）銘柄が、25日線の上 near 以内まで
                     下がってきた最初の日に買いシグナル（25日線への押し目）。
    long_trend=True: 長い目のトレンドも上向き（終値が100日線より上で100日線が20日前より上。月足・週足の上向きの代わり）。
    売り: 終値が25日線を割ったら翌朝の寄り付きで売る（損切りも利益確定も同じ。動画では線の1%下の逆指値）。
          損切りの幅は別に置かない。max_hold は実質無制限の長さ。
    銘柄選びの業績・財務の条件は、過去分の財務データが無いため入れていない。（2026-12-27 調査）"""
    c, s25, s100 = p.c, p.sma(25), p.sma(100)
    if mode == "cross":
        sig = (c.shift(1) <= s25.shift(1)) & (c > s25)
    else:
        up = s25 > s25.shift(5)
        ran = (c / s25).rolling(20, min_periods=20).max() >= 1.05
        zone = (c > s25) & (c <= s25 * (1 + near))
        sig = up & ran & zone & ~zone.shift(1, fill_value=False)
    if long_trend:
        sig &= (c > s100) & (s100 > s100.shift(20))
    return base & sig, p.ret(126), ExitSpec(stop_pct=0.9, exit_below_sma=25, max_hold=max_hold, stop_on_close=True)


def adachi_v2(p: Panel, base: pd.DataFrame, ma=25, dev_max=0.05, market=False, max_hold=250, **_):
    """足立武志氏の本人の記事（楽天証券のコラム2010〜2026年など）を精査し直した形（2026-12-31）:
    買い: 「終値が移動平均線より上」かつ「線が上向き（前日より上）」の局面に入った最初の日（前日はこの局面ではない）。
          ただし線から上への乖離が dev_max 以下のときだけ（離れすぎた位置では買わない）。
    market=True: TOPIX連動ETF（1306）も同じ局面のときだけ買う（本人の明文ルールではない比較用の条件）。
    売り: 終値が線の2%下を割ったら翌朝の寄り付きで売る（「明確に割ったら売る」）。
          損切り: 買値の10%下に逆指値。売った後も、条件がまた満たされたら買い直す（シグナルが出れば買う）。
    ma=65 は週足の13週線の代わり（本人は忙しい人向けに13週線への置き換えを勧めている）。
    業績・財務の条件と、1銘柄0.3〜1%で多数に分散する資金管理は入れていない。"""
    c, s = p.c, p.sma(ma)
    phase1 = (c > s) & (s > s.shift(1))
    sig = phase1 & ~phase1.shift(1, fill_value=False) & (c / s - 1 <= dev_max)
    if market:
        b = p.c[BENCH]
        bs = b.rolling(ma, min_periods=ma).mean()
        mk = ((b > bs) & (bs > bs.shift(1))).reindex(p.dates).fillna(False)
        sig = sig & pd.DataFrame(np.repeat(mk.to_numpy()[:, None], len(p.codes), axis=1), index=p.dates, columns=p.codes)
    return base & sig, p.ret(126), ExitSpec(stop_pct=0.10, exit_below_sma=ma, sb_buf=0.02, max_hold=max_hold)


STRATEGIES = {"pullback": pullback, "breakout": breakout, "gap_drift": gap_drift}
# 調査中の戦略（学習期間の予選を通るまで、毎日の検証・判定には入れない）
CANDIDATES = {"trend_vcp": trend_vcp, "qulla": qulla, "bnf_reversal": bnf_reversal,
              "record_runup": record_runup, "kahanshin": kahanshin, "reversal": reversal, "lowvol": lowvol,
              "sector_pullback": sector_pullback, "quiet_volume": quiet_volume, "ma5_turn": ma5_turn,
              "adachi_ma25": adachi_ma25, "adachi_v2": adachi_v2}
# フォワードテスト専用の戦略（過去の検証ができないもの）。検証・学習・手動バックテストの対象外
FORWARD_ONLY = {"value": value, "value_yf": value_yf, "adachi": adachi}
# 結果を公開ページに平文で載せられない戦略（J-Quantsのデータを使うもの）
PRIVATE = {"value"}

LABELS = {"pullback": "押し目買い", "breakout": "高値ブレイク", "gap_drift": "窓開け上昇の追随",
          "value": "割安株（低PBR）", "value_yf": "割安株（低PBR）", "adachi": "上向きの25日線の上に乗ったら買う＋業績・財務（足立武志流）", "trend_vcp": "トレンド＋収縮ブレイク（ミネルヴィニ流）",
          "qulla": "急騰株のもみ合い放れ（クラマギー流）", "bnf_reversal": "25日線乖離の逆張り・半値戻しで利確（BNF流）",
          "record_runup": "権利取りの先回り（夕凪流）", "kahanshin": "下半身の初動買い（相場師朗流）",
          "reversal": "短期リバーサル（売られすぎの反発）", "lowvol": "低ボラティリティ株",
          "sector_pullback": "強い業種の中の押し目", "quiet_volume": "出来高急増・値動き静か", "ma5_turn": "5日線の上抜けで買う押し目（株タン流）",
          "adachi_ma25": "25日線の上抜け・押し目で買い、割ったら売る（足立武志流）",
          "adachi_v2": "上向きの移動平均線の上に乗った最初の日に買い、線の2%下を割ったら売る（足立武志流・精査版）"}

# 検証で試すパラメータの組み合わせ（多すぎると「たまたま良い組」を拾うので絞っている）
GRID = {
    "pullback": {"rsi_max": [5, 10, 15], "stop_atr": [2.0, 3.0], "max_hold": [5, 10], "regime": [True, False]},
    "breakout": {"lookback": [20, 60, 120], "vol_mult": [1.5, 2.5], "trail_atr": [2.0, 3.0],
                 "max_hold": [20, 40], "regime": [True, False]},
    "gap_drift": {"gap": [0.03, 0.05], "vol_mult": [2.0, 4.0], "trail_atr": [2.0, 3.0],
                  "max_hold": [10, 20], "regime": [True, False]},
    # 調査中（既定値は本人の説明どおり。崩れないかを見るための少数の組だけ）
    "trend_vcp": {"rs_min": [70, 80], "contract": [0.5, 0.7], "exit_sma": [20, 50]},
    "qulla": {"top_pct": [0.01, 0.05], "base_range": [1.15, 1.25], "exit_sma": [10, 20]},
    "bnf_reversal": {"dev_min": [-0.20, -0.30], "retrace": [0.33, 1.0], "max_hold": [2, 5]},
    "record_runup": {"lead": [40, 50], "sell_before": [1, 10]},
    "kahanshin": {"max_hold": [3, 7]},
    "reversal": {"bottom": [0.03, 0.10], "hold": [3, 10]},
    "lowvol": {"bottom": [0.05, 0.20], "hold": [10, 40]},
    "sector_pullback": {"look": [21, 126], "top": [0.15, 0.4], "rsi_max": [5, 15]},
    "quiet_volume": {"vol_rank": [1, 5], "hold": [10, 20, 40]},
}


def build_signal(p: Panel, base: pd.DataFrame, name: str, params: dict, filters: list | None = None):
    """戦略の買いシグナルに、学習で見つけた絞り込み条件（あれば）を重ねる。"""
    sig, score, ex = {**STRATEGIES, **CANDIDATES, **FORWARD_ONLY}[name](p, base, **params)
    if filters:
        from . import features
        sig = sig & features.mask(p, filters)
    return sig, score, ex


def grid(name: str) -> list[dict]:
    g = GRID[name]
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]
