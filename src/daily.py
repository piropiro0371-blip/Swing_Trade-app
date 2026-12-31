"""
毎日の判定（大引け後に実行）。

 1. 最新の株価から、各戦略の「明日の買い候補」を出す
 2. 買い候補を台帳（docs/data/ledger.json）に追記する。台帳は後から書き換えない
 3. 台帳に載ったシグナルだけを対象に、ルール通りに売買したと仮定した成績を計算する
    （＝フォワードテスト。過去データへの当てはめではなく、出した時点で未来だった判定の成績）
 4. Web画面用のデータ（docs/data/*.json）を書き出す

使い方:  python -m src.daily            （先に python -m src.data --period 2y --tag daily）
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from . import analysis, data, diagnose, earnings, features, fundamentals, journal, postmortem, private, yfund, yquality
from .engine import BENCH, Panel, simulate, stats
from .research import load_config, save_config, sid_of
from .strategies import FORWARD_ONLY, LABELS, PRIVATE, build_signal
from .universe import ROOT, load_all_listed

DOCS = os.path.join(ROOT, "docs", "data")
LEDGER = os.path.join(DOCS, "ledger.json")
MIN_FWD = 30        # フォワードの成績を判断するのに必要な決済数
MILESTONES = (30, 60, 100, 150, 200, 300, 500)
TOP_N = 10         # 画面に出す買い候補の数（戦略ごと）
QUOTE_DAYS = 60     # 保有株の売り判定用に配る終値の日数
CHART_DAYS = 120    # 銘柄の詳細に出すローソク足の日数（画面に出てくる銘柄だけ）


def _load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def clean_json(obj):
    """JSONに書けない値（欠損値・無限大）を null に置き換える"""
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean_json(obj), f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _r(x, nd=1):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def health(closed: pd.DataFrame, bt: dict) -> dict:
    """フォワードの平均損益が、バックテストの期待からどれだけずれているか。
    z は「ずれ ÷ 偶然で起こりうる幅」。-2 より小さければ、偶然とは考えにくいほど期待を下回っている。"""
    n = len(closed)
    out = {"n": n, "enough": False, "z": 0.0, "fwd_avg": None, "bt_avg": bt.get("avg_ret"),
           "status": f"判断不能（あと{max(MIN_FWD - n, 0)}件）"}
    if n == 0:
        return out
    out["fwd_avg"] = float(closed["ret"].mean())
    if n < MIN_FWD or bt.get("avg_ret") is None:
        return out
    sd = float(closed["ret"].std(ddof=1))
    z = (out["fwd_avg"] - bt["avg_ret"]) / (sd / math.sqrt(n)) if sd > 0 else 0.0
    out.update({"enough": True, "z": round(z, 2),
                "status": "期待を大きく下回る" if z < -2 else ("期待を上回る" if z > 2 else "想定の範囲内")})
    return out


def review(j: dict, sid: str, label: str, n: int, s: dict, bt: dict, hl: dict, ds: str) -> None:
    """フォワードの決済が30件・60件・100件…に達するたび、振り返りを学習ノートに1回だけ書く。"""
    done = j.setdefault("fwd_milestones", {})
    reached = max((m for m in MILESTONES if n >= m), default=0)
    if reached <= done.get(sid, 0):
        return
    done[sid] = reached
    journal.add(j, "監視", f"{label}: フォワードテスト{reached}件の振り返り",
                f"前向きの成績は 勝率{s['win_rate']:.0%}・平均損益{s['avg_ret']:+.2%}・市場平均との差{s['avg_excess']:+.2%}。"
                f"バックテストの期待は 勝率{bt.get('win_rate', 0):.0%}・平均損益{bt.get('avg_ret', 0):+.2%}。判定: {hl['status']}。",
                result=hl["status"], date=ds)


def drop_incomplete_tail(prices: pd.DataFrame) -> pd.DataFrame:
    """最新日のデータが一部の銘柄にしか無い日は判定に使わない。

    GitHubの自動実行は混雑で深夜にずれ込むことがあり、その時間帯のYahoo Financeは
    最新日の出来高が欠けた未確定のデータを返すことがある。そのまま使うと売買代金が
    計算できず「買える銘柄」が0になり、全戦略の候補が消える（2026-11-17〜20に発生）。
    """
    ok = prices[(prices["volume"] > 0) & prices["close"].notna()]
    counts = ok.groupby("date")["code"].nunique().sort_index()
    print("最新5日の、出来高がそろった銘柄数: "
          + ", ".join(f"{d:%m-%d}={n}" for d, n in counts.tail(5).items()), flush=True)
    while len(counts) > 6 and counts.iloc[-1] < 0.8 * counts.iloc[-6:-1].median():
        last = counts.index[-1]
        print(f"{last:%Y-%m-%d} はデータが未確定（{counts.iloc[-1]}銘柄のみ）のため使わない", flush=True)
        prices = prices[prices["date"] < last]
        counts = counts.iloc[:-1]
    return prices


def run() -> None:
    cfg = load_config()
    cap, lot, cost = cfg["capital"], cfg["lot"], cfg["cost_per_side"]
    slot = cap / cfg["max_positions"]
    risk_yen = cap * cfg["risk_pct"] if cfg.get("risk_pct") else None   # 1回の損切りで許す損失額
    os.makedirs(DOCS, exist_ok=True)

    prices = data.load("daily")
    # 取引時間中（15:45より前）に実行した場合、当日の値は未確定なので使わない
    now = pd.Timestamp.now(tz="Asia/Tokyo")
    if now.hour * 60 + now.minute < 15 * 60 + 45:
        prices = prices[prices["date"] < pd.Timestamp(now.date())]
    prices = drop_incomplete_tail(prices)
    p = Panel(prices)
    today = p.dates[-1]
    ds = today.strftime("%Y-%m-%d")
    meta = load_all_listed().set_index("code")
    base = p.tradable(max_price=cap / lot, min_turnover=cfg["min_turnover"])
    regime_up = bool(p.regime(200).iloc[-1])
    atr_now = p.atr(14).iloc[-1]
    close_now = p.c.iloc[-1]

    ledger = _load_json(LEDGER, {"start": ds, "signals": []})
    prev_today = _load_json(os.path.join(DOCS, "today.json"), {})
    if prev_today.get("date", "") > ds:
        # 1日に何回か実行するため、後から動いた実行が未確定のデータに当たることがある。
        # そのときは、すでに出ている新しい日の判定を古い日付で上書きしない
        print(f"{ds} は公開中の判定（{prev_today['date']}）より古いため、書き出さずに終了します", flush=True)
        return
    # --- 非公開の戦略（割安株などJ-Quants由来）の記録は、暗号化した非公開データ側に置く（src/private.py）
    priv_ids = {sid_of(x) for x in cfg.get("adopted", []) + cfg.get("watch", []) if x["name"] in PRIVATE}
    can_keep = bool(private.passphrase()) or not os.environ.get("GITHUB_ACTIONS")   # 非公開データを残せる環境か
    priv = private.load() if can_keep and priv_ids else None
    moved = [x for x in ledger["signals"] if x["strategy"] in priv_ids]
    if moved and can_keep:   # 以前は公開の台帳にあった記録を非公開側へ移す（記録は消さない）
        priv = priv or {}
        have = {(x["date"], x["code"], x["strategy"]) for x in priv.get("ledger", [])}
        priv.setdefault("ledger", []).extend(x for x in moved if (x["date"], x["code"], x["strategy"]) not in have)
        ledger["signals"] = [x for x in ledger["signals"] if x["strategy"] not in priv_ids]
        print(f"公開の台帳にあった非公開戦略の記録 {len(moved)}件を非公開データへ移しました", flush=True)
    priv_ledger = priv.setdefault("ledger", []) if priv is not None else []
    all_signals = lambda: ledger["signals"] + priv_ledger
    seen = {(x["date"], x["code"], x["strategy"]) for x in all_signals()}

    def info(code):
        m = meta.loc[code] if code in meta.index else None
        return {"code": code, "name": m["name"] if m is not None else code,
                "market": m["market"] if m is not None else "", "sector": m["sector"] if m is not None else ""}

    strategies_out = []
    cal = earnings.Calendar(today, p.dates)   # 決算直後の銘柄は売買の対象外（src/earnings.py）
    if not cal.available:
        print("決算発表日の一覧が無いため、今回は新しい買い候補を出しません（python -m src.earnings を確認）", flush=True)
    entries = [(s, True) for s in cfg.get("adopted", [])] + [(s, False) for s in cfg.get("watch", [])]
    j = journal.load()
    val = {s.get("id", s["name"]): s for s in _load_json(os.path.join(DOCS, "validation.json"), {"strategies": []})["strategies"]}
    diag = {s["id"]: s for s in _load_json(os.path.join(DOCS, "diagnosis.json"), {"strategies": []})["strategies"]}
    moves = []   # 昇格・降格（ループの後でまとめて設定に反映）
    pm = postmortem.load()   # フォワードの負けトレードの逐次分析
    if priv is not None:
        pm["cases"] += priv.get("pm_cases", [])
        pm["strategies"].update(priv.get("pm_strategies", {}))
    for spec, adopted in entries:
        name, params = spec["name"], spec["params"]
        sid = sid_of(spec)                    # 台帳や画面で戦略を区別する名前
        if sid in priv_ids and priv is None:
            print(f"[{sid}] 非公開データ（合言葉 SWING_PASSPHRASE）が無いため、この戦略は今回は扱いません", flush=True)
            continue
        filters = spec.get("filters") or []
        label = spec.get("label") or LABELS[name]
        sig, score, ex = build_signal(p, base, name, params, filters)

        # --- 明日の買い候補（今日の終値で条件を満たした銘柄をスコア順に）
        row = sig.iloc[-1]
        codes = row.index[row.to_numpy()]
        cands = sorted(codes, key=lambda c: -float(score.iloc[-1][c]) if np.isfinite(score.iloc[-1][c]) else 0)
        cand_date, carried = ds, None
        excluded = []

        def eligible(codes_):
            """決算直後（と、買う日に決算発表がある銘柄）を外す。外した銘柄は台帳の excluded に控える。"""
            if not cal.available:
                return []
            keep = []
            for c_ in codes_:
                why = cal.blocked(c_)
                if why:
                    excluded.append({"code": c_, "name": info(c_)["name"], "why": why})
                else:
                    keep.append(c_)
            return keep
        if name in FORWARD_ONLY:
            # フォワード専用の戦略: 売買の再現は台帳の記録から行う（決算データが無い環境でも追跡を続けられる）
            sig = pd.DataFrame(False, index=p.dates, columns=p.codes)
            for s in all_signals():
                d = pd.Timestamp(s["date"])
                if s["strategy"] == sid and s["code"] in sig.columns and d in sig.index:
                    sig.at[d, s["code"]] = True
            source = {"value": fundamentals, "value_yf": yfund, "adachi": yquality}[name]
            if source.load().empty:
                # 決算データが無い（GitHub上の自動実行）: 新しい候補は出さず、前回このPCで出した候補を表示し続ける
                cands = []
                saved = (priv or {}) if sid in priv_ids else prev_today
                carried = next((x for x in saved.get("strategies", []) if x.get("id") == sid), None)
            else:
                held = set(simulate(p, sig, score, ex, cost=cost, include_open=True).query("reason == 'open'")["code"])
                cands = eligible([c for c in cands if c not in held])[: spec.get("max_signals", 5)]   # 保有中と決算直後を除き、上位だけ記録
        if name not in FORWARD_ONLY:
            cands = eligible(cands)
        if sid not in priv_ids:      # 外した銘柄の控え（後で、除外が良かったかを確かめるため。成績には入れない）
            have = {(x["date"], x["code"], x["strategy"]) for x in ledger.get("excluded", [])}
            ledger.setdefault("excluded", []).extend(
                {"date": ds, "code": x["code"], "strategy": sid, "why": x["why"]}
                for x in excluded if (ds, x["code"], sid) not in have)
        n_cands = len(cands)
        cand_out = []
        for rank, code in enumerate(cands, 1):
            c, a = float(close_now[code]), float(atr_now[code])
            key = (ds, code, sid)
            if key not in seen:
                (priv_ledger if sid in priv_ids else ledger["signals"]).append(
                    {"date": ds, "code": code, "strategy": sid, "rank": rank, "close": _r(c), "adopted": adopted})
                seen.add(key)
            if rank <= TOP_N:
                stop_w = ex.stop_atr * a                      # 買値から損切りまでの値幅（1株あたり）
                by_slot = int(slot // (c * lot)) * lot        # 1銘柄の枠で買える株数
                by_risk = int(risk_yen // (stop_w * lot)) * lot if risk_yen and stop_w > 0 else by_slot
                shares = min(by_slot, by_risk)                # 損切り時の損失が上限に収まる株数
                skip = "" if shares > 0 else ("1銘柄の枠を超過" if by_slot == 0 else "損失上限を超過")
                cand_out.append({**info(code), "rank": rank, "close": _r(c), "atr": _r(a, 2), "next_earnings": cal.next_date(code),
                                 "stop": _r(c - ex.stop_atr * a), "stop_pct": _r(-ex.stop_atr * a / c * 100),
                                 "shares": shares, "amount": round(shares * c),
                                 "affordable": shares > 0, "skip": skip,
                                 "loss_if_stop": round(shares * stop_w), "score": _r(float(score.iloc[-1][code]), 2),
                                 "vol_ratio": _r(float(p.v.iloc[-1][code] / p.vol_avg(20).iloc[-1][code]), 1),
                                 "ret1": _r(float(p.ret(1).iloc[-1][code]) * 100)})

        # --- フォワードテスト: 台帳に載ったシグナルだけをルール通りに売買したと仮定
        # 売買の再現には台帳のシグナルだけを使う。計算し直した全期間のシグナルを使うと、台帳に無い前日の
        # シグナルで「保有中」とみなされ、台帳の取引が捨てられる。どれが捨てられるかがデータの範囲で日ごとに
        # 変わり、決済の件数が揺れていた（2026-12-29 に発見。3542 の -13.95% などが消えていた）。
        led = {(s["date"], s["code"]): s for s in all_signals() if s["strategy"] == sid}
        fsig = pd.DataFrame(False, index=p.dates, columns=p.codes)
        for d_, c_ in led:
            if c_ in fsig.columns and pd.Timestamp(d_) in fsig.index:
                fsig.at[pd.Timestamp(d_), c_] = True
        tr = simulate(p, fsig, score, ex, cost=cost, include_open=True)
        tr["key"] = list(zip(pd.to_datetime(tr["signal_date"]).dt.strftime("%Y-%m-%d"), tr["code"])) if len(tr) else []
        fwd = tr[tr["key"].isin(led.keys())].copy()
        fwd["rank"] = [led[k]["rank"] for k in fwd["key"]]
        if carried:
            cand_out, n_cands, cand_date = carried.get("candidates", []), carried.get("n_candidates", 0), carried.get("cand_date")
        closed = fwd[fwd["reason"] != "open"]
        top = closed[closed["rank"] <= cfg["max_positions"]]

        def size(entry, risk_frac, why=False):
            """今の資金管理のルールで買える株数（1銘柄の枠と、損切り時の損失の上限の両方に収まる数）"""
            by_slot = int(slot // (entry * lot)) * lot
            stop_w = entry * risk_frac
            by_risk = int(risk_yen // (stop_w * lot)) * lot if risk_yen and stop_w > 0 else by_slot
            n = max(min(by_slot, by_risk), 0)
            if why:
                return n, "" if n else ("1銘柄の枠を超過" if by_slot == 0 else "損失上限を超過")
            return n

        def trade_row(t):
            cur = float(close_now[t.code])
            is_open = t.reason == "open"
            r = (cur / t.entry - 1) if is_open else t.ret
            sh, why = size(float(t.entry), float(t.risk), why=True)
            return {**info(t.code), "rank": int(t.rank), "signal_date": t.signal_date.strftime("%Y-%m-%d"),
                    "entry_date": t.entry_date.strftime("%Y-%m-%d"), "entry": _r(t.entry),
                    "exit_date": None if is_open else t.exit_date.strftime("%Y-%m-%d"),
                    "exit": None if is_open else _r(t.exit),
                    "ret": _r((cur / t.entry - 1) * 100 if is_open else t.ret * 100, 2),
                    "hold": int(t.hold), "reason": "保有中" if is_open else t.reason,
                    "close": _r(cur), "stop": _r(t.stop_now) if is_open else None,
                    "sell_tomorrow": t.pending if is_open and t.pending else "",
                    "shares": sh, "yen": round(sh * float(t.entry) * r) if sh else None,   # 損益の金額（コスト差引後。ルールで買えないなら None）
                    "skip": why, "yen100": round(lot * float(t.entry) * r)}                # 100株で買った場合の損益の金額（参考）

        open_rows = [trade_row(t) for t in fwd[fwd["reason"] == "open"].itertuples()]
        closed_rows = [trade_row(t) for t in closed.sort_values("exit_date", ascending=False).head(200).itertuples()]
        s_all, s_top = stats(closed), stats(top)
        # 損益の合計金額（各シグナルを、資金管理のルールどおりの株数で1回ずつ買ったと仮定）
        yen_of = lambda df: int(sum(size(float(t.entry), float(t.risk)) * float(t.entry) * t.ret for t in df.itertuples()))
        s_all["yen"], s_top["yen"] = yen_of(closed), yen_of(top)
        yen100 = lambda df: int(sum(lot * float(t.entry) * t.ret for t in df.itertuples()))
        s_all["yen100"], s_top["yen100"] = yen100(closed), yen100(top)

        # --- 監視: フォワードの成績がバックテストの期待と合っているか
        bt = val.get(sid, {}).get("all", {})
        hl = health(closed, bt)
        passed_bt = bool(spec.get("passed_backtest"))
        if adopted and hl["enough"] and (s_all["avg_ret"] <= 0 or hl["z"] < -2):
            moves.append((spec, "demote", hl))
        elif (not adopted and passed_bt and not spec.get("demoted") and hl["enough"]
              and s_all["avg_ret"] > 0 and s_all["avg_excess"] > 0 and hl["z"] >= -2):
            moves.append((spec, "promote", hl))
        stage = "採用中" if adopted else ("フォワード確認中" if passed_bt and not spec.get("demoted") else "検証中")

        # --- フォワード結果の原因分析（30件たまったら特徴ごとにも分解する）
        fdiag = {"reasons": diagnose.by_reason(closed) if len(closed) else [], "buckets": None, "findings": []}
        edges = diag.get(name, {}).get("edges")
        if len(closed) >= MIN_FWD and edges:
            fc = features.at_trades(p, closed)
            fdiag["buckets"] = diagnose.buckets(fc, edges)
            fdiag["findings"] = diagnose.findings(label, s_all, fdiag["reasons"], {}, None)
        review(j, sid, label, len(closed), s_all, bt, hl, ds)
        # --- 新しく決済された負けトレードを1件ずつ分析し、偏りがあれば研究リストに仮説として登録
        pm_sum = postmortem.run(p, sid, name, label, closed, diag.get(name), name in FORWARD_ONLY, j, ds, pm)

        strategies_out.append({
            "id": sid, "name": name, "label": label, "adopted": adopted, "stage": stage, "params": params,
            "filters_text": [features.describe(f) for f in filters], "health": hl, "diag": fdiag,
            "exit": {"stop_atr": ex.stop_atr, "trail_atr": ex.trail_atr, "target_atr": ex.target_atr,
                     "exit_above_sma": ex.exit_above_sma, "exit_below_sma": ex.exit_below_sma,
                     "max_hold": ex.max_hold},
            "regime_required": bool(params.get("regime", False)),
            "n_candidates": n_cands, "candidates": cand_out,
            "forward_only": name in FORWARD_ONLY, "cand_date": cand_date, "postmortem": pm_sum,
            "excluded": excluded[:30], "n_excluded": len(excluded), "earnings_ok": cal.available,
            "open": open_rows, "closed": closed_rows,
            "forward": {"all": {k: v for k, v in s_all.items() if k != "yearly"},
                        "top": {k: v for k, v in s_top.items() if k != "yearly"}},
        })
        print(f"[{sid}] {stage} 候補 {n_cands} / 仮想保有 {len(open_rows)} / 決済済み {len(closed)} / {hl['status']}",
              flush=True)

    # --- 昇格・降格を設定ファイルと学習ノートに反映（画面への反映は次回の実行から）
    for spec, kind, hl in moves:
        label = spec.get("label") or LABELS[spec["name"]]
        if kind == "promote":
            cfg["watch"].remove(spec)
            cfg["adopted"].append(spec)
            spec["promoted"] = ds
            journal.add(j, "監視", f"{label} を採用に昇格",
                        f"バックテスト合格に加え、フォワードテスト{hl['n']}件で平均損益{hl['fwd_avg']:+.2%}・"
                        "市場平均との差もプラスを確認した。", result="採用", date=ds)
        else:
            cfg["adopted"].remove(spec)
            cfg["watch"].append(spec)
            spec["demoted"], spec["demoted_by"] = ds, "forward"
            journal.add(j, "監視", f"{label} を採用から外した",
                        f"フォワードテスト{hl['n']}件の平均損益が{hl['fwd_avg']:+.2%}で、バックテストの期待"
                        f"{hl['bt_avg']:+.2%}を大きく下回った（ずれの大きさ z={hl['z']:.1f}）。",
                        ["過去データで合格したルールでも、実際の相場で通用しなくなることがある。原因を調べ直すまで買いシグナルは参考扱い。"],
                        result="降格", date=ds)
        print(f"[{sid_of(spec)}] {'昇格' if kind == 'promote' else '降格'}", flush=True)
    if moves:
        save_config(cfg)
    journal.save(j)
    # 公開分と非公開分（J-Quants由来の戦略）に分ける。非公開分は暗号化したファイルにだけ書く
    pub_strats = [x for x in strategies_out if x["id"] not in priv_ids]
    prv_strats = [x for x in strategies_out if x["id"] in priv_ids]
    pm_pub = {**pm, "cases": [c for c in pm["cases"] if c["strategy"] not in priv_ids],
              "strategies": {k: v for k, v in pm["strategies"].items() if k not in priv_ids}}
    postmortem.save(pm_pub)
    _dump(LEDGER, ledger)

    b = p.c[BENCH].dropna()
    _dump(os.path.join(DOCS, "today.json"), {
        "date": ds, "generated": pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M"),
        "forward_start": ledger["start"], "capital": cap, "max_positions": cfg["max_positions"],
        "slot": slot, "lot": lot, "risk_pct": cfg.get("risk_pct"), "risk_yen": risk_yen,
        "regime": {"up": regime_up, "topix_etf": _r(float(b.iloc[-1])),
                   "sma200": _r(float(b.rolling(200).mean().iloc[-1])),
                   "ret20": _r(float(b.iloc[-1] / b.iloc[-21] - 1) * 100)},
        "n_tradable": int(base.iloc[-1].sum()), "strategies": pub_strats,
        # 非公開の戦略があることだけを知らせる（中身は private.enc。合言葉を入れた端末だけが表示する）
        # 暗号化ファイルが無い（合言葉を使わない運用）ときは空にして、画面に入力欄を出さない
        "private": ([{"id": x["id"], "label": x["label"]} for x in prv_strats] or
                    [{"id": i, "label": LABELS.get(i, i)} for i in sorted(priv_ids)])
                   if os.path.exists(private.ENC) else [],
    })

    # --- 保有株の売り判定用: 銘柄ごとの直近の終値・ATR・5日移動平均
    tail = p.c.iloc[-QUOTE_DAYS:]
    sma5 = p.sma(5).iloc[-1]
    snap = analysis.snapshot(p)   # 銘柄の詳細に出すテクニカル指標（株価と出来高だけから計算。決算データは使わない）
    quotes = {}
    for code in p.codes:
        if code == BENCH or not np.isfinite(close_now[code]):
            continue
        s = tail[code]
        m = info(code)
        quotes[code] = {"e": cal.next_date(code), "n": m["name"], "m": m["market"], "g": m["sector"], "c": [_r(x) for x in s.to_numpy()],
                        "a": _r(float(atr_now[code]), 2), "s5": _r(float(sma5[code])),
                        "k": [_r(float(snap.at[code, k]), 2) for k in analysis.SNAP_COLS]}
    _dump(os.path.join(DOCS, "quotes.json"),
          {"dates": [d.strftime("%Y-%m-%d") for d in tail.index], "cols": analysis.SNAP_COLS, "q": quotes})

    # --- 銘柄の詳細に出すローソク足（買い候補・仮想保有・最近の決済・負けの分析に出てくる銘柄だけ）
    win = slice(-CHART_DAYS, None)
    s25, s75 = p.sma(25).iloc[win], p.sma(75).iloc[win]
    chart_dates = [d.strftime("%Y-%m-%d") for d in p.dates[win]]

    def chart_set(strats, cases):
        show = []
        for so in strats:
            show += [c["code"] for c in so["candidates"]] + [t["code"] for t in so["open"]] + [t["code"] for t in so["closed"][:20]]
        show += [c["code"] for c in cases[-20:]]
        out = {}
        for code in dict.fromkeys(show):
            if code not in p.codes:
                continue
            out[code] = {"o": [_r(x) for x in p.o[code].iloc[win]], "h": [_r(x) for x in p.h[code].iloc[win]],
                         "l": [_r(x) for x in p.l[code].iloc[win]], "c": [_r(x) for x in p.c[code].iloc[win]],
                         "v": [None if not np.isfinite(x) else int(x) for x in p.v[code].iloc[win]],
                         "s25": [_r(x) for x in s25[code]], "s75": [_r(x) for x in s75[code]]}
        return out

    _dump(os.path.join(DOCS, "charts.json"), {"dates": chart_dates, "s": chart_set(pub_strats, pm_pub["cases"])})
    if priv is not None:
        pm_prv = [c for c in pm["cases"] if c["strategy"] in priv_ids]
        bundle = clean_json({"date": ds, "ledger": priv_ledger, "strategies": prv_strats, "chart_dates": chart_dates,
                             "charts": chart_set(prv_strats, pm_prv), "pm_cases": pm_prv,
                             "pm_strategies": {k: v for k, v in pm["strategies"].items() if k in priv_ids}})
        enc = private.save(bundle)
        print("非公開データを" + ("暗号化して docs/data/private.enc に保存しました" if enc
                               else "PCの控え（data/private/bundle.json）にだけ保存しました（合言葉が未設定）"), flush=True)
    print(f"{ds} 分を書き出しました（地合い: {'上昇基調' if regime_up else '下落基調'}）")


if __name__ == "__main__":
    run()
