"""
割安株の候補づくりに使う1株あたりの指標（1株純資産・予想外の分割を避けるための分割日・配当）を Yahoo Finance から取る。

J-Quantsの規約では分析結果を第三者へ継続的に配信できないため、公開ページに出す割安株は Yahoo Finance の値で作る
（2026-12-04 に切り替え。約150銘柄の突き合わせで、PBRはJ-Quantsとの比の中央値0.98・±15%以内が9割。
 Yahooで0.6未満の銘柄はJ-Quantsでも全て0.6未満だった。分割した銘柄は一部が2倍以上ずれるため、直近半年に分割した銘柄は使わない）。

1銘柄ずつの取得で時間がかかる（約1,700銘柄で10分ほど）ので、data/cache/yfund.parquet に保存し、
REFRESH_DAYS 日たつまで使い回す。株価は毎日変わるので、PBRは毎日の終値から計算し直す。

使い方:  python -m src.yfund            （古くなっていれば取り直す）
         python -m src.yfund --force    （必ず取り直す）
"""

from __future__ import annotations

import os
import sys
import time

import pandas as pd

from .universe import ROOT, load_universe, to_ticker

PATH = os.path.join(ROOT, "data", "cache", "yfund.parquet")
REFRESH_DAYS = 7
MIN_OK = 0.8          # 取得できた銘柄の割合がこれ未満なら、取得失敗とみなして前回の保存分を残す
COLS = ["bps", "div", "last_split", "fetched"]


def load() -> pd.DataFrame:
    """コードを見出しにした表。保存分が無ければ空の表。"""
    if not os.path.exists(PATH):
        return pd.DataFrame(columns=COLS)
    return pd.read_parquet(PATH).set_index("code")


def age_days() -> float | None:
    d = load()
    if d.empty:
        return None
    return (pd.Timestamp.now() - pd.Timestamp(d["fetched"].max())).total_seconds() / 86400


def fetch(codes: list[str]) -> pd.DataFrame:
    import yfinance as yf
    rows, errors, now = [], 0, pd.Timestamp.now()
    for n, code in enumerate(codes, 1):
        try:
            i = yf.Ticker(to_ticker(code)).info
            split = i.get("lastSplitDate")
            rows.append({"code": code, "bps": i.get("bookValue"), "div": i.get("dividendRate"),
                         "last_split": pd.to_datetime(split, unit="s") if split else pd.NaT, "fetched": now})
            errors = 0
        except Exception:
            errors += 1
            if errors >= 30:      # 続けて失敗するのは取得元の制限。無理に続けない
                print("続けて取得に失敗したため中断します", flush=True)
                break
            time.sleep(2)
        if n % 200 == 0:
            print(f"  {n}/{len(codes)} 銘柄処理済み", flush=True)
    df = pd.DataFrame(rows, columns=["code"] + COLS)
    for c in ("bps", "div"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def run(force: bool = False) -> None:
    a = age_days()
    if not force and a is not None and a < REFRESH_DAYS:
        print(f"保存済みの指標を使います（取得から{a:.1f}日）")
        return
    codes = load_universe()["code"].astype(str).tolist()
    df = fetch(codes)
    ok = df["bps"].notna().sum() / max(len(codes), 1)
    if ok < MIN_OK:
        print(f"取得できた割合が{ok:.0%}と低いため、保存しません（前回の分を使います）")
        return
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    df.to_parquet(PATH, index=False)
    print(f"{len(df)} 銘柄を保存（1株純資産を取得できた割合 {ok:.0%}）")


if __name__ == "__main__":
    run(force="--force" in sys.argv)
