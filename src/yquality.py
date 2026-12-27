"""
足立武志流（フォワード専用の戦略 adachi）の「業績・財務の条件」に使う指標を Yahoo Finance から取る（2026-12-27）。

約1,700銘柄すべてを毎週取ると時間がかかるので、値動きの条件（25日線の上抜け）を満たした銘柄だけを、その日に取りに行く。
取った値は data/cache/yquality.parquet に保存し、REFRESH_DAYS 日たつまで使い回す（決算は3か月ごとなので十分）。
公開ページには、この値（銘柄ごとの数字）は出さない。条件を満たしたかどうかだけを使う。

条件（動画「失敗を減らす12のコツ」などに沿って、結果を見る前に固定）:
  自己資本比率（自己資本÷総資産）50%以上 ／ 営業キャッシュフローがプラス ／ 黒字で実績PER 8倍以上（低すぎるPERは避ける）／
  配当利回り6%以下（高すぎる利回りは避ける）／ 売上と利益が前年同期より伸びている（Yahooの revenueGrowth・earningsGrowth）

使い方:  python -m src.yquality 7203 6758   （指定した銘柄を取り、条件の判定を表示する。確認用）
"""

from __future__ import annotations

import os
import sys
import time

import pandas as pd

from .universe import ROOT, to_ticker

PATH = os.path.join(ROOT, "data", "cache", "yquality.parquet")
REFRESH_DAYS = 30
COLS = ["code", "eq_ratio", "ocf", "eps", "per", "div_yield", "rev_g", "earn_g", "fetched"]
RULES_TEXT = ["自己資本比率50%以上", "営業キャッシュフローがプラス", "黒字で実績PER8倍以上",
              "配当利回り6%以下", "売上と利益が前年同期より増えている"]


def load() -> pd.DataFrame:
    if not os.path.exists(PATH):
        return pd.DataFrame(columns=COLS).set_index("code")
    return pd.read_parquet(PATH).set_index("code")


def _fetch_one(code: str) -> dict:
    import yfinance as yf
    t = yf.Ticker(to_ticker(code))
    i = t.info
    eq_ratio = None
    try:
        bs = t.balance_sheet
        eq = next((bs.loc[k].dropna().iloc[0] for k in ("Common Stock Equity", "Stockholders Equity") if k in bs.index), None)
        ta = bs.loc["Total Assets"].dropna().iloc[0] if "Total Assets" in bs.index else None
        if eq is not None and ta:
            eq_ratio = float(eq) / float(ta)
    except Exception:
        pass
    price, eps = i.get("currentPrice") or i.get("regularMarketPrice"), i.get("trailingEps")
    per = price / eps if price and eps and eps > 0 else None
    dy = (i.get("dividendRate") or 0) / price if price else None
    return {"code": code, "eq_ratio": eq_ratio, "ocf": i.get("operatingCashflow"), "eps": eps, "per": per,
            "div_yield": dy, "rev_g": i.get("revenueGrowth"), "earn_g": i.get("earningsGrowth"),
            "fetched": pd.Timestamp.now()}


def ensure(codes: list[str]) -> pd.DataFrame:
    """codes のうち、保存分が無いか古い銘柄だけを取り直して保存し、表を返す。取れなかった銘柄は表に入らない。"""
    have = load()
    now = pd.Timestamp.now()
    fresh = have.index[(now - pd.to_datetime(have["fetched"])).dt.days < REFRESH_DAYS] if len(have) else []
    need = [c for c in codes if c not in set(fresh)]
    rows, errors = [], 0
    for c in need:
        try:
            rows.append(_fetch_one(c))
            errors = 0
        except Exception:
            errors += 1
            if errors >= 10:
                print("業績・財務の指標が続けて取れないため、取得を中断します", flush=True)
                break
            time.sleep(2)
    if rows:
        new = pd.DataFrame(rows, columns=COLS).set_index("code")
        out = pd.concat([have.drop(index=[c for c in new.index if c in have.index]), new])
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        out.reset_index().to_parquet(PATH, index=False)
        have = out
    return have


def passes(f: pd.DataFrame) -> pd.Series:
    """銘柄ごとに、業績・財務の条件をすべて満たすか（値が取れていない条件は「満たさない」とみなす）。"""
    if f.empty:
        return pd.Series(dtype=bool)
    num = lambda k: pd.to_numeric(f[k], errors="coerce")
    return ((num("eq_ratio") >= 0.5) & (num("ocf") > 0) & (num("eps") > 0) & (num("per") >= 8)
            & (num("div_yield").fillna(0) <= 0.06) & (num("rev_g") > 0) & (num("earn_g") > 0)).fillna(False)


if __name__ == "__main__":
    codes = sys.argv[1:] or ["7203"]
    f = ensure(codes).reindex(codes)
    print(pd.concat([f.drop(columns="fetched"), passes(f).rename("合格")], axis=1).to_string())
