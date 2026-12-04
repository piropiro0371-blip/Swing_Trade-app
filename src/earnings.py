"""
決算発表日の取得と「決算直後は売買しない」の判定（2026-12-04 ユーザーの指示）。

決算直後の値動きは速く、翌朝の寄り付きで買う使い方ではついていけないため、売買の対象外にする。
 - 除外: 買いシグナルの日が、決算発表日から AFTER 営業日以内（発表日当日を含む）
 - 除外: 買う日（シグナルの翌営業日）に決算発表が予定されている（持った直後に決算の値動きになる）

出典は日本取引所グループ（JPX）の「決算発表予定日一覧」（公式のExcel。自動取得を断っていないページ）。
予定日なので、会社が日付を変えた場合はずれることがある。決算以外の発表（業績修正だけ等）は含まない。
JPXのページは古い一覧を消していくので、取得するたびに data/cache/earnings.parquet に足していく。

使い方:  python -m src.earnings
"""

from __future__ import annotations

import io
import os
import re

import numpy as np
import pandas as pd
import requests

from .universe import ROOT

PAGE = "https://www.jpx.co.jp/listing/event-schedules/financial-announcement/index.html"
PATH = os.path.join(ROOT, "data", "cache", "earnings.parquet")
AFTER = 5          # 発表日から何営業日後までを「決算直後」とするか
KEEP_DAYS = 400


def load() -> pd.DataFrame:
    if not os.path.exists(PATH):
        return pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]")})
    return pd.read_parquet(PATH)


def parse(content: bytes) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(content), header=None, dtype=str)
    date = pd.to_datetime(raw[0], errors="coerce", format="mixed")
    code = raw[1].fillna("").str.strip()
    ok = date.notna() & code.str.match(r"^[0-9][0-9A-Z]{3}$")
    return pd.DataFrame({"code": code[ok], "date": date[ok].dt.normalize()})


def refresh() -> None:
    head = {"User-Agent": "Mozilla/5.0"}
    page = requests.get(PAGE, headers=head, timeout=60)
    page.raise_for_status()
    links = sorted(set(re.findall(r'href="(/listing/event-schedules/financial-announcement/[^"]+\.xlsx)"', page.text)))
    if not links:
        raise RuntimeError("JPXのページに一覧ファイルが見つかりません（ページの作りが変わった可能性）")
    parts = [load()]
    for url in links:
        r = requests.get("https://www.jpx.co.jp" + url, headers=head, timeout=120)
        r.raise_for_status()
        parts.append(parse(r.content))
    df = pd.concat(parts, ignore_index=True).drop_duplicates()
    df = df[df["date"] >= pd.Timestamp.now().normalize() - pd.Timedelta(days=KEEP_DAYS)]
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    df.to_parquet(PATH, index=False)
    print(f"決算発表日 {len(df)}件を保存（一覧ファイル {len(links)}本、{df['date'].min():%Y-%m-%d}〜{df['date'].max():%Y-%m-%d}）")


class Calendar:
    """ある日を基準に、銘柄ごとの「決算直後か」「次の発表予定日」を答える。"""

    def __init__(self, today: pd.Timestamp, trading_days: pd.DatetimeIndex, table: pd.DataFrame | None = None):
        t = load() if table is None else table
        self.today = pd.Timestamp(today).normalize()
        past = t[(t["date"] <= self.today) & (t["date"] > self.today - pd.Timedelta(days=120))]
        # 直近4か月の発表が1件も無ければ、取得できていないとみなす
        self.available = len(past) > 0
        self.by_code = {c: sorted(g["date"]) for c, g in t.groupby("code")}
        days = trading_days[trading_days <= self.today]
        self.first_recent = days[-(AFTER + 1)]      # この日以降に発表があれば「直後」
        self.prev = days[-(AFTER + 2)]              # その1つ前の営業日（休日の発表を拾うため）
        self.buy_day = pd.Timestamp(np.busday_offset(self.today.date(), 1, roll="backward"))

    def blocked(self, code: str) -> str:
        """売買の対象外なら理由（画面に出す短い文）、対象なら空文字。"""
        for d in self.by_code.get(code, []):
            if self.prev < d <= self.today:
                return f"決算直後（{d:%m/%d}発表）"
            if self.today < d <= self.buy_day:
                return f"買う日に決算発表予定（{d:%m/%d}）"
        return ""

    def next_date(self, code: str) -> str | None:
        for d in self.by_code.get(code, []):
            if d > self.today:
                return f"{d:%Y-%m-%d}"
        return None


if __name__ == "__main__":
    refresh()
