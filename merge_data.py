"""
원본 기록 파일(팀별 시즌 기록 export) -> data/kbo_team_seasons.csv 변환 (merge_data.py)

사용법:
  1) 구단별 원본 CSV를 data/raw/ 폴더에 넣는다. (예: eagles2015-2026.csv, bears2015-2026.csv ...)
  2) python merge_data.py
  -> data/kbo_team_seasons.csv 생성 (model.py의 입력)

원본 파일은 헤더가 2줄(1행: 항목명, 2행: AVG/OBP/SLG 등 보조 항목명)이고
타자/투수 표에 같은 이름(R, H, HR, BB ...)이 반복되므로 순서 기준으로 구분한다.
  - 첫 번째 R  = 팀 득점(R),  두 번째 R = 팀 실점(RA)
"""
import glob
import os

import pandas as pd

RAW_DIR = "data/raw"
OUT_PATH = "data/kbo_team_seasons.csv"


def read_raw(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, dtype=str, encoding="utf-8-sig").fillna("")
    h1, h2 = raw.iloc[0].str.strip(), raw.iloc[1].str.strip()
    names, seen = [], {}
    for a, b in zip(h1, h2):
        n = b if b else a                       # 2행에 이름이 있으면 우선 사용
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}.{seen[n] - 1}")   # 중복 이름: R, R.1 ...
    df = raw.iloc[2:].reset_index(drop=True)
    df.columns = names
    return df[df["Team"] != ""]


def convert(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "team": df["Team"].str.strip(),
        "year": df["Year"],
        "wins": df["W"],
        "R": df["R"],            # 타자 표의 득점
        "RA": df["R.1"],         # 투수 표의 실점
        "AVG": df["AVG"], "OBP": df["OBP"], "SLG": df["SLG"],
        "HR": df["HR"], "SB": df["SB"],
        "E": df["E"],
        "ERA": df["ERA"], "WHIP": df["WHIP"],
    })
    for c in out.columns[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"{RAW_DIR}/ 폴더에 원본 CSV를 넣어주세요.")
    parts = []
    for f in files:
        part = convert(read_raw(f))
        print(f"[읽기] {os.path.basename(f)}: {len(part)}행, 팀 {part['team'].unique().tolist()}")
        parts.append(part)
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["team", "year"])
    bad = df[df.isna().any(axis=1)]
    if len(bad):
        print("⚠ 값이 비어있거나 숫자가 아닌 행:\n", bad.to_string())
    df = df.dropna().sort_values(["year", "team"])
    df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"[저장] {OUT_PATH}: {len(df)}행")
    print(df.groupby("year")["team"].count().to_string())


if __name__ == "__main__":
    main()
