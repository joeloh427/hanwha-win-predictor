"""
한화 이글스 2027 시즌 승수 예측기 - 응용 SW (app.py)

실행: python app.py   (먼저 python model.py 로 모델 파일 생성)
기능 1) 2027 예상 승수·승률 예측
기능 2) 포스트시즌(5강) 진출 가능성 판정
기능 3) 전력 변화 what-if 시뮬레이션
"""
import math

import joblib
import pandas as pd

MODEL_PATH = "win_model.joblib"
LABELS = {"R": "팀 득점", "RA": "팀 실점", "AVG": "팀 타율", "OBP": "팀 출루율", "SLG": "팀 장타율",
          "HR": "팀 홈런", "SB": "팀 도루", "E": "팀 실책", "ERA": "팀 평균자책점", "WHIP": "팀 WHIP"}


# ------------------------------------------------------------ 공통
def ask_number(prompt, lo, hi, default):
    while True:
        s = input(f"{prompt} (엔터={default:g}, 범위 {lo:g}~{hi:g}): ").strip()
        if s == "":
            return float(default)
        try:
            v = float(s.replace(",", ""))
        except ValueError:
            print("  숫자를 입력해주세요.")
            continue
        if lo <= v <= hi:
            return v
        print("  범위를 벗어났습니다.")


def ask_delta(prompt, lo, hi):
    while True:
        s = input(f"{prompt} (엔터=0): ").strip()
        if s == "":
            return 0.0
        try:
            v = float(s)
        except ValueError:
            print("  숫자를 입력해주세요.")
            continue
        if lo <= v <= hi:
            return v
        print(f"  {lo:g}~{hi:g} 사이로 입력해주세요.")


def get_scenario(meta):
    """2027 시즌 가정 입력. 입력하지 않은 지표는 직전 시즌 한화 기록 유지."""
    base, rng = meta["latest"], meta["ranges"]
    yr = meta["latest_year"]
    print(f"\n2027 시즌 팀 기록을 가정해 입력하세요. (기본값 = {meta['team']} {yr}시즌 기록)" if yr
          else "\n2027 시즌 팀 기록을 가정해 입력하세요. (기본값 = 리그 평균)")
    x = dict(base)
    for k in ("R", "RA"):
        lo, hi = rng[k][0] * 0.8, rng[k][1] * 1.2
        x[k] = ask_number(f"- {LABELS[k]}", lo, hi, round(base[k]))
    if input("나머지 지표(타율·ERA 등)도 직접 입력할까요? (y/N): ").strip().lower() == "y":
        for k in meta["base_features"]:
            if k in ("R", "RA"):
                continue
            lo, hi = rng[k][0] * 0.7, rng[k][1] * 1.3
            x[k] = ask_number(f"- {LABELS[k]}", lo, hi, round(base[k], 3))
    return x


def predict(pipe, meta, x):
    pyth = x["R"] ** 1.83 / (x["R"] ** 1.83 + x["RA"] ** 1.83) * meta["games"]
    row = dict(x, RD=x["R"] - x["RA"], PYTH=pyth)
    return float(pipe.predict(pd.DataFrame([row])[meta["features"]])[0])


def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def prob_at_least(pred, sigma, cutoff):
    return 1 - norm_cdf((cutoff - pred) / sigma)


# ------------------------------------------------------------ 기능 1
def feature_wins(pipe, meta):
    print("\n=== 기능 1. 2027 예상 승수·승률 ===")
    x = get_scenario(meta)
    w = predict(pipe, meta, x)
    g, err = meta["games"], meta["metrics"]["cv_rmse"]
    print(f"\n▶ 예상 승수: {w:.1f}승  (오차 범위 약 ±{err:.1f}승 → {w - err:.0f} ~ {w + err:.0f}승)")
    print(f"▶ 예상 승률: {w / g:.3f}  (144경기 기준, 무승부 제외 근사)")
    exp = 1.83                      # 피타고라스 기대승률 지수(참고용)
    pyth = x["R"] ** exp / (x["R"] ** exp + x["RA"] ** exp) * g
    print(f"▶ 참고: 피타고라스 기대승수 {pyth:.1f}승 (득점·실점만 사용)")
    if meta["latest_wins"] is not None:
        print(f"▶ {meta['latest_year']}시즌 실제 {meta['latest_wins']:.0f}승 대비 {w - meta['latest_wins']:+.1f}승")


# ------------------------------------------------------------ 기능 2
def feature_postseason(pipe, meta):
    print("\n=== 기능 2. 포스트시즌 진출 가능성 ===")
    x = get_scenario(meta)
    w = predict(pipe, meta, x)
    c = meta["cutoffs"]
    y0, y1 = meta["years"]
    print(f"\n▶ 예상 승수: {w:.1f}승")
    print(f"  (과거 {y0}~{y1}시즌 평균: 1위 {c[1]['mean']:.1f}승 / 2위 {c[2]['mean']:.1f}승 / 5위 {c[5]['mean']:.1f}승)")
    rows = [("포스트시즌(5위 이내)", 5), ("플레이오프 직행(2위 이내)", 2), ("정규시즌 1위", 1)]
    for label, k in rows:
        sigma = math.sqrt(meta["metrics"]["cv_rmse"] ** 2 + c[k]["std"] ** 2)
        p = prob_at_least(w, sigma, c[k]["mean"])
        print(f"▶ {label:<16} 가능성 약 {p * 100:4.0f}%")
    p5 = prob_at_least(w, math.sqrt(meta["metrics"]["cv_rmse"] ** 2 + c[5]["std"] ** 2), c[5]["mean"])
    verdict = ("매우 유력" if p5 >= 0.8 else "유력" if p5 >= 0.6 else "경합" if p5 >= 0.4
               else "다소 어려움" if p5 >= 0.2 else "어려움")
    print(f"▶ 종합 판정: 포스트시즌 진출 {verdict}")
    print("  ※ 모델 오차와 시즌별 순위 컷 변동을 함께 반영한 통계적 근사값입니다.")


# ------------------------------------------------------------ 기능 3
def feature_whatif(pipe, meta):
    print("\n=== 기능 3. 전력 변화 시뮬레이션 (what-if) ===")
    x = get_scenario(meta)
    base_w = predict(pipe, meta, x)
    print("\n전력 변화를 입력하세요. (예: 타선 보강으로 득점 +40, 투수진 보강으로 실점 -30, ERA -0.3)")
    dR = ask_delta("득점 변화(점)", -300, 300)
    dRA = ask_delta("실점 변화(점)", -300, 300)
    dERA = ask_delta("평균자책점 변화", -2, 2)
    y = dict(x, R=x["R"] + dR, RA=x["RA"] + dRA, ERA=max(x["ERA"] + dERA, 1.0))
    new_w = predict(pipe, meta, y)
    print(f"\n▶ 변화 전 {base_w:.1f}승 → 변화 후 {new_w:.1f}승  ({new_w - base_w:+.1f}승)")
    up = predict(pipe, meta, dict(x, R=x["R"] + 10)) - base_w
    dn = predict(pipe, meta, dict(x, RA=x["RA"] - 10)) - base_w
    print(f"▶ 민감도: 득점 +10점 ≈ {up:+.2f}승, 실점 -10점 ≈ {dn:+.2f}승")
    c5 = meta["cutoffs"][5]["mean"]
    print(f"▶ 5위 평균 컷({c5:.1f}승) 대비: 변화 전 {base_w - c5:+.1f}승, 변화 후 {new_w - c5:+.1f}승")


# ------------------------------------------------------------ 메인
def main():
    try:
        saved = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        raise SystemExit("모델 파일이 없습니다. 먼저 `python model.py` 를 실행하세요.")
    pipe, meta = saved["pipeline"], saved["meta"]
    print(f"{meta['team']} 이글스 2027 시즌 승수 예측기 "
          f"(모델: {meta['model_name']}, Test R² = {meta['metrics']['test_r2']:.3f})")
    menu = {"1": feature_wins, "2": feature_postseason, "3": feature_whatif}
    while True:
        print("\n[메뉴] 1) 예상 승수  2) 포스트시즌 가능성  3) 전력 변화 시뮬레이션  q) 종료")
        s = input("선택: ").strip().lower()
        if s == "q":
            print("종료합니다.")
            break
        if s in menu:
            menu[s](pipe, meta)
        else:
            print("1, 2, 3, q 중에서 선택해주세요.")


if __name__ == "__main__":
    main()
