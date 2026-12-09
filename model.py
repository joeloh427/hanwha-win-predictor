"""
한화 이글스 2027 시즌 승수 예측 - 모델 생성 코드 (model.py)

KBO 팀 시즌 기록(2015~)으로 '팀 기록 -> 시즌 승수' 회귀 모델을 만든다.
실행: python model.py
입력: data/kbo_team_seasons.csv  (README.md의 수집 방법 참고)
출력: win_model.joblib (모델 + 메타정보), outputs/ (그래프, 비교표)
"""
import math
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, RepeatedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/kbo_team_seasons.csv"
OUT_DIR = "outputs"
MODEL_PATH = "win_model.joblib"
SEED = 42
MIN_YEAR = 2015          # 10개 구단·144경기 체제
TARGET_TEAM = "한화"

REQUIRED = ["team", "year", "wins", "R", "RA", "AVG", "OBP", "SLG", "HR", "SB", "E", "ERA", "WHIP"]
BASE_FEATURES = ["R", "RA", "AVG", "OBP", "SLG", "HR", "SB", "E", "ERA", "WHIP"]
FEATURES = BASE_FEATURES + ["RD", "PYTH"]   # 파생 변수: RD=득실차(R-RA), PYTH=피타고라스 기대승수
TEST_SEASONS = 3         # 가장 최근 3개 시즌을 테스트용으로 분리 (시간 기준 분할)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RD"] = df["R"] - df["RA"]
    df["PYTH"] = df["R"] ** 1.83 / (df["R"] ** 1.83 + df["RA"] ** 1.83) * 144
    return df


# ------------------------------------------------------------ 1. 수집/로드
def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise SystemExit(f"{DATA_PATH} 파일이 없습니다. README.md의 '데이터 수집' 항목을 참고하세요.")
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV에 필요한 컬럼이 없습니다: {missing}")
    return df


# ------------------------------------------------------------ 2. 전처리
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()
    df["team"] = df["team"].astype(str).str.strip()
    for c in REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")       # 문자/빈칸 -> NaN
    df = df.dropna(subset=REQUIRED).drop_duplicates(subset=["team", "year"])
    df = df[df["year"] >= MIN_YEAR]
    df = df[df["wins"].between(20, 110) & df["ERA"].between(1.5, 8) & df["AVG"].between(0.2, 0.35)]
    df["year"] = df["year"].astype(int)
    df = add_derived(df)
    print(f"[전처리] {n0}행 -> {len(df)}행, {df['year'].min()}~{df['year'].max()}시즌, 팀 {df['team'].nunique()}개")
    if len(df) < 60:
        print("⚠ 데이터가 매우 적습니다. 시즌/팀을 더 수집하세요.")
    return df.reset_index(drop=True)


def eda_plots(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].hist(df["wins"], bins=15); ax[0].set_title("Wins distribution")
    ax[1].scatter(df["RD"], df["wins"], s=14); ax[1].set_xlabel("Run differential (R-RA)")
    ax[1].set_ylabel("Wins"); ax[1].set_title("Run differential vs Wins")
    corr = df[FEATURES + ["wins"]].corr()
    im = ax[2].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax[2].set_xticks(range(len(corr))); ax[2].set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax[2].set_yticks(range(len(corr))); ax[2].set_yticklabels(corr.columns, fontsize=7)
    ax[2].set_title("Correlation"); fig.colorbar(im, ax=ax[2], fraction=0.046)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/eda.png", dpi=120); plt.close()
    print("[EDA] wins와 상관계수 상위:\n", corr["wins"].drop("wins").sort_values(ascending=False).round(3).to_string())


# ------------------------------------------------------------ 3. 모델링
def make_pipe(reg) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def candidates():
    """(이름, 기본 모델, 튜닝용 하이퍼파라미터 격자)"""
    return {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"reg__alpha": [0.01, 0.1, 1, 10, 30, 100]}),
        "ElasticNet": (ElasticNet(max_iter=50000),
                       {"reg__alpha": [0.001, 0.01, 0.1, 1], "reg__l1_ratio": [0.1, 0.5, 0.9]}),
        "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=1),
                         {"reg__n_estimators": [200, 400], "reg__max_depth": [3, 5, None],
                          "reg__min_samples_leaf": [1, 3, 5]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=SEED),
                             {"reg__n_estimators": [100, 200], "reg__max_depth": [2, 3],
                              "reg__learning_rate": [0.03, 0.05, 0.1], "reg__subsample": [0.8, 1.0]}),
    }


def compare_and_tune(X_train, y_train):
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)   # 데이터가 적어 반복 교차검증
    rows, best_name, best_est, best_score = [], None, None, -np.inf
    for name, (reg, grid) in candidates().items():
        base = cross_val_score(make_pipe(reg), X_train, y_train, cv=cv, scoring="r2").mean()
        gs = GridSearchCV(make_pipe(reg), grid or {}, cv=cv, scoring="r2", n_jobs=1).fit(X_train, y_train)
        rows.append({"algorithm": name, "cv_r2_default": base, "cv_r2_tuned": gs.best_score_,
                     "best_params": {k.replace("reg__", ""): v for k, v in gs.best_params_.items()}})
        print(f"[비교] {name:17s} 기본 {base:.4f} -> 튜닝 {gs.best_score_:.4f}  {gs.best_params_}")
        if gs.best_score_ > best_score:
            best_name, best_est, best_score = name, gs.best_estimator_, gs.best_score_
    table = pd.DataFrame(rows).sort_values("cv_r2_tuned", ascending=False)
    return best_name, best_est, table


# ------------------------------------------------------------ 4. 평가
def random_holdout_r2(model, X, y, n=30):
    """랜덤 8:2 분할을 n번 반복한 Test R2 (단일 분할 점수가 얼마나 흔들리는지 확인)"""
    scores = []
    for seed in range(n):
        a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed)
        scores.append(r2_score(d, clone(model).fit(a, c).predict(b)))
    return float(np.mean(scores)), float(np.min(scores)), float(np.max(scores))


def evaluate(model, X_train, y_train, X_test, y_test, X_all, y_all) -> dict:
    pred = model.predict(X_test)
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    cv_pred = cross_val_predict(model, X_all, y_all, cv=5)
    m = {
        "test_r2": r2_score(y_test, pred),
        "test_mae": mean_absolute_error(y_test, pred),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "train_r2": r2_score(y_train, model.predict(X_train)),
        "cv_r2": float(cross_val_score(model, X_all, y_all, cv=cv, scoring="r2").mean()),
        "cv_rmse": float(np.sqrt(mean_squared_error(y_all, cv_pred))),   # 예측 불확실성 추정에 사용
    }
    m["rand_r2_mean"], m["rand_r2_min"], m["rand_r2_max"] = random_holdout_r2(model, X_all, y_all)
    print(f"[평가] 랜덤 8:2 분할 30회 Test R2 평균={m['rand_r2_mean']:.4f} (최소 {m['rand_r2_min']:.3f} ~ 최대 {m['rand_r2_max']:.3f})")
    print(f"[평가] Test R2={m['test_r2']:.4f}  MAE={m['test_mae']:.2f}승  RMSE={m['test_rmse']:.2f}승 "
          f"| Train R2={m['train_r2']:.4f} | 전체 CV R2={m['cv_r2']:.4f}")
    plt.figure(figsize=(5.2, 5.2))
    plt.scatter(y_all, cv_pred, s=14)
    lim = [y_all.min() - 3, y_all.max() + 3]
    plt.plot(lim, lim, "r--"); plt.xlabel("Actual wins"); plt.ylabel("Predicted wins (CV)")
    plt.title(f"CV R2 = {m['cv_r2']:.3f}"); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/pred_vs_actual.png", dpi=120); plt.close()
    return m


def importance_plot(model, X, y):
    r = permutation_importance(model, X, y, n_repeats=20, random_state=SEED, scoring="r2")
    s = pd.Series(r.importances_mean, index=X.columns).sort_values()
    s.plot.barh(figsize=(6, 4.5), title="Permutation importance (R2 drop)")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120); plt.close()
    print("[중요도]\n", s.sort_values(ascending=False).round(4).to_string())


# ------------------------------------------------------------ 5. 메타정보
def build_meta(df: pd.DataFrame, metrics: dict, best_name: str) -> dict:
    # 시즌별 순위 컷: 1위/2위/5위(포스트시즌 마지노선)의 승수
    cut = {k: [] for k in (1, 2, 5)}
    for _, g in df.groupby("year"):
        w = g["wins"].sort_values(ascending=False).to_list()
        for k in cut:
            if len(w) >= k:
                cut[k].append(w[k - 1])
    cutoffs = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "min": min(v), "max": max(v)}
               for k, v in cut.items()}
    team_df = df[df["team"] == TARGET_TEAM].sort_values("year")
    if team_df.empty:
        print(f"⚠ '{TARGET_TEAM}' 데이터가 없어 리그 평균을 기본값으로 사용합니다.")
        latest, latest_year, latest_wins = df[BASE_FEATURES].mean().to_dict(), None, None
    else:
        last = team_df.iloc[-1]
        latest = {f: float(last[f]) for f in BASE_FEATURES}
        latest_year, latest_wins = int(last["year"]), float(last["wins"])
    return {
        "model_name": best_name, "metrics": metrics, "features": FEATURES, "base_features": BASE_FEATURES,
        "team": TARGET_TEAM, "latest": latest, "latest_year": latest_year, "latest_wins": latest_wins,
        "ranges": {f: [float(df[f].min()), float(df[f].max())] for f in BASE_FEATURES},
        "cutoffs": cutoffs, "games": 144, "years": [int(df["year"].min()), int(df["year"].max())],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = preprocess(load_data())
    eda_plots(df)
    X, y = df[FEATURES], df["wins"]
    # 다음 시즌을 예측하는 모델이므로 과거로 학습하고 최근 시즌으로 평가한다 (시간 기준 분할)
    last = df["year"].max()
    is_test = df["year"] > last - TEST_SEASONS
    X_train, X_test, y_train, y_test = X[~is_test], X[is_test], y[~is_test], y[is_test]
    print(f"[분할] 학습 {df.loc[~is_test, 'year'].min()}~{last - TEST_SEASONS} ({len(X_train)}행) / "
          f"테스트 {last - TEST_SEASONS + 1}~{last} ({len(X_test)}행)")

    best_name, best, table = compare_and_tune(X_train, y_train)
    table.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
    print(f"[선정] 최종 알고리즘: {best_name}")
    metrics = evaluate(best, X_train, y_train, X_test, y_test, X, y)
    if metrics["test_r2"] < 0.8:
        print("⚠ Test R2가 0.8 미만입니다. 데이터(시즌 수)/변수/튜닝 범위를 점검하세요.")
    importance_plot(best, X, y)

    best.fit(X, y)       # 데이터가 적으므로 배포용 모델은 전체 데이터로 재학습
    joblib.dump({"pipeline": best, "meta": build_meta(df, metrics, best_name)}, MODEL_PATH)
    print(f"[저장] {MODEL_PATH}")


if __name__ == "__main__":
    main()
