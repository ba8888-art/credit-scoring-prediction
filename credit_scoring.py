"""
基于机器学习的信用评分预测 —— 复现重构版

说明：本项目是对本人 2024–2025 年课程项目「基于机器学习的信用评分预测」的复现重构，
原课程代码已遗失，此版本使用公开数据集重新实现完整流程（数据清洗 → 特征工程 →
模型对比与调参 → SMOTE 处理类别不平衡 → AUC/KS 评估），指标为本机实际运行结果。

数据集：UCI Default of Credit Card Clients（台湾信用卡客户违约数据，30,000 条，23 个特征）
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
"""

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "default of credit card clients.xls"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 数据加载与清洗
def load_and_clean() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE, header=1)
    df = df.rename(columns={"default payment next month": "TARGET"})
    df = df.drop(columns=["ID"])

    # 类别编码清洗：EDUCATION 中 0/5/6 为未定义编码，归入 4（其他）；MARRIAGE 中 0 归入 3（其他）
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


# ---------------------------------------------------------------- 特征工程
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]

    # 额度使用率：最近一期账单 / 信用额度（信用评分核心特征）
    df["UTIL"] = (df["BILL_AMT1"] / df["LIMIT_BAL"].replace(0, np.nan)).clip(-1, 2)
    # 还款率：最近一期还款额 / 上一期账单额
    df["PAY_RATIO"] = (df["PAY_AMT1"] / (df["BILL_AMT2"].abs() + 1)).clip(0, 5)
    # 逾期行为聚合
    df["DELAY_MAX"] = df[pay_cols].max(axis=1)
    df["DELAY_MEAN"] = df[pay_cols].mean(axis=1)
    df["DELAY_COUNT"] = (df[pay_cols] > 0).sum(axis=1)
    # 账单与还款趋势
    df["BILL_MEAN"] = df[bill_cols].mean(axis=1)
    df["BILL_TREND"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    df["PAY_MEAN"] = df[pay_amt_cols].mean(axis=1)
    df["BILL_STD"] = df[bill_cols].std(axis=1)
    # 整体还款比例与额度对数
    df["TOTAL_PAY_RATIO"] = (
        df[pay_amt_cols].sum(axis=1) / (df[bill_cols].abs().sum(axis=1) + 1)
    ).clip(0, 5)
    df["LIMIT_LOG"] = np.log1p(df["LIMIT_BAL"])

    df = df.fillna(df.median(numeric_only=True))
    # 还款状态本质是类别变量（-2 无消费、-1 按时、0 循环信用、1+ 逾期月数），
    # 独热编码后模型能学到不同逾期等级的非线性风险差异；逾期 4 个月以上合并为一类
    for c in pay_cols:
        df[c] = df[c].clip(upper=4).astype(int).astype(str)
    # 类别变量独热编码
    df = pd.get_dummies(
        df, columns=["SEX", "EDUCATION", "MARRIAGE"] + pay_cols, drop_first=True
    )
    return df


# ---------------------------------------------------------------- 评估指标
def ks_statistic(y_true, y_prob) -> float:
    """KS = max(TPR - FPR)，信用评分行业常用区分度指标。"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def evaluate(name, y_true, y_prob, threshold=0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "model": name,
        "AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "KS": round(ks_statistic(y_true, y_prob), 4),
        "Precision": round(float(precision_score(y_true, y_pred)), 4),
        "Recall": round(float(recall_score(y_true, y_pred)), 4),
        "F1": round(float(f1_score(y_true, y_pred)), 4),
    }


# ---------------------------------------------------------------- 主流程
def main():
    df_raw = load_and_clean()
    print(f"原始数据：{df_raw.shape[0]} 行 × {df_raw.shape[1]} 列（含目标）")
    print("目标分布（1=违约）：")
    print(df_raw["TARGET"].value_counts(normalize=True).round(4))

    df = build_features(df_raw)
    X = df.drop(columns=["TARGET"])
    y = df["TARGET"]
    print(f"特征工程后：{X.shape[1]} 个特征")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    results = {}
    probs = {}

    # ---- 0) 消融基线：仅清洗+基础独热（无特征工程）的 XGBoost 默认参数 ----
    df_base = pd.get_dummies(
        df_raw, columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True
    )
    Xb_train, Xb_test, _, _ = train_test_split(
        df_base.drop(columns=["TARGET"]),
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    base_xgb = XGBClassifier(
        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1
    )
    base_xgb.fit(Xb_train, y_train)
    base_prob = base_xgb.predict_proba(Xb_test)[:, 1]
    ablation = {
        "baseline_no_feature_engineering": evaluate("XGBoost-baseline", y_test, base_prob)
    }
    print("消融基线（无特征工程）:", ablation["baseline_no_feature_engineering"])

    # ---- 1) 逻辑回归（基线，带标准化）----
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_grid = GridSearchCV(
        lr, {"clf__C": [0.01, 0.1, 1.0]}, cv=3, scoring="roc_auc", n_jobs=-1
    )
    lr_grid.fit(X_train, y_train)
    probs["LogisticRegression"] = lr_grid.predict_proba(X_test)[:, 1]
    results["LogisticRegression"] = evaluate(
        "LogisticRegression", y_test, probs["LogisticRegression"]
    )
    print("LR best params:", lr_grid.best_params_)

    # ---- 2) 随机森林 ----
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {
            "n_estimators": [200, 400],
            "max_depth": [8, 12, None],
            "min_samples_leaf": [2, 5],
        },
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    probs["RandomForest"] = rf_grid.predict_proba(X_test)[:, 1]
    results["RandomForest"] = evaluate("RandomForest", y_test, probs["RandomForest"])
    print("RF best params:", rf_grid.best_params_)

    # ---- 3) XGBoost ----
    xgb_grid = GridSearchCV(
        XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        {
            "n_estimators": [300, 500],
            "max_depth": [3, 4, 5],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        },
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
    )
    xgb_grid.fit(X_train, y_train)
    probs["XGBoost"] = xgb_grid.predict_proba(X_test)[:, 1]
    results["XGBoost"] = evaluate("XGBoost", y_test, probs["XGBoost"])
    print("XGB best params:", xgb_grid.best_params_)

    # ---- 4) SMOTE 对比（以 XGBoost 最优参数为基准，仅对训练集过采样）----
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"SMOTE 后训练集：{X_res.shape[0]} 行，正负比 {y_res.mean():.3f}")
    xgb_smote = XGBClassifier(
        **xgb_grid.best_params_,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_smote.fit(X_res, y_res)
    probs["XGBoost+SMOTE"] = xgb_smote.predict_proba(X_test)[:, 1]
    results["XGBoost+SMOTE"] = evaluate(
        "XGBoost+SMOTE", y_test, probs["XGBoost+SMOTE"]
    )

    # ---- 汇总 ----
    summary = pd.DataFrame(results.values()).set_index("model")
    print("\n===== 模型对比（测试集，阈值 0.5）=====")
    print(summary.to_string())

    best_name = summary["AUC"].idxmax()
    best_prob = probs[best_name]
    # KS 最优阈值下的分类报告
    fpr, tpr, thr = roc_curve(y_test, best_prob)
    ks_thr = float(thr[np.argmax(tpr - fpr)])
    print(f"\n最优模型（按 AUC）：{best_name}；KS 最优阈值 = {ks_thr:.3f}")
    print(
        classification_report(
            y_test, (best_prob >= ks_thr).astype(int), target_names=["未违约", "违约"]
        )
    )

    # ---- 图表 ----
    plt.figure(figsize=(7, 5))
    for name, p in probs.items():
        f, t, _ = roc_curve(y_test, p)
        plt.plot(f, t, label=f"{name} (AUC={auc(f, t):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curves.png", dpi=150)
    plt.close()

    f, t, _ = roc_curve(y_test, best_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(thr, t, label="TPR (违约客户捕获率)")
    plt.plot(thr, f, label="FPR (好客户误报率)")
    plt.plot(thr, t - f, label="KS 曲线")
    plt.axvline(ks_thr, color="gray", linestyle="--")
    plt.xlabel("Threshold")
    plt.title(f"KS Curve — {best_name} (KS={ks_statistic(y_test, best_prob):.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ks_curve.png", dpi=150)
    plt.close()

    importances = pd.Series(
        xgb_grid.best_estimator_.feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    importances.head(15)[::-1].plot(kind="barh")
    plt.title("XGBoost Feature Importance (Top 15)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close()

    cm = confusion_matrix(y_test, (best_prob >= ks_thr).astype(int))
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xticks([0, 1], ["Pred: Good", "Pred: Default"])
    plt.yticks([0, 1], ["True: Good", "True: Default"])
    plt.title(f"Confusion Matrix — {best_name} @ KS threshold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # ---- 保存结果 ----
    out = {
        "dataset": "UCI Default of Credit Card Clients",
        "rows": int(df_raw.shape[0]),
        "raw_features": int(df_raw.shape[1] - 1),
        "engineered_features": int(X.shape[1]),
        "positive_rate": round(float(y.mean()), 4),
        "test_size": int(len(y_test)),
        "models": results,
        "ablation": ablation,
        "best_model": best_name,
        "ks_threshold": round(ks_thr, 4),
        "best_params": {
            "LogisticRegression": {k: str(v) for k, v in lr_grid.best_params_.items()},
            "RandomForest": {k: str(v) for k, v in rf_grid.best_params_.items()},
            "XGBoost": {k: str(v) for k, v in xgb_grid.best_params_.items()},
        },
        "top_features": importances.head(10).round(4).to_dict(),
    }
    (BASE / "results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n结果已保存：results.json，图表在 figures/ 目录")


if __name__ == "__main__":
    main()
