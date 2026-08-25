from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple, List, Any
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier


RANDOM_STATE = 42

INPUT_CSV = Path("output/df_model.csv")
ARTIFACT_DIR = Path("output/model_artifacts")
TARGET_COL = "casualty_severity"


def build_preprocessor(X_train: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X_train.select_dtypes(include=["object", "string", "bool", "category"]).columns.tolist()

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", ohe),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor, numeric_features, categorical_features


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            return [str(x) for x in preprocessor.get_feature_names_out()]
        except Exception:
            pass

    names: List[str] = []
    for name, _, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if isinstance(cols, (list, tuple)):
            names.extend([f"{name}__{c}" for c in cols])
        else:
            names.append(f"{name}__{cols}")
    return names


def extract_feature_importance(
    fitted_pipe: Any,
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    feature_names: List[str],
) -> pd.DataFrame:
    model = fitted_pipe.named_steps.get("model", None)
    if model is None:
        return pd.DataFrame(columns=["feature", "importance", "method"])

    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        n = min(len(imp), len(feature_names))
        return (
            pd.DataFrame(
                {"feature": feature_names[:n], "importance": imp[:n], "method": "feature_importances_"}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 2:
            imp = np.mean(np.abs(coef), axis=0)
        else:
            imp = np.abs(coef)
        n = min(len(imp), len(feature_names))
        return (
            pd.DataFrame({"feature": feature_names[:n], "importance": imp[:n], "method": "abs(coef)"})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    try:
        res = permutation_importance(
            fitted_pipe,
            X_ref,
            y_ref,
            scoring="f1_macro",
            n_repeats=8,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        imp = np.asarray(res.importances_mean, dtype=float)
        n = min(len(imp), len(feature_names))
        return (
            pd.DataFrame(
                {"feature": feature_names[:n], "importance": imp[:n], "method": "permutation(f1_macro)"}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
    except Exception:
        return pd.DataFrame(columns=["feature", "importance", "method"])


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing {INPUT_CSV}. Run preprocess.py first.")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = ARTIFACT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_model = pd.read_csv(INPUT_CSV)

    if TARGET_COL not in df_model.columns:
        raise KeyError(f"Target '{TARGET_COL}' not found in {INPUT_CSV.name}")

    X = df_model.drop(columns=[TARGET_COL])
    y = df_model[TARGET_COL]

    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError(
            f"Target '{TARGET_COL}' is not numeric. preprocess.py should map it to 0/1/2."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print("Train:", X_train.shape, " Test:", X_test.shape)
    print("\nTrain class distribution (normalized):\n", pd.Series(y_train).value_counts(normalize=True))

    preprocessor, numeric_features, categorical_features = build_preprocessor(X_train)
    print("\nNumeric features:", numeric_features)
    print("\nCategorical features:", categorical_features)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "roc_auc_ovr_weighted": "roc_auc_ovr_weighted",
    }

    dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    dummy_pipe = ImbPipeline(steps=[("preprocess", preprocessor), ("model", dummy)])

    cv_out_dummy = cross_validate(
        dummy_pipe,
        X_train,
        y_train,
        scoring=scoring,
        cv=cv,
        n_jobs=1,
        return_train_score=False,
    )

    results = [
        {
            "model": "Dummy (most_frequent)",
            "f1_macro_mean": float(np.mean(cv_out_dummy["test_f1_macro"])),
            "f1_macro_std": float(np.std(cv_out_dummy["test_f1_macro"])),
            "f1_weighted_mean": float(np.mean(cv_out_dummy["test_f1_weighted"])),
            "roc_auc_ovr_weighted_mean": float(np.mean(cv_out_dummy["test_roc_auc_ovr_weighted"])),
        }
    ]
    print("\nBaseline:", results[0])

    smote = SMOTE(random_state=RANDOM_STATE)

    models: Dict[str, object] = {
        "LogReg": LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
        ),
    }

    pipelines = {
        name: ImbPipeline(steps=[("preprocess", preprocessor), ("smote", smote), ("model", model)])
        for name, model in models.items()
    }

    for name, pipe in pipelines.items():
        cv_out = cross_validate(
            pipe,
            X_train,
            y_train,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            return_train_score=False,
        )
        results.append(
            {
                "model": name,
                "f1_macro_mean": float(np.mean(cv_out["test_f1_macro"])),
                "f1_macro_std": float(np.std(cv_out["test_f1_macro"])),
                "f1_weighted_mean": float(np.mean(cv_out["test_f1_weighted"])),
                "roc_auc_ovr_weighted_mean": float(np.mean(cv_out["test_roc_auc_ovr_weighted"])),
            }
        )

    results_df = pd.DataFrame(results).sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    print("\nCV Leaderboard (sorted by f1_macro_mean):\n", results_df)

    best_model_name = str(results_df.iloc[0]["model"])
    best_pipe = dummy_pipe if best_model_name.startswith("Dummy") else pipelines[best_model_name]
    print("\nBest model:", best_model_name)

    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    y_proba = None
    test_roc_auc = float("nan")
    if hasattr(best_pipe, "predict_proba"):
        y_proba = best_pipe.predict_proba(X_test)
        try:
            test_roc_auc = roc_auc_score(
                y_test,
                y_proba,
                multi_class="ovr",
                average="weighted",
            )
        except ValueError:
            test_roc_auc = float("nan")

    test_f1_macro = f1_score(y_test, y_pred, average="macro")
    test_f1_weighted = f1_score(y_test, y_pred, average="weighted")

    target_names = ["slight (0)", "serious (1)", "fatal (2)"]

    print("\nClassification Report (Test):\n")
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("Test F1 Macro:", round(float(test_f1_macro), 4))
    print("Test F1 Weighted:", round(float(test_f1_weighted), 4))
    if np.isfinite(test_roc_auc):
        print("Test ROC AUC (OvR weighted):", round(float(test_roc_auc), 4))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(values_format="d")
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    cm_path = fig_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=160)
    plt.close()

    preprocess_fitted = best_pipe.named_steps["preprocess"]
    feature_names = get_feature_names(preprocess_fitted)

    try:
        Xt = preprocess_fitted.transform(X_test)
        n_cols = Xt.shape[1]
        if len(feature_names) != n_cols:
            print(f"[WARN] Feature names ({len(feature_names)}) != transformed cols ({n_cols}). Truncating.")
            feature_names = feature_names[:n_cols]
    except Exception:
        pass

    imp_df = extract_feature_importance(best_pipe, X_test, y_test, feature_names)
    imp_path = ARTIFACT_DIR / "feature_importance.csv"
    imp_df.to_csv(imp_path, index=False)

    if not imp_df.empty:
        top = imp_df.head(20).iloc[::-1]
        plt.figure(figsize=(9, 7))
        plt.barh(top["feature"], top["importance"])
        plt.title(f"Top Feature Importances ({best_model_name})")
        plt.tight_layout()
        plt.savefig(fig_dir / "feature_importance_top.png", dpi=160)
        plt.close()

    key_confusions: List[str] = []
    labels = [0, 1, 2]
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            if t != p and cm[i, j] > 0:
                key_confusions.append(f"{t} -> {p}: {int(cm[i, j])} cases")

    key_confusions = sorted(
        key_confusions,
        key=lambda s: int(s.split(":")[1].split()[0]),
        reverse=True,
    )[:8]

    error_summary_path = ARTIFACT_DIR / "error_summary.md"
    lines = []
    lines.append("# Error Analysis Summary\n")
    lines.append(f"- Best model: `{best_model_name}`")
    lines.append(f"- Test macro-F1: {test_f1_macro:.4f}")
    lines.append(f"- Misclassification rate: {float((y_pred != y_test).mean()):.4f}\n")
    lines.append("## Key confusions (true -> pred)\n")
    if key_confusions:
        for s in key_confusions:
            lines.append(f"- {s}")
    else:
        lines.append("- No off-diagonal confusions (unlikely).")
    lines.append("\n## Notes\n")
    lines.append("- Macro-F1 is used for model selection because the target is highly imbalanced.")
    lines.append("- With very few fatal cases, per-class metrics for class 2 are unstable.\n")
    error_summary_path.write_text("\n".join(lines), encoding="utf-8")

    model_path = ARTIFACT_DIR / f"best_model_{best_model_name}.joblib"
    metrics_path = ARTIFACT_DIR / "metrics.json"
    leaderboard_path = ARTIFACT_DIR / "cv_leaderboard.csv"

    joblib.dump(best_pipe, model_path)
    results_df.to_csv(leaderboard_path, index=False)

    metrics = {
        "best_model": best_model_name,
        "test_f1_macro": float(test_f1_macro),
        "test_f1_weighted": float(test_f1_weighted),
        "test_roc_auc_ovr_weighted": float(test_roc_auc) if np.isfinite(test_roc_auc) else None,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "n_features_raw": int(X_train.shape[1]),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
