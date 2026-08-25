from __future__ import annotations
from pathlib import Path
from typing import List
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_td(df_model: pd.DataFrame, target_col: str, out_dir: Path) -> None:
    plt.figure(figsize=(6, 4))
    order = df_model[target_col].value_counts().index
    sns.countplot(data=df_model, x=target_col, order=order)
    plt.title("Casualty Severity")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_dir / "casualty_severity.png", dpi=160)
    plt.close()


def plot_histogram(df_model: pd.DataFrame, numeric_cols: List[str], out_dir: Path) -> None:
    for col in numeric_cols:
        if col not in df_model.columns:
            continue
        plt.figure(figsize=(7, 4))
        plt.hist(df_model[col].dropna(), bins=30)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(out_dir / f"hist_{col}.png", dpi=160)
        plt.close()


def plot_box(df_model: pd.DataFrame, target_col: str, cols: List[str], out_dir: Path) -> None:
    for col in cols:
        if col not in df_model.columns:
            continue
        plt.figure(figsize=(8, 4))
        sns.boxplot(data=df_model, x=target_col, y=col)
        plt.title(f"{col} vs {target_col}")
        plt.tight_layout()
        plt.savefig(out_dir / f"boxplot_{col}_vs_target.png", dpi=160)
        plt.close()


def plot_sbars(df_model: pd.DataFrame, target_col: str, cat_cols: List[str], out_dir: Path) -> None:
    for col in cat_cols:
        if col not in df_model.columns:
            continue

        ct = pd.crosstab(df_model[col].astype(str), df_model[target_col].astype(str), normalize="index")
        if ct.shape[0] > 25:
            top_idx = df_model[col].astype(str).value_counts().head(25).index
            ct = ct.loc[top_idx]

        ct.plot(kind="bar", stacked=True, figsize=(10, 5))
        plt.title(f"{col} vs {target_col} (Stacked Proportions)")
        plt.ylabel("Proportion")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / f"stacked_{col}_vs_target.png", dpi=160)
        plt.close()

def main():
    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_model_path = out_dir / "df_model.csv"

    df_model = pd.read_csv(df_model_path)
    target_col = "casualty_severity" if "casualty_severity" in df_model.columns else "Casualty Severity"

    plot_td(df_model, target_col, out_dir)

    candidate_num = [
        "age_of_casualty",
        "number_of_vehicles",
        "hour",
        "adverse_condition_score",
        "Age of Casualty",
        "Number of Vehicles",
    ]
    num_cols = [c for c in candidate_num if c in df_model.columns]
    plot_histogram(df_model, num_cols, out_dir)
    plot_box(df_model, target_col, num_cols, out_dir)

    candidate_cat = [
        "sex_of_casualty",
        "casualty_type",
        "1st_road_class",
        "road_type",
        "lighting_conditions",
        "weather_conditions",
        "road_surface",
        "day_period",
        "Sex of Casualty",
        "Casualty Type",
        "1st Road Class",
        "Road Type",
        "Lighting Conditions",
        "Weather Conditions",
        "Road Surface",
    ]
    cat_cols = [c for c in candidate_cat if c in df_model.columns]
    plot_sbars(df_model, target_col, cat_cols, out_dir)


if __name__ == "__main__":
    main()