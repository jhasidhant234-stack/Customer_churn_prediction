
"""
eda_analysis.py
Professional EDA module for IBM Telco Customer Churn Dataset.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


class EDA:
    """Exploratory Data Analysis helper."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        sns.set_style("whitegrid")

    # -----------------------------
    # Basic Information
    # -----------------------------
    def basic_info(self):
        print("=" * 70)
        print("DATASET INFORMATION")
        print("=" * 70)
        print(f"Shape: {self.df.shape}")
        print("
Columns:")
        print(self.df.columns.tolist())
        print("
Data Types:")
        print(self.df.dtypes)
        print("
Summary Statistics:")
        print(self.df.describe(include="all").T)

    def missing_values(self):
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        report = pd.DataFrame(
            {"Missing Values": missing, "Percentage": missing_pct}
        ).sort_values("Percentage", ascending=False)
        print(report[report["Missing Values"] > 0])

    def duplicate_rows(self):
        print(f"Duplicate Rows: {self.df.duplicated().sum()}")

    def feature_summary(self):
        categorical = self.df.select_dtypes(include="object").columns
        numerical = self.df.select_dtypes(exclude="object").columns

        print("\nCategorical Features")
        print("-" * 40)
        print(list(categorical))

        print("\nNumerical Features")
        print("-" * 40)
        print(list(numerical))

        print("\nUnique Values")
        print("-" * 40)
        for col in categorical:
            print(f"{col:<25} {self.df[col].nunique()}")

    # -----------------------------
    # Target Analysis
    # -----------------------------
    def churn_distribution(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"

        plt.figure(figsize=(6, 4))
        sns.countplot(data=self.df, x=target)
        plt.title("Customer Churn Distribution")
        plt.tight_layout()
        plt.show()

    def class_balance(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"
        print((self.df[target].value_counts(normalize=True) * 100).round(2))

    # -----------------------------
    # Numerical Analysis
    # -----------------------------
    def numerical_distribution(self):
        numerical = ["tenure", "Monthly Charges", "Total Charges"]
        for col in numerical:
            if col in self.df.columns:
                plt.figure(figsize=(8, 4))
                sns.histplot(self.df[col], kde=True)
                plt.title(col)
                plt.tight_layout()
                plt.show()

    def kde_plots(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"
        numerical = ["tenure", "Monthly Charges", "Total Charges"]
        for col in numerical:
            if col in self.df.columns:
                plt.figure(figsize=(8,4))
                sns.kdeplot(data=self.df, x=col, hue=target, fill=True)
                plt.title(f"{col} Distribution by Churn")
                plt.tight_layout()
                plt.show()

    def boxplots(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"
        numerical = ["tenure", "Monthly Charges", "Total Charges"]
        for col in numerical:
            if col in self.df.columns:
                plt.figure(figsize=(7,4))
                sns.boxplot(data=self.df, x=target, y=col)
                plt.title(f"{col} vs Churn")
                plt.tight_layout()
                plt.show()

    def violin_plots(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"
        for col in ["tenure", "Monthly Charges"]:
            if col in self.df.columns:
                plt.figure(figsize=(7,4))
                sns.violinplot(data=self.df, x=target, y=col)
                plt.title(f"{col} vs Churn")
                plt.tight_layout()
                plt.show()

    def outlier_detection(self):
        numerical = self.df.select_dtypes(include=np.number).columns
        for col in numerical:
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            count = ((self.df[col] < lower) | (self.df[col] > upper)).sum()
            print(f"{col}: {count} outliers")

    # -----------------------------
    # Categorical Analysis
    # -----------------------------
    def categorical_analysis(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"
        categorical = self.df.select_dtypes(include="object").columns.tolist()
        categorical = [c for c in categorical if c != target]

        for col in categorical:
            plt.figure(figsize=(8,4))
            sns.countplot(data=self.df, x=col, hue=target)
            plt.xticks(rotation=35)
            plt.title(f"{col} vs Churn")
            plt.tight_layout()
            plt.show()

    def percentage_barplots(self):
        target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"
        categorical = self.df.select_dtypes(include="object").columns.tolist()
        categorical = [c for c in categorical if c != target]

        for col in categorical:
            ct = pd.crosstab(self.df[col], self.df[target], normalize="index")
            ct.plot(kind="bar", stacked=True, figsize=(8,4))
            plt.title(f"{col} (Percentage)")
            plt.ylabel("Proportion")
            plt.xticks(rotation=35)
            plt.tight_layout()
            plt.show()

    # -----------------------------
    # Correlation
    # -----------------------------
    def correlation_matrix(self):
        plt.figure(figsize=(10,8))
        sns.heatmap(
            self.df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.show()

    def pairplot(self):
        cols = [c for c in ["tenure","Monthly Charges","Total Charges","Churn Value"] if c in self.df.columns]
        if len(cols) >= 2:
            hue = "Churn Value" if "Churn Value" in self.df.columns else None
            sns.pairplot(self.df[cols], hue=hue)
            plt.show()

    # -----------------------------
    # Generate Complete Report
    # -----------------------------
    def generate_report(self):
        print("="*70)
        print("GENERATING COMPLETE EDA REPORT")
        print("="*70)

        self.basic_info()
        self.missing_values()
        self.duplicate_rows()
        self.feature_summary()

        self.class_balance()
        self.churn_distribution()

        self.numerical_distribution()
        self.kde_plots()
        self.boxplots()
        self.violin_plots()
        self.outlier_detection()

        self.categorical_analysis()
        self.percentage_barplots()

        self.correlation_matrix()
        self.pairplot()

        print("\nEDA Completed Successfully.")
