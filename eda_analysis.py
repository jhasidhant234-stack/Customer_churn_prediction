
"""
eda_analysis.py
Professional Exploratory Data Analysis (EDA) Module
Author: Sidhant Jha

Features
--------
✓ Dataset information
✓ Missing value analysis
✓ Duplicate analysis
✓ Feature summary
✓ Class balance
✓ Churn distribution
✓ Numerical distributions
✓ KDE plots
✓ Boxplots
✓ Violin plots
✓ Outlier detection
✓ Categorical countplots
✓ Percentage bar plots
✓ Correlation heatmap
✓ Pairplot
✓ Automatically creates plots/ folder
✓ Automatically saves every figure
"""

from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")


class EDA:

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        sns.set_style("whitegrid")

        self.plot_dir = "plots"
        os.makedirs(self.plot_dir, exist_ok=True)

        self.target = "Churn Label" if "Churn Label" in self.df.columns else "Churn"

    def save_plot(self, filename: str):
        path = os.path.join(self.plot_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved -> {path}")
        plt.show()
        plt.close()

    # --------------------- BASIC INFO ---------------------

    def basic_info(self):
        print("=" * 70)
        print("DATASET INFORMATION")
        print("=" * 70)
        print(f"Shape : {self.df.shape}")
        print("\nColumns")
        print(self.df.columns.tolist())
        print("\nData Types")
        print(self.df.dtypes)
        print("\nSummary Statistics")
        print(self.df.describe(include="all").T)

    def missing_values(self):
        missing = self.df.isnull().sum()
        pct = (missing / len(self.df) * 100).round(2)
        report = pd.DataFrame({
            "Missing Values": missing,
            "Percentage": pct
        }).sort_values("Percentage", ascending=False)
        print("\nMissing Value Report")
        print(report[report["Missing Values"] > 0])

    def duplicate_rows(self):
        print(f"\nDuplicate Rows : {self.df.duplicated().sum()}")

    def feature_summary(self):
        cat = self.df.select_dtypes(include="object").columns
        num = self.df.select_dtypes(exclude="object").columns

        print("\nCategorical Features")
        print(list(cat))

        print("\nNumerical Features")
        print(list(num))

        print("\nUnique Values")
        for c in cat:
            print(f"{c:<25}{self.df[c].nunique()}")

    # --------------------- TARGET ---------------------

    def class_balance(self):
        print("\nClass Balance (%)")
        print((self.df[self.target].value_counts(normalize=True) * 100).round(2))

    def churn_distribution(self):
        plt.figure(figsize=(6,4))
        sns.countplot(data=self.df, x=self.target)
        plt.title("Customer Churn Distribution")
        plt.tight_layout()
        self.save_plot("churn_distribution.png")

    # --------------------- NUMERICAL ---------------------

    def numerical_distribution(self):
        cols = ["tenure","MonthlyCharges","TotalCharges"]
        for col in cols:
            if col in self.df.columns:
                plt.figure(figsize=(8,4))
                sns.histplot(self.df[col], kde=True)
                plt.title(f"{col} Distribution")
                plt.tight_layout()
                self.save_plot(col.lower().replace(" ","_")+"_distribution.png")

    def kde_plots(self):
        cols = ["tenure","MonthlyCharges","TotalCharges"]
        for col in cols:
            if col in self.df.columns:
                plt.figure(figsize=(8,4))
                sns.kdeplot(data=self.df, x=col, hue=self.target, fill=True)
                plt.title(f"{col} KDE")
                plt.tight_layout()
                self.save_plot(col.lower().replace(" ","_")+"_kde.png")

    def boxplots(self):
        cols = ["tenure","MonthlyCharges","TotalCharges"]
        for col in cols:
            if col in self.df.columns:
                plt.figure(figsize=(7,4))
                sns.boxplot(data=self.df, x=self.target, y=col)
                plt.title(f"{col} vs {self.target}")
                plt.tight_layout()
                self.save_plot(col.lower().replace(" ","_")+"_boxplot.png")

    def violin_plots(self):
        cols = ["tenure","MonthlyCharges"]
        for col in cols:
            if col in self.df.columns:
                plt.figure(figsize=(7,4))
                sns.violinplot(data=self.df, x=self.target, y=col)
                plt.title(f"{col} vs {self.target}")
                plt.tight_layout()
                self.save_plot(col.lower().replace(" ","_")+"_violin.png")

    def outlier_detection(self):
        print("\nOutlier Report")
        numeric = self.df.select_dtypes(include=np.number).columns
        for col in numeric:
            q1 = self.df[col].quantile(.25)
            q3 = self.df[col].quantile(.75)
            iqr = q3-q1
            lower = q1-1.5*iqr
            upper = q3+1.5*iqr
            count=((self.df[col]<lower)|(self.df[col]>upper)).sum()
            print(f"{col:<25}{count}")

    # --------------------- CATEGORICAL ---------------------

    def categorical_analysis(self):
        cat = self.df.select_dtypes(include="object").columns.tolist()
        cat=[c for c in cat if c!=self.target and c.lower()!="customerid" and self.df[c].nunique()<=20]

        for col in cat:
            plt.figure(figsize=(9,4))
            sns.countplot(data=self.df,x=col,hue=self.target)
            plt.xticks(rotation=35,ha="right")
            plt.title(f"{col} vs {self.target}")
            plt.tight_layout()
            self.save_plot(col.lower().replace(" ","_")+"_vs_churn.png")

    def percentage_barplots(self):
        cat = self.df.select_dtypes(include="object").columns.tolist()
        cat=[c for c in cat if c!=self.target and c.lower()!="customerid" and self.df[c].nunique()<=20]

        for col in cat:
            ct=pd.crosstab(self.df[col],self.df[self.target],normalize="index")
            ax=ct.plot(kind="bar",stacked=True,figsize=(9,4))
            ax.set_ylabel("Percentage")
            plt.xticks(rotation=35,ha="right")
            plt.title(f"{col} Percentage Distribution")
            plt.tight_layout()
            self.save_plot(col.lower().replace(" ","_")+"_percentage.png")

    # --------------------- CORRELATION ---------------------

    def correlation_matrix(self):
        plt.figure(figsize=(10,8))
        sns.heatmap(
            self.df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        self.save_plot("correlation_heatmap.png")

    def pairplot(self):
        cols=[c for c in ["tenure","MonthlyCharges","TotalCharges",self.target] if c in self.df.columns]
        if len(cols)>=2:
            hue=self.target if self.target in cols else None
            g=sns.pairplot(self.df[cols],hue=hue)
            g.savefig(os.path.join(self.plot_dir,"pairplot.png"),dpi=300,bbox_inches="tight")
            print("Saved -> plots/pairplot.png")
            plt.close("all")

    # --------------------- REPORT ---------------------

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
