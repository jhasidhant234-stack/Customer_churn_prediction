import matplotlib.pyplot as plt
import seaborn as sns

class EDA:

    def __init__(self, df):
        self.df = df

    def churn_distribution(self):
        plt.figure(figsize=(6,4))
        sns.countplot(data=self.df, x="Churn")
        plt.title("Customer Churn Distribution")
        plt.show()

    def contract_analysis(self):
        plt.figure(figsize=(8,5))
        sns.countplot(data=self.df, x="Contract", hue="Churn")
        plt.title("Contract Type vs Churn")
        plt.show()

    def tenure_analysis(self):
        plt.figure(figsize=(8,5))
        sns.boxplot(data=self.df, x="Churn", y="tenure")
        plt.title("Tenure vs Churn")
        plt.show()

    def correlation_matrix(self):
        plt.figure(figsize=(8,6))
        sns.heatmap(self.df.corr(numeric_only=True),
                    annot=True,
                    cmap="coolwarm")
        plt.title("Correlation Matrix")
        plt.show()

    def generate_report(self):
        print("Generating EDA Report...")
        self.churn_distribution()
        self.contract_analysis()
        self.tenure_analysis()
        self.correlation_matrix()
        print("EDA Complete!")