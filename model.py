
from __future__ import annotations
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB=True
except Exception:
    HAS_XGB=False

class ModelTrainer:
    def __init__(self, df: pd.DataFrame, target="Churn Label"):
        self.df=df.copy()
        self.target=target if target in df.columns else "Churn"
        os.makedirs("models",exist_ok=True)
        self.models={}
        self.results={}

    def prepare_data(self,test_size=0.2,random_state=42):
        cols_to_drop = [self.target]
        if "customerID" in self.df.columns:
            cols_to_drop.append("customerID")
        X=self.df.drop(columns=cols_to_drop, errors="ignore")
        y=self.df[self.target]
        if y.dtype=="object":
            y=LabelEncoder().fit_transform(y)
        cat=X.select_dtypes(include="object").columns
        num=X.select_dtypes(exclude="object").columns
        for c in cat:
            X[c]=LabelEncoder().fit_transform(X[c].astype(str))
        pre=ColumnTransformer([
            ("num",Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]),num),
            ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent"))]),cat)
        ])
        self.X_train,self.X_test,self.y_train,self.y_test=train_test_split(
            X,y,test_size=test_size,random_state=random_state,stratify=y)
        self.preprocessor=pre
        return self

    def _fit(self,name,est):
        pipe=Pipeline([("prep",self.preprocessor),("model",est)])
        pipe.fit(self.X_train,self.y_train)
        self.models[name]=pipe
        joblib.dump(pipe,f"models/{name.lower().replace(' ','_')}.pkl")

    def train_all(self):
        self._fit("Logistic Regression",LogisticRegression(max_iter=1000))
        self._fit("Decision Tree",DecisionTreeClassifier(random_state=42))
        self._fit("Random Forest",RandomForestClassifier(n_estimators=300,random_state=42))
        if HAS_XGB:
            self._fit("XGBoost",XGBClassifier(eval_metric="logloss",random_state=42))
        return self.models
