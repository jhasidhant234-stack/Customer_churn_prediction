
from __future__ import annotations
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,ConfusionMatrixDisplay,RocCurveDisplay

class ModelEvaluator:
    def __init__(self,trainer):
        self.trainer=trainer
        os.makedirs("plots",exist_ok=True)
        os.makedirs("reports",exist_ok=True)

    def evaluate(self):
        rows=[]
        for name,model in self.trainer.models.items():
            pred=model.predict(self.trainer.X_test)
            proba=model.predict_proba(self.trainer.X_test)[:,1] if hasattr(model,"predict_proba") else None
            row={
                "Model":name,
                "Accuracy":accuracy_score(self.trainer.y_test,pred),
                "Precision":precision_score(self.trainer.y_test,pred),
                "Recall":recall_score(self.trainer.y_test,pred),
                "F1":f1_score(self.trainer.y_test,pred),
                "ROC_AUC":roc_auc_score(self.trainer.y_test,proba) if proba is not None else None
            }
            rows.append(row)

            fig,ax=plt.subplots(figsize=(5,4))
            ConfusionMatrixDisplay.from_predictions(self.trainer.y_test,pred,ax=ax)
            plt.title(f"{name} Confusion Matrix")
            plt.tight_layout()
            plt.savefig(f"plots/{name.lower().replace(' ','_')}_confusion_matrix.png",dpi=300)
            plt.close(fig)

            if proba is not None:
                fig,ax=plt.subplots(figsize=(5,4))
                RocCurveDisplay.from_predictions(self.trainer.y_test,proba,ax=ax)
                plt.title(f"{name} ROC Curve")
                plt.tight_layout()
                plt.savefig(f"plots/{name.lower().replace(' ','_')}_roc_curve.png",dpi=300)
                plt.close(fig)

        df=pd.DataFrame(rows).sort_values("ROC_AUC",ascending=False,na_position="last")
        df.to_csv("reports/model_comparison.csv",index=False)
        print(df)
        return df
