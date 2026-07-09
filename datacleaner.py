import pandas as pd


class DataCleaner:
    def __init__(self,df):
        self.df = df
        
    def remove_duplicates(self):
        self.df = self.df.drop_duplicates()
        return self.df
    
    
    def fix_datatypes(self):
        self.df["TotalCharges"] = pd.to_numeric(
                    self.df["TotalCharges"],
                    errors="coerce"
                )
        return self.df
    
    
    def handle_missing_values(self, method="drop"):
        if method == "drop":
            self.df.dropna(inplace=True)

        elif method == "mean":
            self.df.fillna(self.df.mean(numeric_only=True), inplace=True)

        elif method == "median":
            self.df.fillna(self.df.median(numeric_only=True), inplace=True)

        elif method == "mode":
            for col in self.df.columns:
                self.df[col].fillna(self.df[col].mode()[0], inplace=True)
    
    # Instead of calling each method seperately we call it all under clean()
    
    def clean(self):
        self.remove_duplicates()
        self.fix_datatypes()
        self.handle_missing_values()
        return self.df