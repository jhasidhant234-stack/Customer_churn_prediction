import pandas as pd
import numpy as np
import os



class DataLoader:
    def __init__(self,path):
        self.path = path
        self.df = None
        
    def load(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Csv does not exist at the given path{self.path}"
                )
        
        try:
            self.df = pd.read_csv(self.path)
            return self.df
        
        
        except pd.errors.EmptyDataError:
            raise ValueError("The CSV file is empty")
        
        
        except pd.errors.ParserError:
            raise ValueError("The file is corrupted")
        
        
        except Exception as e:
            raise ValueError(f"Unexpected Error: {e}")
        
    def preview(self):
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load() first.")
        
        print("Shape")
        print(self.df.shape)
        
        print("\n Info")
        print(self.df.info())
        
        print("describe")
        print(self.df.describe())
        
    
if __name__ == "__main__":
    loader = DataLoader("Telco_customer_churn.xlsx")
    loader.load()
    loader.preview()
