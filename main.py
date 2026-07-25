from dataloader import DataLoader
from datacleaner import DataCleaner
from eda_analysis import EDA


if __name__ == "__main__":
    print("loading dataset")
    loader = DataLoader("Telco-Customer-Churn.csv")
    
    df = loader.load()
    
    loader.preview()
    
    
    
    cleaner = DataCleaner(df)
    
    clean_df = cleaner.clean()
    
    print(clean_df.head())
    
    eda = EDA(clean_df)
    eda.generate_report()
    
    
