import matplotlib
matplotlib.use('Agg')
from dataloader import DataLoader
from datacleaner import DataCleaner
from eda_analysis import EDA
from model import ModelTrainer
from evaluation import ModelEvaluator


if __name__ == "__main__":
    print("loading dataset")
    loader = DataLoader("Telco-Customer-Churn.csv")
    
    df = loader.load()
    
    loader.preview()
    
    cleaner = DataCleaner(df)
    
    clean_df = cleaner.clean()
    
    print(clean_df.head())
    
    print("\n--- Running EDA Analysis ---")
    eda = EDA(clean_df)
    eda.generate_report()
    
    print("\n--- Training Models ---")
    trainer = ModelTrainer(clean_df)
    trainer.prepare_data()
    trainer.train_all()
    
    print("\n--- Evaluating Models ---")
    evaluator = ModelEvaluator(trainer)
    evaluator.evaluate()
    
    print("\nPipeline executed and completed successfully!")
