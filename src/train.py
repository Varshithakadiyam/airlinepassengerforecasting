#trains the selected model
"""
====================================================
Module : train.py
Project: Airline Passenger Forecasting
Purpose: Train the LSTM Model
====================================================
"""
 
from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.sequence_generator import SequenceGenerator
from src.train_test_split import TimeSeriesSplit
from src.model import ModelBuilder
 
 
class ModelTrainer:
 
    def __init__(self):
 
        self.data_path = "data/airline-passengers.csv"
 
    def train(self):
 
        # ----------------------------
        # Step 1 : Load Dataset
        # ----------------------------
 
        loader = DataLoader(self.data_path)
 
        df = loader.load_data()
 
        # ----------------------------
        # Step 2 : Preprocess
        # ----------------------------
 
        preprocessor = Preprocessor()
 
        scaled_df = preprocessor.scale_data(df)
 
        # ----------------------------
        # Step 3 : Generate Sequences
        # ----------------------------
 
        generator = SequenceGenerator(sequence_length=12)
 
        X, y = generator.create_sequences(scaled_df)
 
        # ----------------------------
        # Step 4 : Train Test Split
        # ----------------------------
 
        splitter = TimeSeriesSplit(train_size=0.80)
 
        X_train, X_test, y_train, y_test = splitter.split(X, y)
 
        # ----------------------------
        # Step 5 : Build Model
        # ----------------------------
 
        builder = ModelBuilder(
            model_type="lstm",
            input_shape=(12,1)
        )
 
        model = builder.build_model()
 
        # ----------------------------
        # Step 6 : Train Model
        # ----------------------------
 
        print("\nTraining Started...\n")
 
        history = model.fit(
 
            X_train,
 
            y_train,
 
            epochs=100,
 
            batch_size=8,
 
            validation_data=(X_test,y_test),
 
            verbose=1
 
        )
 
        print("\nTraining Completed Successfully.")
 
        # ----------------------------
        # Step 7 : Save Model
        # ----------------------------
 
        model.save("models/lstm_model.keras")
 
        print("\nModel Saved Successfully.")
 
        return model, history
   
if __name__ == "__main__":
 
    trainer = ModelTrainer()
 
    model, history = trainer.train()
 
# RMSE, MAE, MSE
 
"""
====================================================
Module : evaluate.py
Project: Airline Passenger Forecasting
Purpose: Evaluate LSTM Model Performance
====================================================
"""
 
import numpy as np
 
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
 
from src.predict import Predictor
 
 
class Evaluator:
 
    """
    Evaluate model performance.
    """
 
    def __init__(self):
        pass
 
    def evaluate(self):
 
        # -----------------------------
        # Generate Predictions
        # -----------------------------
 
        predictor = Predictor()
 
        actual, predicted = predictor.predict()
 
        # -----------------------------
        # Calculate Metrics
        # -----------------------------
 
        mae = mean_absolute_error(
            actual,
            predicted
        )
 
        mse = mean_squared_error(
            actual,
            predicted
        )
 
        rmse = np.sqrt(mse)
 
        print("\nModel Evaluation")
 
        print(f"\nMAE  : {mae:.4f}")
 
        print(f"MSE  : {mse:.4f}")
 
        print(f"RMSE : {rmse:.4f}")
 
        # -----------------------------
        # Save Metrics
        # -----------------------------
 
        with open(
            "outputs/metrics.txt",
            "w"
        ) as file:
 
            file.write("Model Evaluation\n")
 
            file.write("=====================\n")
 
            file.write(f"MAE  : {mae:.4f}\n")
 
            file.write(f"MSE  : {mse:.4f}\n")
 
            file.write(f"RMSE : {rmse:.4f}\n")
 
        print("\nMetrics Saved Successfully.")
 
        return mae, mse, rmse
   
if __name__ == "__main__":
 
    evaluator = Evaluator()
 
    mae, mse, rmse = evaluator.evaluate()
 
 
 