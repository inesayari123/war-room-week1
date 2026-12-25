
import pickle
from pathlib import Path

import mlflow
import mlflow.xgboost
from xgboost import XGBRegressor
from data_prep import load_and_split_data


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


# ==========================================
# 2. MODEL TRAINING WITH MLFLOW
# ==========================================

def train_and_save_model():

    ARTIFACT_DIR.mkdir(exist_ok=True)

    # Configure MLflow tracking
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("California_Housing_XGBoost")

    # Load prepared data
    X_train, X_test, y_train, y_test = load_and_split_data()

    with mlflow.start_run():

        print("\nTraining XGBoost Regressor...")

        # Model parameters
        params = {
            "n_estimators": 100,
            "max_depth": 3,
            "random_state": 42
        }

        # Log parameters
        mlflow.log_params(params)

        # Initialize and train model
        model = XGBRegressor(**params)
        model.fit(X_train, y_train)

        # Evaluate model
        score = model.score(X_test, y_test)

        print(f"\nModel R2 Score on Test Set: {score:.4f}")

        # Log metric
        mlflow.log_metric("r2_score", score)

        # Log model in MLflow
        mlflow.xgboost.log_model(
            model,
            name="models"
        )

        # Keep the original pickle saving
        model_path = ARTIFACT_DIR / "model.pkl"

        with open(model_path, "wb") as file:
            pickle.dump(model, file)

        print(f"\nModel successfully saved to: {model_path}")
        print("\nModel and experiment successfully tracked with MLflow.")


# ==========================================
# 3. EXECUTION
# ==========================================

if __name__ == "__main__":
    train_and_save_model()
