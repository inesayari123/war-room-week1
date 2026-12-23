
import pickle
from pathlib import Path

from xgboost import XGBRegressor
from data_prep import load_and_split_data


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


# ==========================================
# 2. MODEL TRAINING
# ==========================================

def train_and_save_model():

    # Create artifacts directory if it does not exist
    ARTIFACT_DIR.mkdir(exist_ok=True)

    # Load prepared data
    X_train, X_test, y_train, y_test = load_and_split_data()

    # Initialize XGBoost model
    model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        random_state=42
    )

    print("\nTraining XGBoost Regressor...")

    # Train the model
    model.fit(X_train, y_train)

    # Evaluate the model
    score = model.score(X_test, y_test)

    print(f"\nModel R2 Score on Test Set: {score:.4f}")

    # Save trained model
    model_path = ARTIFACT_DIR / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(model, file)

    print(f"\nModel successfully saved to: {model_path}")


# ==========================================
# 3. EXECUTION
# ==========================================

if __name__ == "__main__":
    train_and_save_model()
