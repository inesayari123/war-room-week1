
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. DYNAMIC PATHS
# ==========================================

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"


# ==========================================
# 2. LOAD AND PREPARE DATA
# ==========================================

def load_and_split_data():
    """
    Loads the California Housing dataset,
    splits the data and scales selected features
    without data leakage.
    """

    print(f"Loading data from {DATA_PATH}...")

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # Separate features (X) and target (y)
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # Split data FIRST
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create scaler
    scaler = StandardScaler()

    # Features to scale
    features_to_scale = ["MedInc", "HouseAge"]

    # Fit and transform ONLY training data
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train.loc[:, features_to_scale] = scaler.fit_transform(
        X_train[features_to_scale]
    )

    # Transform test data using training statistics
    X_test.loc[:, features_to_scale] = scaler.transform(
        X_test[features_to_scale]
    )

    print("Data preparation completed successfully!")

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


# ==========================================
# 3. LOCAL TEST
# ==========================================

if __name__ == "__main__":

    X_tr, X_te, y_tr, y_te = load_and_split_data()

    print("\nTraining data shape:", X_tr.shape)
    print("Testing data shape:", X_te.shape)
