
# War Room Week 1 — End-to-End MLOps Pipeline

An end-to-end MLOps project for California Housing price prediction using **XGBoost**, **MLflow**, **Docker**, and **GitHub Actions**.

## Project Overview

This project implements a reproducible machine learning pipeline that automatically:

- Downloads and prepares the California Housing dataset.
- Splits the data into training and testing sets.
- Trains an XGBoost regression model.
- Evaluates the model using the R² score.
- Tracks parameters, metrics, and model artifacts with MLflow.
- Saves the trained model for future use.
- Runs inside Docker to ensure environment portability.
- Uses GitHub Actions to automate testing.

## Tech Stack

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- XGBoost
- MLflow
- Pytest
- Docker and Docker Compose
- GitHub Actions

## Prerequisites

You only need:

- [Git](https://git-scm.com/downloads)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)

**Python does not need to be installed on your computer.** It is included in the Docker image.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/inesayari123/war-room-week1.git
cd war-room-week1
```

### 2. Build and run the project

```bash
docker compose up --build
```

Docker automatically builds the image, installs the required Python dependencies, downloads the dataset if necessary, and executes the training pipeline.

### 3. Expected result

The training process displays the model evaluation score:

```text
Training complete | R2 Score: 0.7747 | Saved to: /app/artifacts/model.pkl
```

The container exits with code `0` when execution completes successfully. This is expected behavior.

## Data and Artifact Persistence

Docker Compose uses three named volumes to preserve generated files:

| Volume | Purpose |
|---|---|
| `dataset_data` | Stores the California Housing dataset |
| `model_data` | Stores the trained model |
| `mlflow_data` | Stores MLflow tracking data |

The files remain available even after the training container stops.

## Useful Docker Commands

Check container status:

```bash
docker compose ps -a
```

View logs:

```bash
docker compose logs
```

Stop and remove the container and network while preserving volumes:

```bash
docker compose down
```

Run the pipeline again:

```bash
docker compose up
```

**Important:** Avoid `docker compose down -v` if you want to preserve your stored data and MLflow history.

## Project Structure

```text
war-room-week1/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   └── train.py
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   └── test_model.py
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── constraints.txt
├── .dockerignore
└── README.md
```

## Continuous Integration

GitHub Actions automatically runs the project tests on pushes to supported branches and pull requests targeting `main`.

The CI pipeline:

1. Sets up Python 3.11.
2. Installs project dependencies.
3. Runs the test suite with Pytest.

## Model Performance

The XGBoost regression model achieved:

- **R² Score:** 0.7747
- **Evaluation:** Test dataset
- **Target:** California house values

## Reproducibility

Docker ensures that the project runs with a consistent Python environment and dependencies across different computers.

On a new computer, install Docker Desktop, clone this repository, and run `docker compose up --build`.