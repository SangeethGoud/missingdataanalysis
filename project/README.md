# Missing Data Analysis using Bayesian Search and Linear Regression

A production-oriented, research-style project for profiling missing data, comparing imputation strategies, training regression models, and improving performance through Bayesian optimization.

## What this project does

- Generates or loads a dataset with controllable missingness
- Analyzes missing-value patterns with statistical summaries and visualizations
- Compares drop-row, mean, median, and iterative imputation strategies
- Trains Linear Regression, Ridge, Lasso, and Random Forest models
- Uses Optuna Bayesian search to optimize hyperparameters
- Evaluates models with MSE, RMSE, R2, and MAE
- Shows actual vs predicted outputs in a downloadable prediction table
- Serves results through a Flask API layer
- Presents the output in a lightweight dashboard

## Project Structure

- `data/` raw or uploaded datasets
- `notebooks/` exploratory notebooks
- `src/` reusable analysis, modeling, optimization, and evaluation modules
- `api/` backend application (Flask + compatibility modules)
- `frontend/` static dashboard
- `results/` generated plots and result tables

## Methodology

The pipeline creates a reproducible regression dataset when no CSV is uploaded. Missingness is injected in a controlled way so the effect of each imputation strategy can be observed clearly. Each experiment runs the same train/test split, then compares baseline and Bayesian-tuned models across multiple preprocessing strategies.

Bayesian optimization uses Optuna with a TPE sampler. For Ridge and Lasso, the search explores regularization strength and solver-related settings. For Random Forest, the search space covers tree depth and split constraints to provide a stronger non-linear baseline.

## Run Locally

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the API:

```bash
python app.py
```

4. Open the dashboard:

```text
http://127.0.0.1:8000
```

## API Endpoints

- `POST /upload` upload a Kaggle CSV and persist dataset summary metadata
- `POST /analyze` returns missingness analysis and missingness artifacts
- `POST /train` runs baseline model training for Linear/Ridge/Lasso
- `POST /optimize` runs Bayesian optimization and retrains best configuration
- `GET /results` returns latest experiment result (in-memory or MongoDB)
- `GET /health` returns service and MongoDB status

## MongoDB Setup

Set your MongoDB Atlas URI via environment variable before running:

```bash
set MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>/<db>?retryWrites=true&w=majority
```

Set a Flask session secret key as well:

```bash
set SECRET_KEY=<a-long-random-secret>
```

The backend stores dataset metadata and experiment outputs in MongoDB when available.

## Authentication

The Flask app now includes a full authentication flow backed by MongoDB:

- `GET /login` login page
- `GET /signup` signup page
- `POST /signup` create account
- `POST /login` authenticate and start session
- `GET /logout` clear session
- `GET /auth/me` current session user

Users are stored in MongoDB collection `users` with hashed passwords using bcrypt.

## Output Artifacts

The pipeline writes the following files into `results/`:

- `latest_results.csv`
- `latest_results.json`
- `missingness_heatmap.png`
- `missingness_bar.png`
- `performance_comparison.png`
- `actual_vs_predicted.png`
- `residual_distribution.png`

## Notes

- The dashboard is intentionally static and lightweight, but it is wired to live API responses.
- The code is organized so that each layer can be tested or extended independently.
- SHAP and larger model families can be added later without restructuring the project.
