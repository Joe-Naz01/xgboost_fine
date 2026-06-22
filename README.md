# XGBoost Hyperparameter Tuning 

This repository demonstrates how to systematically tune **XGBoost** models to improve predictive performance. It focuses on adjusting the number of boosting rounds and performing randomized hyperparameter searches to find optimal model configurations.

##  Project Overview
Tuning an XGBoost model is critical to achieving high accuracy and preventing overfitting. This project guides you through:
1. **Boosting Rounds Analysis**: Evaluating how the number of trees (boosting iterations) impacts out-of-sample performance.
2. **Randomized Search**: Implementing `RandomizedSearchCV` to efficiently explore a wide hyperparameter space (e.g., `learning_rate`, `max_depth`, `n_estimators`) without the high computational cost of a full grid search.

##  Key Features
* **Parameter Optimization**: Fine-tuning essential parameters to reach the best bias-variance tradeoff.
* **Efficient Search Strategy**: Using `RandomizedSearchCV` to find high-performing configurations in complex search spaces.
* **Metric Benchmarking**: Using **RMSE** (Root Mean Squared Error) to evaluate regression model performance during tuning.
* **Iterative Refinement**: Building models that evolve to maximize accuracy through optimized boosting rounds.



##  Tech Stack
* **Language**: Python
* **Machine Learning**: `xgboost`, `scikit-learn`
* **Data Handling**: `pandas`, `numpy`

##  Setup & Installation

### 1. Environment Configuration
It is recommended to use a Conda or virtual environment:

```bash
# Create and activate the environment
git clone https://github.com/Joe-Naz01/xgboost_fine.git
cd xgboost_fine
jupyter notebook

conda create -n xgboost_tuning python=3.10 -y
conda activate xgboost_tuning

# Install dependencies
pip install -r requirements.txt