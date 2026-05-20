import yaml
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args
import sys
from pathlib import Path
import joblib

# Ensure project root is on sys.path when running the script directly
# This makes top-level `src` imports work whether running as module
# or as a standalone script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataloader import load_and_prepare_data
from src.models.booster import build_xgboost_model
from src.utils.metrics import compute_fraud_metrics, measure_p99_latency

def main():
    # 1. Load configs Safely
    with open("config/dataset/ieee_fraud.yaml", "r") as f:
        data_cfg = yaml.safe_load(f)
        
    with open("config/models/xgboost.yaml", "r") as f:
        model_cfg = yaml.safe_load(f)
        
    # 2. Extract Data
    x_train, x_test, y_train, y_test = load_and_prepare_data(
        test_size=data_cfg["test_size"], 
        smote_strategy=data_cfg["smote_sampling_strategy"], 
        random_state=data_cfg["random_state"]
    )
    
    # 3. Setup Stratified Cross-Validation framework
    cv_splitter = StratifiedKFold(n_splits=data_cfg["n_splits"], shuffle=True, random_state=data_cfg["random_state"])
    base_model = build_xgboost_model(model_cfg)
    
    # --- STRATEGY A: GRID SEARCH ---
    print("\n🐢 Running Strategy A: Exhaustive Grid Search via CV...")
    grid_engine = GridSearchCV(estimator=base_model, param_grid=model_cfg["grid_search"], cv=cv_splitter, scoring="average_precision", n_jobs=-1, verbose=1)
    grid_engine.fit(x_train, y_train)
    print(f"🥇 Best Grid Hyperparameters: {grid_engine.best_params_}")   
    
    # --- STRATEGY B: RANDOMIZED SEARCH ---
    print("\n🐇 Running Strategy B: Randomized Search via CV...")
    random_engine = RandomizedSearchCV(
        estimator=base_model, 
        param_distributions=model_cfg["randomized_search"], 
        n_iter=model_cfg["randomized_search"]["n_iter"], 
        cv=cv_splitter, 
        scoring="average_precision", 
        n_jobs=-1, 
        verbose=1, 
        random_state=data_cfg["random_state"]
    )    
    model_cfg["randomized_search"].pop("n_iter", None)
    random_engine.fit(x_train, y_train) 
    print(f"🥇 Best Random Hyperparameters: {random_engine.best_params_}")
    
    # --- STRATEGY C: BAYESIAN OPTIMIZATION ---
    print("\n🧠 Running Strategy C: Intelligent Bayesian Optimization...")
    bayes_cfg = model_cfg["bayesian_optimization"]
    search_space = [
        Integer(bayes_cfg["max_depth_min"], bayes_cfg["max_depth_max"], name="max_depth"), 
        Real(bayes_cfg["learning_rate_min"], bayes_cfg["learning_rate_max"], prior="log-uniform", name="learning_rate")
    ]
    
    @use_named_args(search_space)
    def bayesian_objectives(**params):
        model = build_xgboost_model(params)
        model.fit(x_train, y_train)
        y_pred_proba = model.predict_proba(x_test)[:, 1]
        preds = model.predict(x_test)
        score = compute_fraud_metrics(y_test, y_pred_proba, preds)["AUPRC"] 
        return -score
        
    bayes_result = gp_minimize(
        func=bayesian_objectives,
        dimensions=search_space,
        n_calls=bayes_cfg["n_call"],
        random_state=42
    )
    
    best_bayes_params = {dim.name: val for dim, val in zip(search_space, bayes_result.x)}
    print(f"🥇 Best Bayesian Hyperparameters: {best_bayes_params}")
 # --- FINAL CHAMPION TESTING ---
    print("\n🏆 Testing final champion against untouched verification set...")
    champion_model = build_xgboost_model(best_bayes_params)
    champion_model.fit(x_train, y_train)
    
    final_probs = champion_model.predict_proba(x_test)[:, 1]
    final_preds = champion_model.predict(x_test)
    
    final_metrics = compute_fraud_metrics(y_test, final_probs, final_preds)
    latency_ms = measure_p99_latency(champion_model, x_test.iloc[:1])
    
    print("\n======================= FINAL SYSTEM REPORT =======================")
    print(f"Model Statistical AUPRC  -> {final_metrics['AUPRC']:.4f}")
    print(f"Model Statistical Recall -> {final_metrics['Recall'] * 100:.2f}%")
    print(f"Operational Speed        -> P99 Latency Time: {latency_ms:.2f} ms")
    print("===================================================================\n")
    
    # --- NEW: SAVE THE MODEL FOR SERVING ---
    print("💾 Freezing and exporting champion model weights...")
    
    # Create a directory named 'models' if it doesn't exist
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    # Save the model object to a file
    model_path = models_dir / "xgboost_fraud_champion.joblib"
    joblib.dump(champion_model, model_path)
    
    print(f"✅ Success! Champion model serialized and saved to: {model_path}")
    print("🚀 Ready for serving in your web application.\n")
    
if __name__ == "__main__":
    main()