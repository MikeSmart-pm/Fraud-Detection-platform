from xgboost import XGBClassifier

def build_xgboost_model(hyperparameters: dict):
    model = XGBClassifier(
        max_depth=hyperparameters.get("max_depth", 3),
        learning_rate=hyperparameters.get("learning_rate", 0.1),
        reg_alpha=hyperparameters.get("reg_alpha", 0),
        reg_lambda=hyperparameters.get("reg_lambda", 1),
        n_estimators=150,
        eval_metric=hyperparameters.get("eval_metric", "logloss"),
        random_state=42,
        use_label_encoder=False
    )
    return model