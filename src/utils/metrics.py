import time 
import numpy as np
from sklearn.metrics import precision_recall_curve, auc, recall_score

def compute_fraud_metrics(y_true, y_pred_proba, y_pred_binary) -> dict:
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    auprc = auc(recall, precision)
    recall_val = recall_score(y_true, y_pred_binary)
    
    metrics = {
        "AUPRC": auprc,
        "Recall": recall_val
    }
    return metrics

def measure_p99_latency(model, sample_input, runs=30) -> float:
    latencies = []
    for _ in range(runs):
        start_time = time.perf_counter()
        model.predict_proba(sample_input)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000)
        
    latencies.sort()
    p99_index = int(0.99 * len(latencies)) - 1
    if p99_index < 0:
        p99_index = 0
        
    return latencies[p99_index]