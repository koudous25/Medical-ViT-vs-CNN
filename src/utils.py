import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from typing import Dict, List

def calculate_metrics(y_true: List[int], y_pred: List[int], y_probs: List[float]) -> Dict[str, float]:
    """
    Computes rigorous academic metrics for binary medical classification.
    Focuses on Sensitivity (Recall) and Specificity to capture False Negative trends.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)
    
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    
    try:
        auc = roc_auc_score(y_true, y_probs)
    except ValueError:
        auc = 0.0  # Safe fallback if a validation batch lacks positive instances
        
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "sensitivity_recall": float(recall),
        "specificity": specificity,
        "f1_score": float(f1),
        "auc": float(auc)
    }
