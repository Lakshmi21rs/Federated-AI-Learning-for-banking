"""
Model Evaluation Metrics for Fraud Detection
===========================================

This module provides comprehensive evaluation metrics
specifically designed for fraud detection systems.

Key Features:
- Standard classification metrics
- Fraud-specific metrics (precision, recall at high confidence)
- ROC curves and AUC scores
- Confusion matrix analysis
- Performance comparison across federated clients
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
from typing import Dict, List, Tuple, Optional
import logging

from ..utils.logging_config import setup_logging

logger = setup_logging('model_evaluation')

class FraudDetectionEvaluator:
    """
    Comprehensive evaluation suite for fraud detection models.
    
    Provides detailed analysis of model performance with
    emphasis on fraud detection specific metrics.
    """
    
    def __init__(self):
        self.evaluation_history = []
    
    def evaluate_model(
        self,
        model: torch.nn.Module,
        data_loader: torch.utils.data.DataLoader,
        device: torch.device,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained PyTorch model
            data_loader: Test data loader
            device: Computing device (CPU/GPU)
            threshold: Classification threshold
            
        Returns:
            Dictionary of evaluation metrics
        """
        model.eval()
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        with torch.no_grad():
            for data, labels in data_loader:
                data, labels = data.to(device), labels.to(device)
                
                # Get predictions
                outputs = model(data)
                probabilities = outputs.cpu().numpy().flatten()
                predictions = (probabilities > threshold).astype(int)
                
                all_predictions.extend(predictions)
                all_probabilities.extend(probabilities)
                all_labels.extend(labels.cpu().numpy())
        
        # Convert to numpy arrays
        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)
        y_prob = np.array(all_probabilities)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_true, y_pred, y_prob)
        
        # Store evaluation results
        self.evaluation_history.append({
            'timestamp': np.datetime64('now'),
            'metrics': metrics,
            'threshold': threshold
        })
        
        logger.info(f"Model evaluation completed - Accuracy: {metrics['accuracy']:.4f}, "
                   f"F1: {metrics['f1_score']:.4f}, AUC: {metrics['auc_score']:.4f}")
        
        return metrics
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Returns:
            Dictionary containing all evaluation metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC scores
        try:
            metrics['auc_score'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['auc_score'] = 0.0
        
        # Confusion matrix components
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics['true_positives'] = int(tp)
        metrics['false_positives'] = int(fp)
        metrics['true_negatives'] = int(tn)
        metrics['false_negatives'] = int(fn)
        
        # Derived metrics
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        # Fraud detection specific metrics
        metrics['fraud_detection_rate'] = metrics['recall']  # Same as recall
        metrics['false_alarm_rate'] = metrics['false_positive_rate']
        
        # Cost-sensitive metrics (assuming fraud costs 100x more than false alarm)
        cost_fp = 1  # Cost of false positive
        cost_fn = 100  # Cost of false negative
        total_cost = (fp * cost_fp) + (fn * cost_fn)
        metrics['total_cost'] = total_cost
        metrics['cost_per_sample'] = total_cost / len(y_true)
        
        return metrics
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confusion matrix for fraud detection results.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Optional path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Legitimate', 'Fraud'],
            yticklabels=['Legitimate', 'Fraud']
        )
        plt.title('Fraud Detection Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot ROC curve for model performance analysis.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            save_path: Optional path to save the plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        auc_score = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Fraud Detection')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot precision-recall curve for imbalanced dataset analysis.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            save_path: Optional path to save the plot
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, linewidth=2, label='Precision-Recall Curve')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Fraud Detection')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_evaluation_report(
        self,
        metrics: Dict[str, float],
        client_id: str = "unknown"
    ) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            metrics: Evaluation metrics dictionary
            client_id: Identifier for the client
            
        Returns:
            Formatted evaluation report string
        """
        report = f"""
FRAUD DETECTION MODEL EVALUATION REPORT
======================================
Client: {client_id}
Evaluation Date: {np.datetime64('now')}

OVERALL PERFORMANCE
------------------
Accuracy:          {metrics['accuracy']:.4f}
Precision:         {metrics['precision']:.4f}
Recall:           {metrics['recall']:.4f}
F1-Score:         {metrics['f1_score']:.4f}
AUC Score:        {metrics['auc_score']:.4f}

CONFUSION MATRIX
---------------
True Positives:   {metrics['true_positives']}
False Positives:  {metrics['false_positives']}
True Negatives:   {metrics['true_negatives']}
False Negatives:  {metrics['false_negatives']}

FRAUD-SPECIFIC METRICS
---------------------
Fraud Detection Rate: {metrics['fraud_detection_rate']:.4f}
False Alarm Rate:     {metrics['false_alarm_rate']:.4f}
Specificity:          {metrics['specificity']:.4f}

COST ANALYSIS
-------------
Total Cost:           {metrics['total_cost']:.2f}
Cost per Sample:      {metrics['cost_per_sample']:.4f}

RECOMMENDATIONS
--------------
"""
        
        # Add recommendations based on metrics
        if metrics['precision'] < 0.8:
            report += "- Consider adjusting classification threshold to reduce false positives\n"
        
        if metrics['recall'] < 0.7:
            report += "- Model may be missing fraud cases - consider data augmentation\n"
        
        if metrics['auc_score'] < 0.9:
            report += "- Overall model performance could be improved with more training data\n"
        
        if metrics['false_alarm_rate'] > 0.05:
            report += "- High false alarm rate may impact user experience\n"
        
        return report
    
    def compare_clients(
        self,
        client_metrics: Dict[str, Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Compare performance across federated clients.
        
        Args:
            client_metrics: Dictionary mapping client IDs to their metrics
            
        Returns:
            Aggregated performance statistics
        """
        if not client_metrics:
            return {}
        
        # Aggregate metrics across clients
        aggregated = {}
        metric_names = list(client_metrics.values())[0].keys()
        
        for metric in metric_names:
            values = [client_metrics[client][metric] for client in client_metrics]
            aggregated[f'{metric}_mean'] = np.mean(values)
            aggregated[f'{metric}_std'] = np.std(values)
            aggregated[f'{metric}_min'] = np.min(values)
            aggregated[f'{metric}_max'] = np.max(values)
        
        logger.info(f"Performance comparison completed across {len(client_metrics)} clients")
        
        return aggregated