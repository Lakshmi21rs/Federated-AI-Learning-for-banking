# """
# Poisoning Detection Module
# ==========================

# Detects and mitigates potential data/model poisoning attacks
# in federated learning using anomaly detection and gradient analysis.
# """

# import numpy as np
# from loguru import logger
# from sklearn.ensemble import IsolationForest


# class PoisoningDetection:
#     """
#     Detects malicious model updates using anomaly detection.
#     Supports:
#       - Gradient norm anomaly detection
#       - Isolation Forest model to detect outliers
#     """

#     def __init__(self, contamination: float = 0.1):
#         """
#         :param contamination: Estimated proportion of poisoned clients.
#         """
#         self.model = IsolationForest(contamination=contamination, random_state=42)
#         self.is_fitted = False
#         logger.info(f"PoisoningDetection initialized with contamination={contamination}")

#     def fit(self, gradients):
#         """
#         Fit Isolation Forest on benign-looking gradients.
#         :param gradients: List or np.ndarray of client gradients (each flattened vector).
#         """
#         gradients = np.array(gradients)
#         self.model.fit(gradients)
#         self.is_fitted = True
#         logger.info("Poisoning detection model fitted on gradients")

#     def detect(self, gradients):
#         """
#         Detect poisoned clients using fitted model.
#         :param gradients: List or np.ndarray of client gradients (each flattened vector).
#         :return: mask (list of booleans) - True if clean, False if suspicious.
#         """
#         if not self.is_fitted:
#             logger.warning("Detection called before fitting; assuming all clean")
#             return [True] * len(gradients)

#         gradients = np.array(gradients)
#         preds = self.model.predict(gradients)
#         clean_mask = preds == 1  # 1 = normal, -1 = anomaly
#         n_suspicious = np.sum(~clean_mask)
#         logger.info(f"Poisoning detection: {n_suspicious} suspicious updates detected")
#         return clean_mask

#     def filter_gradients(self, gradients):
#         """
#         Return only gradients classified as clean.
#         """
#         clean_mask = self.detect(gradients)
#         filtered = [g for g, clean in zip(gradients, clean_mask) if clean]
#         logger.info(f"Filtered {len(gradients) - len(filtered)} poisoned gradients")
#         return filtered


# # Optional test
# if __name__ == "__main__":
#     pd = PoisoningDetection()
#     benign = [np.random.normal(0, 1, 100) for _ in range(8)]
#     poison = [np.random.normal(5, 1, 100) for _ in range(2)]
#     gradients = benign + poison

#     pd.fit(benign)
#     clean_mask = pd.detect(gradients)
#     print("Clean mask:", clean_mask)



"""
Poisoning Attack Detection Module
=================================

Detects and mitigates data/model poisoning attacks in federated learning.

Features:
- Anomaly detection on model updates
- Statistical and distance-based metrics
- Threshold-based flagging of suspicious clients
- Adaptive thresholding
"""

import numpy as np
import logging
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ..utils.logging_config import setup_logging

logger = setup_logging("poison_detection")


class PoisoningDetection:
    """
    Detects poisoning or anomalous model updates from clients.
    """

    def __init__(self, threshold: float = 0.1, contamination: float = 0.05):
        """
        Initialize the poisoning detection module.

        Args:
            threshold (float): Minimum distance threshold to flag anomaly.
            contamination (float): Expected proportion of outliers in data.
        """
        self.threshold = threshold
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.detector = IsolationForest(
            contamination=self.contamination,
            random_state=42
        )
        self.last_detected_anomalies = []
        logger.info(f"PoisoningDetection initialized | threshold={threshold}, contamination={contamination}")

    def fit(self, model_updates: np.ndarray):
        """
        Fit the anomaly detector on recent model updates.

        Args:
            model_updates (np.ndarray): Flattened model weight updates from clients.
        """
        if len(model_updates.shape) == 1:
            model_updates = model_updates.reshape(-1, 1)

        scaled = self.scaler.fit_transform(model_updates)
        self.detector.fit(scaled)
        logger.info("Poisoning detector trained on current round updates")

    def detect(self, model_updates: np.ndarray) -> list:
        """
        Detect anomalies among client updates.

        Args:
            model_updates (np.ndarray): Flattened model updates from clients.

        Returns:
            list: Indices of suspicious (potentially poisoned) clients.
        """
        if len(model_updates.shape) == 1:
            model_updates = model_updates.reshape(-1, 1)

        scaled = self.scaler.transform(model_updates)
        predictions = self.detector.predict(scaled)
        anomalies = np.where(predictions == -1)[0]

        self.last_detected_anomalies = anomalies.tolist()
        logger.info(f"Detected {len(anomalies)} potential poisoning clients: {anomalies.tolist()}")

        return anomalies.tolist()

    def filter_updates(self, updates: list) -> list:
        """
        Remove potentially poisoned updates based on detection results.

        Args:
            updates (list): List of model updates from clients.

        Returns:
            list: Filtered list with suspicious updates removed.
        """
        if not self.last_detected_anomalies:
            return updates

        filtered = [
            upd for i, upd in enumerate(updates)
            if i not in self.last_detected_anomalies
        ]

        logger.info(f"Filtered out {len(updates) - len(filtered)} suspicious client updates")
        return filtered

    def is_suspicious(self, client_update: np.ndarray) -> bool:
        """
        Check if a single client update is suspicious.

        Args:
            client_update (np.ndarray): Single model update vector.

        Returns:
            bool: True if suspicious, False otherwise.
        """
        norm = np.linalg.norm(client_update)
        suspicious = norm > self.threshold
        logger.debug(f"Client update norm={norm:.4f} | suspicious={suspicious}")
        return suspicious
