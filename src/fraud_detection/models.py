"""
Neural Network Models for Fraud Detection
========================================

This module contains the core machine learning models for detecting
fraudulent transactions in the federated learning environment.

Key Components:
- FraudDetectionNN: Main neural network for binary fraud classification
- AdvancedFraudNet: Enhanced model with attention mechanisms
- EnsembleModel: Combination of multiple models for improved accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple

class FraudDetectionNN(nn.Module):
    """
    Core Neural Network for Fraud Detection
    
    Architecture:
    - Input layer: 30 features (transaction attributes)
    - Hidden layers: Configurable sizes with dropout
    - Output layer: Single sigmoid for binary classification
    
    Features:
    - Batch normalization for stable training
    - Dropout for regularization
    - Configurable architecture
    """
    
    def __init__(
        self,
        input_size: int = 30,
        hidden_sizes: List[int] = [128, 64, 32],
        dropout_rate: float = 0.2,
        use_batch_norm: bool = True
    ):
        """
        Initialize the fraud detection neural network.
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            dropout_rate: Dropout probability for regularization
            use_batch_norm: Whether to use batch normalization
        """
        super(FraudDetectionNN, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # Build network layers
        layers = []
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_sizes):
            # Linear layer
            layers.append(nn.Linear(prev_size, hidden_size))
            
            # Batch normalization
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            # Activation function
            layers.append(nn.ReLU())
            
            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Output tensor of shape (batch_size, 1) with fraud probabilities
        """
        return self.network(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get fraud probability predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Fraud probability for each sample
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Get binary fraud predictions.
        
        Args:
            x: Input tensor
            threshold: Classification threshold
            
        Returns:
            Binary predictions (0 = legitimate, 1 = fraud)
        """
        probabilities = self.predict_proba(x)
        return (probabilities > threshold).float()

class AdvancedFraudNet(nn.Module):
    """
    Advanced fraud detection model with attention mechanisms
    and feature importance scoring.
    """
    
    def __init__(self, input_size: int = 30, hidden_size: int = 128):
        super(AdvancedFraudNet, self).__init__()
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.Tanh(),
            nn.Linear(hidden_size // 4, 1),
            nn.Softmax(dim=1)
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size // 2, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention weights.
        
        Returns:
            Tuple of (fraud_probability, attention_weights)
        """
        # Extract features
        features = self.feature_extractor(x)
        
        # Compute attention weights
        attention_weights = self.attention(features)
        
        # Apply attention to features
        attended_features = features * attention_weights
        
        # Classify
        output = self.classifier(attended_features)
        
        return output, attention_weights