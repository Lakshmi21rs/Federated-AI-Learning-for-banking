"""
Differential Privacy Implementation
==================================

This module implements differential privacy mechanisms for protecting
individual transaction privacy in federated fraud detection.

Key Features:
- Gaussian noise mechanism for gradient perturbation
- Privacy budget tracking and management
- Adaptive noise calibration based on sensitivity
- Privacy accounting for multiple queries
"""

import torch
import numpy as np
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
import logging
from typing import List, Tuple, Optional

from ..utils.logging_config import setup_logging

logger = setup_logging('differential_privacy')


class DifferentialPrivacyManager:
    """
    Manages differential privacy for federated learning fraud detection.
    
    This class implements:
    - Gradient noise injection during training
    - Privacy budget tracking across rounds
    - Adaptive noise calibration
    - Privacy loss monitoring and alerts
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,
        noise_multiplier: float = 1.1,
        sensitivity: float = 1.0  # ✅ Added to match server call
    ):
        """
        Initialize differential privacy manager.
        
        Args:
            epsilon: Privacy budget parameter (lower = more private)
            delta: Failure probability parameter
            max_grad_norm: Maximum gradient norm for clipping
            noise_multiplier: Multiplier for noise variance
            sensitivity: Sensitivity of gradients or parameters (L2 norm bound)
        """
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.sensitivity = sensitivity  # ✅ Store sensitivity
        
        # Privacy accounting
        self.privacy_engine = None
        self.accountant = RDPAccountant()
        self.privacy_spent = 0.0
        self.current_round = 0
        
        logger.info(
            f"DP Manager initialized - ε={epsilon}, δ={delta}, "
            f"sensitivity={sensitivity}, noise_multiplier={noise_multiplier}"
        )
    
    def make_private(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        data_loader: torch.utils.data.DataLoader
    ) -> Tuple[torch.nn.Module, torch.optim.Optimizer, torch.utils.data.DataLoader]:
        """
        Convert standard training components to privacy-preserving versions.
        """
        try:
            self.privacy_engine = PrivacyEngine()
            
            private_model, private_optimizer, private_data_loader = self.privacy_engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=data_loader,
                noise_multiplier=self.noise_multiplier,
                max_grad_norm=self.max_grad_norm,
            )
            
            logger.info("Model and optimizer successfully made private")
            return private_model, private_optimizer, private_data_loader
            
        except Exception as e:
            logger.error(f"Failed to make model private: {str(e)}")
            raise
    
    def add_noise_to_parameters(
        self,
        parameters: List[np.ndarray],
        sensitivity: Optional[float] = None
    ) -> List[np.ndarray]:
        """
        Add calibrated Gaussian noise to model parameters.
        """
        sensitivity = sensitivity or self.sensitivity
        noise_scale = self._calculate_noise_scale(sensitivity)
        
        noisy_parameters = []
        total_noise_added = 0.0
        
        for param in parameters:
            noise = np.random.normal(
                loc=0.0,
                scale=noise_scale,
                size=param.shape
            )
            noisy_param = param + noise
            noisy_parameters.append(noisy_param)
            total_noise_added += np.sum(noise ** 2)
        
        self._update_privacy_spent(sensitivity, noise_scale)
        logger.info(f"Added DP noise - Scale: {noise_scale:.6f}, Total noise energy: {total_noise_added:.6f}")
        
        return noisy_parameters
    
    def _calculate_noise_scale(self, sensitivity: float) -> float:
        """Calculate Gaussian noise scale."""
        if self.delta <= 0 or self.epsilon <= 0:
            raise ValueError("Delta and epsilon must be positive")
        
        noise_scale = (sensitivity * np.sqrt(2 * np.log(1.25 / self.delta))) / self.epsilon
        return noise_scale
    
    def _update_privacy_spent(self, sensitivity: float, noise_scale: float) -> None:
        """Track cumulative privacy loss."""
        query_epsilon = sensitivity / noise_scale
        self.privacy_spent += query_epsilon
        self.current_round += 1
        
        if self.privacy_spent > self.epsilon:
            logger.warning(
                f"⚠️ Privacy budget exceeded! Spent: {self.privacy_spent:.6f}, "
                f"Budget: {self.epsilon:.6f}"
            )
    
    def get_privacy_spent(self) -> float:
        return self.privacy_spent
    
    def get_remaining_budget(self) -> float:
        return max(0.0, self.epsilon - self.privacy_spent)
    
    def reset_privacy_accounting(self) -> None:
        self.privacy_spent = 0.0
        self.current_round = 0
        logger.info("Privacy accounting reset")
    
    def check_privacy_budget(self) -> bool:
        return self.privacy_spent < self.epsilon
    
    def get_privacy_report(self) -> dict:
        """Generate a comprehensive privacy report."""
        return {
            "epsilon_budget": self.epsilon,
            "delta": self.delta,
            "privacy_spent": self.privacy_spent,
            "remaining_budget": self.get_remaining_budget(),
            "rounds_completed": self.current_round,
            "budget_exhausted": not self.check_privacy_budget(),
            "noise_multiplier": self.noise_multiplier,
            "max_grad_norm": self.max_grad_norm,
            "sensitivity": self.sensitivity
        }


class AdaptiveDifferentialPrivacy(DifferentialPrivacyManager):
    """
    Advanced DP manager with adaptive noise calibration.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.convergence_history = []
        self.adaptive_enabled = True
    
    def update_noise_based_on_convergence(self, loss_history: List[float]) -> None:
        """Adapt noise multiplier based on model convergence."""
        if not self.adaptive_enabled or len(loss_history) < 3:
            return
        
        recent_losses = loss_history[-3:]
        convergence_rate = (recent_losses[0] - recent_losses[-1]) / recent_losses[0]
        
        if convergence_rate < 0.01:
            self.noise_multiplier *= 0.95
        elif convergence_rate > 0.1:
            self.noise_multiplier *= 1.05
        
        self.noise_multiplier = max(0.5, min(2.0, self.noise_multiplier))
        logger.info(f"Adaptive DP: Convergence rate: {convergence_rate:.4f}, "
                    f"New noise multiplier: {self.noise_multiplier:.4f}")


# ✅ Backward compatibility alias for existing imports
DifferentialPrivacy = DifferentialPrivacyManager
