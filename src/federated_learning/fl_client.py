"""
Federated Learning Client Implementation
=======================================

This module implements the client-side federated learning for individual
banking institutions. Each client trains locally on proprietary data and
shares only encrypted model updates.

Key Components:
- FraudDetectionClient: Main client class implementing FL protocol
- LocalTrainer: Handles local model training with privacy
- DataManager: Manages local dataset and preprocessing
"""

import torch
import torch.nn as nn
import flwr as fl
import logging
from typing import Dict, List, Tuple
from torch.utils.data import DataLoader
import numpy as np
import pickle
import math

from ..fraud_detection.models import FraudDetectionNN
from ..fraud_detection.data_preprocessing import DataPreprocessor
from ..privacy.differential_privacy import DifferentialPrivacyManager
from ..privacy.homomorphic_encryption import SimpleHomomorphicEncryption, EncryptionParameters, EncryptionScheme, Ciphertext
from ..utils.logging_config import setup_logging

logger = setup_logging('federated_client')

class FraudDetectionClient(fl.client.NumPyClient):
    """
    Federated Learning Client for Fraud Detection
    
    Each banking institution runs this client to participate in
    federated learning while keeping sensitive data local.
    
    Features:
    - Local model training with differential privacy
    - Encrypted model update sharing with chunking for large parameters
    - Local performance evaluation
    - Data preprocessing and feature engineering
    """
    
    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        config: Dict
    ):
        """
        Initialize the federated client.
        
        Args:
            client_id: Unique identifier for this client
            model: PyTorch neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            config: Client configuration dictionary
        """
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        
        # Initialize privacy mechanisms with safe defaults
        privacy_config = config.get('privacy', {})
        dp_config = privacy_config.get('differential_privacy', {})
        
        self.dp_manager = DifferentialPrivacyManager(
            epsilon=dp_config.get('epsilon', 1.0)
        )
        
        # Initialize HE with safe parameters to prevent overflow
        he_config = privacy_config.get('homomorphic_encryption', {})
        
        # Extract coeff_mod_bit_sizes safely
        coeff_mod_config = he_config.get('coeff_mod_bit_sizes', 28)
        if isinstance(coeff_mod_config, list):
            coeff_modulus_bits = min(coeff_mod_config[0], 28)
        else:
            coeff_modulus_bits = min(coeff_mod_config, 28)
        
        # Extract scale safely
        scale_config = he_config.get('scale', 20)
        if isinstance(scale_config, (int, float)):
            scale = 2.0 ** min(scale_config, 20)
        else:
            scale = 2.0 ** 20
        
        he_params = EncryptionParameters(
            scheme=EncryptionScheme.CKKS,
            poly_modulus_degree=he_config.get('poly_modulus_degree', 4096),
            coeff_modulus_bits=coeff_modulus_bits,
            scale=scale
        )
        
        self.he_manager = SimpleHomomorphicEncryption(he_params)
        self.chunk_size = he_params.poly_modulus_degree // 2  # Use half for safety
        
        logger.info(f"Client {client_id}: HE initialized with coeff_modulus_bits={he_params.coeff_modulus_bits}, scale={he_params.scale}, chunk_size={self.chunk_size}")
        
        # Training configuration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Optimizer and loss function with safe defaults
        model_config = config.get('model', {})
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=model_config.get('learning_rate', 0.001)
        )
        
        # FIXED: Use BCEWithLogitsLoss instead of BCELoss for numerical stability
        self.criterion = nn.BCEWithLogitsLoss()
        
        logger.info(f"Client {client_id} initialized on device: {self.device}")
    
    def _serialize_encrypted_parameters(self, encrypted_params: List[Dict]) -> List[np.ndarray]:
        """
        Serialize encrypted parameters to numpy arrays for Flower transmission.
        
        Args:
            encrypted_params: List of encrypted parameter dictionaries
            
        Returns:
            List of numpy arrays containing serialized encrypted data
        """
        serialized = []
        
        for param_dict in encrypted_params:
            # Extract encrypted chunks
            encrypted_chunks = param_dict['encrypted_chunks']
            
            # Serialize each chunk's ciphertext
            serialized_chunks = []
            for ciphertext in encrypted_chunks:
                chunk_data = {
                    'ciphertext_data': ciphertext.data,
                    'scale': ciphertext.scale,
                    'level': ciphertext.level,
                    'poly_modulus_degree': ciphertext.params.poly_modulus_degree,
                    'coeff_modulus_bits': ciphertext.params.coeff_modulus_bits
                }
                serialized_chunks.append(chunk_data)
            
            # Serialize the entire parameter with all chunks
            serialized_data = {
                'encrypted_chunks': serialized_chunks,
                'shape': param_dict['shape'],
                'index': param_dict['index'],
                'num_chunks': len(encrypted_chunks)
            }
            
            # Convert to bytes and then to numpy array
            pickled = pickle.dumps(serialized_data)
            serialized.append(np.frombuffer(pickled, dtype=np.uint8))
        
        logger.info(f"Client {self.client_id}: Serialized {len(serialized)} encrypted parameters")
        return serialized
    
    def get_parameters(self, config: Dict = None) -> List[np.ndarray]:
        """
        Extract model parameters for sharing with server.
        
        This method:
        1. Gets current model state
        2. Applies differential privacy noise (if enabled)
        3. Encrypts parameters using homomorphic encryption with chunking (if enabled)
        4. Serializes encrypted parameters for transmission
        
        Returns:
            List of model parameters as numpy arrays (encrypted or unencrypted)
        """
        # Get model parameters
        parameters = [val.cpu().numpy() for _, val in self.model.state_dict().items()]
        
        # Apply differential privacy noise if enabled
        privacy_config = self.config.get('privacy', {})
        dp_config = privacy_config.get('differential_privacy', {})
        
        if dp_config.get('enabled', False):
            logger.info(f"Client {self.client_id}: Applying differential privacy noise")
            parameters = self.dp_manager.add_noise_to_parameters(parameters)
        
        # Encrypt parameters if HE is enabled
        he_config = privacy_config.get('homomorphic_encryption', {})
        if he_config.get('enabled', False):
            logger.info(f"Client {self.client_id}: Encrypting parameters with HE (chunked)")
            encrypted_parameters = []
            
            for i, param in enumerate(parameters):
                try:
                    # Flatten parameter for encryption
                    flat_param = param.flatten()
                    param_size = len(flat_param)
                    
                    # Split into chunks if necessary
                    num_chunks = math.ceil(param_size / self.chunk_size)
                    encrypted_chunks = []
                    
                    for chunk_idx in range(num_chunks):
                        start_idx = chunk_idx * self.chunk_size
                        end_idx = min((chunk_idx + 1) * self.chunk_size, param_size)
                        chunk = flat_param[start_idx:end_idx]
                        
                        # Pad chunk to chunk_size if needed
                        if len(chunk) < self.chunk_size:
                            chunk = np.pad(chunk, (0, self.chunk_size - len(chunk)), mode='constant')
                        
                        # Encrypt the chunk
                        encrypted_chunk = self.he_manager.encrypt_vector(chunk)
                        encrypted_chunks.append(encrypted_chunk)
                    
                    # Store encrypted chunks with metadata
                    encrypted_parameters.append({
                        'encrypted_chunks': encrypted_chunks,
                        'shape': param.shape,
                        'index': i
                    })
                    
                    logger.debug(f"Client {self.client_id}: Encrypted parameter {i} with shape {param.shape} into {num_chunks} chunks")
                    
                except Exception as e:
                    logger.error(f"Client {self.client_id}: Error encrypting parameter {i}: {str(e)}")
                    raise
            
            logger.info(f"Client {self.client_id}: All {len(encrypted_parameters)} parameters encrypted successfully")
            
            # Serialize encrypted parameters for Flower transmission
            serialized = self._serialize_encrypted_parameters(encrypted_parameters)
            logger.info(f"Client {self.client_id}: Parameters serialized for transmission")
            return serialized
        
        logger.info(f"Client {self.client_id}: Parameters extracted (unencrypted)")
        return parameters
    
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """
        Update local model with parameters from server.
        
        Args:
            parameters: Global model parameters from server (unencrypted)
        """
        try:
            params_dict = zip(self.model.state_dict().keys(), parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            self.model.load_state_dict(state_dict, strict=True)
            
            logger.info(f"Client {self.client_id}: Model parameters updated from server")
        except Exception as e:
            logger.error(f"Client {self.client_id}: Error setting parameters: {str(e)}")
            raise
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Train the model locally on client data.
        
        This is the core of federated learning where each client:
        1. Updates model with global parameters
        2. Trains on local data with privacy preservation
        3. Returns updated parameters to server
        
        Args:
            parameters: Global model parameters from server
            config: Training configuration from server
            
        Returns:
            Tuple of (updated_parameters, num_examples, metrics)
        """
        logger.info(f"Client {self.client_id}: Starting local training")
        
        # Set global parameters
        self.set_parameters(parameters)
        
        # Get privacy configuration
        privacy_config = self.config.get('privacy', {})
        dp_config = privacy_config.get('differential_privacy', {})
        
        # Local training loop
        self.model.train()
        total_loss = 0.0
        correct_predictions = 0
        total_examples = 0
        
        epochs = config.get('local_epochs', 1)
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass - get raw logits
                output = self.model(data)
                
                # BCEWithLogitsLoss handles sigmoid internally
                loss = self.criterion(output, target.float().unsqueeze(1))
                
                # Backward pass
                loss.backward()
                
                # Clip gradients for privacy (if DP enabled)
                if dp_config.get('enabled', False):
                    max_grad_norm = dp_config.get('max_grad_norm', 1.0)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_grad_norm
                    )
                
                self.optimizer.step()
                
                # Track metrics
                epoch_loss += loss.item()
                total_loss += loss.item()
                
                # FIXED: Apply sigmoid for predictions
                predictions = (torch.sigmoid(output) > 0.5).float()
                correct_predictions += (predictions == target.float().unsqueeze(1)).sum().item()
                total_examples += target.size(0)
            
            avg_epoch_loss = epoch_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0.0
            logger.info(f"Client {self.client_id}: Epoch {epoch+1}/{epochs} - Loss: {avg_epoch_loss:.4f}")
        
        # Calculate training metrics
        avg_loss = total_loss / (len(self.train_loader) * epochs) if len(self.train_loader) > 0 else 0.0
        accuracy = correct_predictions / total_examples if total_examples > 0 else 0.0
        
        # Get updated parameters (potentially encrypted and serialized)
        updated_parameters = self.get_parameters()
        
        metrics = {
            "loss": avg_loss,
            "accuracy": accuracy,
            "privacy_budget_used": self.dp_manager.get_privacy_spent() if dp_config.get('enabled', False) else 0.0
        }
        
        logger.info(f"Client {self.client_id}: Training completed - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return updated_parameters, total_examples, metrics
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        """
        Evaluate the global model on local test data.
        
        Args:
            parameters: Global model parameters from server
            config: Evaluation configuration
            
        Returns:
            Tuple of (loss, num_examples, metrics)
        """
        logger.info(f"Client {self.client_id}: Starting evaluation")
        
        # Set global parameters
        self.set_parameters(parameters)
        
        # Evaluation mode
        self.model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_examples = 0
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Get raw logits from model
                output = self.model(data)
                
                # BCEWithLogitsLoss handles sigmoid internally for loss calculation
                loss = self.criterion(output, target.float().unsqueeze(1))
                
                total_loss += loss.item()
                
                # FIXED: Apply sigmoid for predictions
                predictions = (torch.sigmoid(output) > 0.5).float()
                
                # Accuracy calculation
                correct_predictions += (predictions == target.float().unsqueeze(1)).sum().item()
                total_examples += target.size(0)
                
                # Precision/Recall calculation
                true_positives += ((predictions == 1) & (target.float().unsqueeze(1) == 1)).sum().item()
                false_positives += ((predictions == 1) & (target.float().unsqueeze(1) == 0)).sum().item()
                false_negatives += ((predictions == 0) & (target.float().unsqueeze(1) == 1)).sum().item()
        
        # Calculate metrics
        avg_loss = total_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0
        accuracy = correct_predictions / total_examples if total_examples > 0 else 0.0
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score
        }
        
        logger.info(f"Client {self.client_id}: Evaluation completed - Accuracy: {accuracy:.4f}, F1: {f1_score:.4f}")
        
        return avg_loss, total_examples, metrics


def create_client(client_id: str, config: Dict) -> FraudDetectionClient:
    """
    Factory function to create a federated learning client.
    
    Args:
        client_id: Unique identifier for the client
        config: Client configuration dictionary
        
    Returns:
        Configured FraudDetectionClient instance
    """
    logger.info(f"Creating client {client_id}...")
    
    # Initialize model with safe defaults
    model_config = config.get('model', {})
    
    input_size = model_config.get('input_size', 30)
    hidden_sizes = model_config.get('hidden_sizes', [128, 64])
    dropout_rate = model_config.get('dropout_rate', 0.3)
    batch_size = model_config.get('batch_size', 64)
    
    logger.info(f"Model config - Input: {input_size}, Hidden: {hidden_sizes}, Dropout: {dropout_rate}")
    
    model = FraudDetectionNN(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        dropout_rate=dropout_rate
    )
    
    # Load and preprocess data
    logger.info("Initializing data preprocessor...")
    data_preprocessor = DataPreprocessor(client_id, config)
    
    logger.info("Loading data loaders...")
    train_loader, val_loader, test_loader = data_preprocessor.get_data_loaders(
        batch_size=batch_size
    )
    
    # Create client
    logger.info("Creating FraudDetectionClient instance...")
    client = FraudDetectionClient(
        client_id=client_id,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config
    )
    
    logger.info(f"Client {client_id} created successfully")
    return client