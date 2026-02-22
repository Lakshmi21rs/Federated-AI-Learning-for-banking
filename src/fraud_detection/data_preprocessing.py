"""
Data Preprocessing for Federated Fraud Detection
===============================================

This module handles data loading, cleaning, preprocessing, and
distribution for federated learning clients.

Key Features:
- Simulated bank data partitioning
- Feature scaling and normalization
- Handling imbalanced fraud datasets
- Privacy-preserving data augmentation
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import logging
from typing import Tuple, Dict, List, Optional
from pathlib import Path

from ..utils.logging_config import setup_logging

logger = setup_logging('data_preprocessing')

class FraudDataset(Dataset):
    """
    Custom dataset class for fraud detection data.
    
    Handles loading and preprocessing of credit card fraud data
    with support for federated learning data partitioning.
    """
    
    def __init__(
        self,
        data_path: str = None,
        client_id: str = "client_0",
        num_clients: int = 5,
        features: np.ndarray = None,
        labels: np.ndarray = None
    ):
        """
        Initialize fraud dataset.
        
        Args:
            data_path: Path to credit card fraud CSV file
            client_id: Unique identifier for this client
            num_clients: Total number of federated clients
            features: Pre-loaded feature array
            labels: Pre-loaded label array
        """
        self.client_id = client_id
        self.num_clients = num_clients
        
        if features is not None and labels is not None:
            self.features = features
            self.labels = labels
        else:
            self.features, self.labels = self._load_and_partition_data(data_path)
        
        logger.info(f"Dataset for {client_id}: {len(self.features)} samples, "
                   f"{sum(self.labels)} fraud cases ({sum(self.labels)/len(self.labels)*100:.2f}%)")
    
    def _load_and_partition_data(self, data_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and partition data for this specific client.
        
        Simulates how different banks would have different
        subsets of the overall fraud detection dataset.
        """
        try:
            # Handle file reading with proper encoding
            if data_path and Path(data_path).exists():
                # Try UTF-8 first, then fallback to other encodings
                try:
                    df = pd.read_csv(data_path, encoding='utf-8')
                except UnicodeDecodeError:
                    try:
                        df = pd.read_csv(data_path, encoding='latin-1')
                    except UnicodeDecodeError:
                        df = pd.read_csv(data_path, encoding='cp1252')
                
                # Separate features and labels
                if 'Class' in df.columns:
                    features = df.drop('Class', axis=1).values
                    labels = df['Class'].values
                else:
                    # Assume last column is the label
                    features = df.iloc[:, :-1].values
                    labels = df.iloc[:, -1].values
                
                # Partition data among clients (simulate different banks)
                client_idx = int(self.client_id.split('_')[-1]) if '_' in self.client_id else 0
                
                # Create heterogeneous data distribution
                np.random.seed(42 + client_idx)  # Deterministic partitioning
                
                # Each client gets a different subset of data
                total_samples = len(features)
                samples_per_client = total_samples // self.num_clients
                
                start_idx = client_idx * samples_per_client
                end_idx = start_idx + samples_per_client
                
                # Add some randomness to simulate real-world data distribution
                indices = np.arange(total_samples)
                np.random.shuffle(indices)
                
                client_indices = indices[start_idx:end_idx]
                
                client_features = features[client_indices]
                client_labels = labels[client_indices]
                
                return client_features.astype(np.float32), client_labels.astype(np.float32)
            else:
                logger.warning(f"Data file not found at {data_path}, generating synthetic data")
                return self._generate_synthetic_data()
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            # Generate synthetic data if file not found
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic credit card fraud data for testing.
        
        Creates realistic-looking transaction features with
        appropriate fraud patterns.
        """
        np.random.seed(42 + hash(self.client_id) % 1000)
        
        n_samples = 5000
        n_features = 30
        
        # Generate normal transaction features
        features = np.random.randn(n_samples, n_features)
        
        # Create fraud patterns (5% fraud rate)
        n_fraud = int(0.05 * n_samples)
        fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
        
        # Make fraud transactions have different patterns
        features[fraud_indices] += np.random.randn(n_fraud, n_features) * 2
        
        # Create labels
        labels = np.zeros(n_samples)
        labels[fraud_indices] = 1
        
        logger.info(f"Generated synthetic data for {self.client_id}")
        return features.astype(np.float32), labels.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = torch.tensor(self.features[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return feature, label

class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for fraud detection.
    
    Handles:
    - Data loading and partitioning
    - Feature scaling and normalization
    - Imbalanced dataset handling
    - Train/validation/test splits
    """
    
    def __init__(self, client_id: str, config: Dict = None):
        """
        Initialize data preprocessor for a specific client.
        
        Args:
            client_id: Unique client identifier
            config: Preprocessing configuration
        """
        self.client_id = client_id
        
        # Merge provided config with defaults
        default_config = self._default_config()
        if config:
            # Handle nested config structure
            if 'data' in config:
                default_config.update(config['data'])
            # Also check for top-level keys
            for key in ['data_path', 'test_size', 'val_size', 'batch_size', 
                       'balance_data', 'scale_features', 'random_state']:
                if key in config:
                    default_config[key] = config[key]
        
        self.config = default_config
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        logger.info(f"DataPreprocessor initialized for {client_id}")
        logger.debug(f"Config: {self.config}")
        
    def _default_config(self) -> Dict:
        """Default preprocessing configuration."""
        return {
            'data_path': 'data/creditcard.csv',
            'test_size': 0.2,
            'val_size': 0.1,
            'batch_size': 64,
            'balance_data': True,
            'scale_features': True,
            'random_state': 42
        }
    
    def get_data_loaders(
        self,
        batch_size: Optional[int] = None
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Get train, validation, and test data loaders.
        
        Args:
            batch_size: Batch size for data loaders
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        batch_size = batch_size or self.config.get('batch_size', 64)
        
        # Load dataset with safe config access
        data_path = self.config.get('data_path', 'data/creditcard.csv')
        
        logger.info(f"Loading data from: {data_path}")
        
        dataset = FraudDataset(
            data_path=data_path,
            client_id=self.client_id
        )
        
        # Get features and labels
        features = dataset.features
        labels = dataset.labels
        
        # Handle class imbalance if requested
        if self.config.get('balance_data', True):
            features, labels = self._balance_dataset(features, labels)
        
        # Scale features if requested
        if self.config.get('scale_features', True):
            features = self._scale_features(features)
        
        # Split data
        test_size = self.config.get('test_size', 0.2)
        val_size = self.config.get('val_size', 0.1)
        random_state = self.config.get('random_state', 42)
        
        train_features, test_features, train_labels, test_labels = train_test_split(
            features, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels
        )
        
        train_features, val_features, train_labels, val_labels = train_test_split(
            train_features, train_labels,
            test_size=val_size / (1 - test_size),
            random_state=random_state,
            stratify=train_labels
        )
        
        # Create tensor datasets
        train_dataset = TensorDataset(
            torch.tensor(train_features, dtype=torch.float32),
            torch.tensor(train_labels, dtype=torch.float32)
        )
        
        val_dataset = TensorDataset(
            torch.tensor(val_features, dtype=torch.float32),
            torch.tensor(val_labels, dtype=torch.float32)
        )
        
        test_dataset = TensorDataset(
            torch.tensor(test_features, dtype=torch.float32),
            torch.tensor(test_labels, dtype=torch.float32)
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Windows compatibility
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        logger.info(f"Data loaders created for {self.client_id}: "
                   f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, "
                   f"Test: {len(test_dataset)}")
        
        return train_loader, val_loader, test_loader
    
    def _balance_dataset(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance the dataset using SMOTE or undersampling.
        
        Addresses the class imbalance problem common in fraud detection.
        """
        try:
            from imblearn.over_sampling import SMOTE
            
            # Use SMOTE for oversampling minority class
            smote = SMOTE(random_state=self.config.get('random_state', 42))
            features_balanced, labels_balanced = smote.fit_resample(features, labels)
            
            logger.info(f"Dataset balanced using SMOTE: "
                       f"{len(features)} -> {len(features_balanced)} samples")
            
            return features_balanced, labels_balanced
            
        except ImportError:
            logger.warning("imbalanced-learn not available, using simple oversampling")
            return self._simple_oversample(features, labels)
        except Exception as e:
            logger.warning(f"SMOTE failed: {e}, using simple oversampling")
            return self._simple_oversample(features, labels)
    
    def _simple_oversample(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simple oversampling of minority class."""
        fraud_mask = labels == 1
        normal_mask = labels == 0
        
        fraud_features = features[fraud_mask]
        fraud_labels = labels[fraud_mask]
        
        normal_features = features[normal_mask]
        normal_labels = labels[normal_mask]
        
        # Oversample fraud cases to match normal cases
        n_normal = len(normal_features)
        n_fraud = len(fraud_features)
        
        if n_fraud < n_normal and n_fraud > 0:
            # Repeat fraud samples
            repeat_factor = n_normal // n_fraud + 1
            fraud_features_repeated = np.tile(fraud_features, (repeat_factor, 1))[:n_normal]
            fraud_labels_repeated = np.tile(fraud_labels, repeat_factor)[:n_normal]
            
            # Combine with normal samples
            balanced_features = np.vstack([normal_features, fraud_features_repeated])
            balanced_labels = np.hstack([normal_labels, fraud_labels_repeated])
            
            logger.info(f"Dataset balanced using simple oversampling: "
                       f"{len(features)} -> {len(balanced_features)} samples")
            
            return balanced_features, balanced_labels
        
        return features, labels
    
    def _scale_features(self, features: np.ndarray) -> np.ndarray:
        """Scale features using StandardScaler."""
        if not self.is_fitted:
            scaled_features = self.scaler.fit_transform(features)
            self.is_fitted = True
            logger.info("Features scaled using StandardScaler (fitted)")
        else:
            scaled_features = self.scaler.transform(features)
            logger.info("Features scaled using StandardScaler (transform)")
        
        return scaled_features