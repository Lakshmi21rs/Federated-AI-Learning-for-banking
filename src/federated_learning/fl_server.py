"""
Federated Learning Server
Handles coordination of clients, aggregation, and secure aggregation integration.
"""

import pickle
import numpy as np
import torch
import math
import flwr as fl
from flwr.common import (
    Parameters,
    Scalar,
    FitRes,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy
from flwr.server.client_manager import ClientManager
from typing import Dict, List, Tuple, Optional, Union
from loguru import logger

from ..fraud_detection.models import FraudDetectionNN
from ..privacy.secure_aggregation import SecureAggregationProtocol
from ..privacy.differential_privacy import DifferentialPrivacy
from ..privacy.homomorphic_encryption import (
    SimpleHomomorphicEncryption,
    EncryptionParameters,
    EncryptionScheme,
    Ciphertext,
)
from ..security.poisoning_detection import PoisoningDetection


class SecureFedAvgStrategy(FedAvg):
    """
    Secure Federated Averaging Strategy with HE and DP support.
    Supports chunked encryption for large parameters.
    """
    
    def __init__(
        self,
        *args,
        config: Dict = None,
        **kwargs
    ):
        """Initialize the secure strategy with HE support."""
        self.config = config or {}
        privacy_config = self.config.get('privacy', {})
        he_config = privacy_config.get('homomorphic_encryption', {})
        
        self.he_enabled = he_config.get('enabled', False)
        
        if self.he_enabled:
            # Extract HE parameters safely
            coeff_mod_config = he_config.get('coeff_mod_bit_sizes', 28)
            if isinstance(coeff_mod_config, list):
                coeff_modulus_bits = min(coeff_mod_config[0], 28)
            else:
                coeff_modulus_bits = min(coeff_mod_config, 28)
            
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
            self.chunk_size = he_params.poly_modulus_degree // 2
            logger.info(f"SecureFedAvg: HE enabled with bits={coeff_modulus_bits}, scale={scale}, chunk_size={self.chunk_size}")
        else:
            self.he_manager = None
            self.chunk_size = 0
            logger.info("SecureFedAvg: HE disabled")
        
        # Generate initial parameters from a fresh model
        initial_parameters = self._generate_initial_parameters()
        
        # Call parent with initial parameters
        super().__init__(*args, initial_parameters=initial_parameters, **kwargs)
    
    def _generate_initial_parameters(self) -> Parameters:
        """Generate initial model parameters from scratch."""
        logger.info("Generating initial parameters from fresh model...")
        
        model_config = self.config.get('model', {})
        input_size = model_config.get('input_size', 30)
        hidden_sizes = model_config.get('hidden_sizes', [128, 64, 32])
        dropout_rate = model_config.get('dropout_rate', 0.2)
        
        # Create a fresh model
        model = FraudDetectionNN(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            dropout_rate=dropout_rate
        )
        
        # Extract parameters
        parameters = [val.cpu().numpy() for _, val in model.state_dict().items()]
        
        logger.info(f"Generated {len(parameters)} initial parameters")
        return ndarrays_to_parameters(parameters)
    
    def _deserialize_encrypted_parameters(
        self, 
        serialized_params: List[np.ndarray]
    ) -> List[Dict]:
        """Deserialize encrypted parameters from numpy arrays (with chunking support)."""
        deserialized = []
        
        for ser_param in serialized_params:
            try:
                pickled = ser_param.tobytes()
                serialized_data = pickle.loads(pickled)
                
                # Reconstruct ciphertexts from chunks
                encrypted_chunks = []
                for chunk_data in serialized_data['encrypted_chunks']:
                    ciphertext = Ciphertext(
                        data=chunk_data['ciphertext_data'],
                        scale=chunk_data['scale'],
                        level=chunk_data['level'],
                        params=self.he_manager.params
                    )
                    encrypted_chunks.append(ciphertext)
                
                deserialized.append({
                    'encrypted_chunks': encrypted_chunks,
                    'shape': serialized_data['shape'],
                    'index': serialized_data['index'],
                    'num_chunks': serialized_data['num_chunks']
                })
            except Exception as e:
                logger.error(f"Error deserializing parameter: {str(e)}")
                raise
        
        logger.debug(f"Deserialized {len(deserialized)} encrypted parameters")
        return deserialized
    
    def _aggregate_encrypted(
        self, 
        client_encrypted_params: List[List[Dict]]
    ) -> List[np.ndarray]:
        """Aggregate encrypted parameters using HE (with chunking support)."""
        num_clients = len(client_encrypted_params)
        num_params = len(client_encrypted_params[0])
        
        logger.info(f"Aggregating encrypted parameters from {num_clients} clients")
        
        aggregated_params = []
        
        for param_idx in range(num_params):
            logger.debug(f"Aggregating parameter {param_idx + 1}/{num_params}")
            
            # Get metadata from first client
            first_client_param = client_encrypted_params[0][param_idx]
            original_shape = first_client_param['shape']
            num_chunks = first_client_param['num_chunks']
            
            # Calculate actual parameter size
            if isinstance(original_shape, (tuple, list)):
                param_size = 1
                for dim in original_shape:
                    param_size *= int(dim)
            else:
                param_size = int(original_shape)
            
            logger.debug(f"Parameter {param_idx + 1}: shape={original_shape}, size={param_size}, chunks={num_chunks}")
            
            try:
                # Aggregate each chunk separately
                aggregated_chunks = []
                
                for chunk_idx in range(num_chunks):
                    # Collect encrypted versions of this chunk from all clients
                    chunk_encrypted_versions = []
                    
                    for client_params in client_encrypted_params:
                        param_dict = client_params[param_idx]
                        chunk_encrypted_versions.append(param_dict['encrypted_chunks'][chunk_idx])
                    
                    # Perform homomorphic averaging on this chunk
                    encrypted_avg_chunk = self.he_manager.average_encrypted(chunk_encrypted_versions)
                    
                    # Decrypt the averaged chunk
                    decrypted_chunk = self.he_manager.decrypt(encrypted_avg_chunk)
                    
                    # Clean up decrypted values - remove extreme outliers from HE noise
                    # Use percentile-based clipping to handle HE approximation errors
                    p1, p99 = np.percentile(decrypted_chunk, [1, 99])
                    std = np.std(decrypted_chunk)
                    mean = np.mean(decrypted_chunk)
                    
                    # Clip to reasonable range (mean ± 5 std devs)
                    lower_bound = mean - 5 * std
                    upper_bound = mean + 5 * std
                    decrypted_chunk_cleaned = np.clip(decrypted_chunk, lower_bound, upper_bound)
                    
                    aggregated_chunks.append(decrypted_chunk_cleaned)
                    logger.debug(f"  Chunk {chunk_idx + 1}/{num_chunks} aggregated and cleaned")
                
                # Concatenate all chunks
                full_decrypted = np.concatenate(aggregated_chunks)
                
                # Trim to actual parameter size
                decrypted_trimmed = full_decrypted[:param_size]
                
                # Additional sanity check for extreme values
                if np.any(np.isnan(decrypted_trimmed)) or np.any(np.isinf(decrypted_trimmed)):
                    logger.warning(f"Parameter {param_idx + 1} contains NaN or Inf values, replacing with zeros")
                    decrypted_trimmed = np.nan_to_num(decrypted_trimmed, nan=0.0, posinf=1.0, neginf=-1.0)
                
                # Final clipping to prevent extreme values
                decrypted_trimmed = np.clip(decrypted_trimmed, -10.0, 10.0)
                
                # Reshape to original shape
                decrypted = decrypted_trimmed.reshape(original_shape)
                
                # Convert to float32 to match PyTorch expectations
                decrypted = decrypted.astype(np.float32)
                
                aggregated_params.append(decrypted)
                
                logger.debug(f"Parameter {param_idx + 1} aggregated successfully, final shape: {decrypted.shape}, range: [{decrypted.min():.4f}, {decrypted.max():.4f}]")
                
            except Exception as e:
                logger.error(f"Error aggregating parameter {param_idx}: {str(e)}")
                logger.error(f"  Original shape: {original_shape}")
                logger.error(f"  Num chunks: {num_chunks}")
                import traceback
                traceback.print_exc()
                raise
        
        logger.info(f"Successfully aggregated {len(aggregated_params)} parameters")
        return aggregated_params
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate fit results with HE support."""
        if not results:
            return None, {}
        
        if self.he_enabled:
            logger.info(f"Round {server_round}: Performing encrypted aggregation")
            
            try:
                serialized_params_list = []
                
                for client_proxy, fit_res in results:
                    client_params = parameters_to_ndarrays(fit_res.parameters)
                    serialized_params_list.append(client_params)
                
                logger.info(f"Received parameters from {len(serialized_params_list)} clients")
                
                # Check if parameters are encrypted (uint8 dtype)
                first_param = serialized_params_list[0][0]
                
                if first_param.dtype == np.uint8:
                    logger.info("Detected encrypted parameters, performing HE aggregation")
                    
                    client_encrypted_params = []
                    for serialized_params in serialized_params_list:
                        deserialized = self._deserialize_encrypted_parameters(serialized_params)
                        client_encrypted_params.append(deserialized)
                    
                    aggregated_params = self._aggregate_encrypted(client_encrypted_params)
                    parameters_aggregated = ndarrays_to_parameters(aggregated_params)
                    
                    logger.info(f"Round {server_round}: Encrypted aggregation completed")
                else:
                    logger.info("Parameters not encrypted, using standard aggregation")
                    return super().aggregate_fit(server_round, results, failures)
                    
            except Exception as e:
                logger.error(f"Error in encrypted aggregation: {str(e)}")
                import traceback
                traceback.print_exc()
                logger.info("Falling back to standard aggregation")
                return super().aggregate_fit(server_round, results, failures)
        else:
            logger.info(f"Round {server_round}: Performing standard aggregation")
            return super().aggregate_fit(server_round, results, failures)
        
        # Aggregate metrics
        metrics_aggregated = {}
        
        if results:
            total_examples = sum([fit_res.num_examples for _, fit_res in results])
            
            loss_aggregated = sum([
                fit_res.num_examples * fit_res.metrics.get("loss", 0.0)
                for _, fit_res in results
            ]) / total_examples if total_examples > 0 else 0.0
            
            accuracy_aggregated = sum([
                fit_res.num_examples * fit_res.metrics.get("accuracy", 0.0)
                for _, fit_res in results
            ]) / total_examples if total_examples > 0 else 0.0
            
            metrics_aggregated = {
                "loss": loss_aggregated,
                "accuracy": accuracy_aggregated,
                "num_clients": len(results),
            }
            
            logger.info(f"Round {server_round}: Metrics - Loss: {loss_aggregated:.4f}, Accuracy: {accuracy_aggregated:.4f}")
        
        return parameters_aggregated, metrics_aggregated


class FederatedServer:
    """Main Federated Learning Server."""
    
    def __init__(self, config):
        self.config = config

        # Privacy setup
        dp_config = config.get("privacy", {}).get("differential_privacy", {})
        self.dp = DifferentialPrivacy(
            epsilon=dp_config.get("epsilon", 1.0),
            delta=dp_config.get("delta", 1e-5),
            max_grad_norm=dp_config.get("max_grad_norm", 1.0),
            noise_multiplier=dp_config.get("noise_multiplier", 1.1)
        )

        # Poisoning detection
        self.poison_detector = PoisoningDetection()

        # Secure aggregation protocol
        num_clients = config.get("server", {}).get("min_clients", 1)
        epsilon = dp_config.get("epsilon", 1.0)
        self.secure_aggregator = SecureAggregationProtocol(num_clients, epsilon)

        self.client_scores = {}

    def start(self):
        """Start Flower server with HE-enabled strategy."""
        try:
            server_config = self.config.get("server", {})
            server_address = f"{server_config.get('host', 'localhost')}:{server_config.get('port', 8080)}"
            num_rounds = server_config.get("rounds", 3)
            
            # Create secure strategy with HE support
            strategy = SecureFedAvgStrategy(
                fraction_fit=server_config.get("fraction_fit", 1.0),
                fraction_evaluate=server_config.get("fraction_evaluate", 1.0),
                min_fit_clients=server_config.get("min_clients", 2),
                min_evaluate_clients=server_config.get("min_clients", 2),
                min_available_clients=server_config.get("min_clients", 2),
                config=self.config,
            )

            server_cfg = ServerConfig(num_rounds=num_rounds)

            logger.info(f"🚀 Starting Flower server at {server_address} for {num_rounds} rounds...")

            fl.server.start_server(
                server_address=server_address,
                config=server_cfg,
                strategy=strategy,
            )

            logger.info("✅ Federated learning server completed successfully.")

        except Exception as e:
            logger.error(f"❌ Server startup failed: {str(e)}")
            raise