"""
Homomorphic Encryption Module for Secure Federated Learning
This module implements homomorphic encryption for performing computations
on encrypted data without decryption during federated learning aggregation.
"""

import numpy as np
from typing import List, Dict, Tuple, Union
import math
import random
from dataclasses import dataclass
from enum import Enum


class EncryptionScheme(Enum):
    """Types of homomorphic encryption schemes."""
    CKKS = "CKKS"  # Cheon-Kim-Kim-Song (supports approximate arithmetic)
    BFV = "BFV"    # Brakerski-Fan-Vercauteren (supports exact arithmetic)
    BGV = "BGV"    # Brakerski-Gentry-Vaikuntanathan


@dataclass
class EncryptionParameters:
    """Parameters for homomorphic encryption."""
    scheme: EncryptionScheme = EncryptionScheme.CKKS
    poly_modulus_degree: int = 4096  # Polynomial modulus degree
    coeff_modulus_bits: int = 28     # Coefficient modulus size (safe default)
    scale: float = 2.0 ** 20         # Scaling factor for CKKS (safe default)
    
    def validate(self):
        """Validate parameter consistency."""
        if self.poly_modulus_degree < 1024:
            raise ValueError("poly_modulus_degree must be at least 1024")
        if self.coeff_modulus_bits < 20:
            raise ValueError("coeff_modulus_bits must be at least 20")
        if self.coeff_modulus_bits > 30:
            raise ValueError("coeff_modulus_bits must be at most 30 to prevent overflow")
        if self.scale > 2.0 ** 30:
            raise ValueError("scale too large, may cause overflow")


@dataclass
class Ciphertext:
    """Represents an encrypted value."""
    data: np.ndarray
    scale: float
    level: int
    params: EncryptionParameters
    
    def get_size(self) -> int:
        """Get size of ciphertext in bytes."""
        return self.data.nbytes
    
    def __add__(self, other: 'Ciphertext') -> 'Ciphertext':
        """Add two ciphertexts (homomorphic addition)."""
        if not isinstance(other, Ciphertext):
            raise TypeError("Can only add Ciphertext objects")
        
        # Ensure both ciphertexts have same scale
        if abs(self.scale - other.scale) > 1e-6:
            # Rescale to match
            scale_ratio = self.scale / other.scale
            adjusted_data = other.data * scale_ratio
        else:
            adjusted_data = other.data
        
        result_data = self.data + adjusted_data
        result_scale = self.scale
        result_level = min(self.level, other.level)
        
        return Ciphertext(
            data=result_data,
            scale=result_scale,
            level=result_level,
            params=self.params
        )
    
    def __mul__(self, other: Union['Ciphertext', float, int]) -> 'Ciphertext':
        """Multiply ciphertext by another ciphertext or plaintext."""
        if isinstance(other, Ciphertext):
            # Ciphertext-ciphertext multiplication
            result_data = self.data * other.data
            result_scale = self.scale * other.scale
            result_level = min(self.level, other.level) - 1
        elif isinstance(other, (int, float)):
            # Ciphertext-plaintext multiplication
            result_data = self.data * other
            result_scale = self.scale
            result_level = self.level
        else:
            raise TypeError("Can only multiply by Ciphertext or numeric types")
        
        return Ciphertext(
            data=result_data,
            scale=result_scale,
            level=result_level,
            params=self.params
        )
    
    def __rmul__(self, other: Union[float, int]) -> 'Ciphertext':
        """Right multiplication (for scalar * ciphertext)."""
        return self.__mul__(other)


class SimpleHomomorphicEncryption:
    """
    Simplified homomorphic encryption implementation for educational purposes.
    Supports approximate arithmetic suitable for federated learning aggregation.
    
    Note: Production systems should use libraries like SEAL, HElib, or Lattigo.
    """
    
    def __init__(self, params: EncryptionParameters = None):
        """
        Initialize homomorphic encryption system.
        
        Args:
            params: Encryption parameters (uses defaults if None)
        """
        self.params = params or EncryptionParameters()
        self.params.validate()
        
        # Generate key material
        self.secret_key = self._generate_secret_key()
        self.public_key = self._generate_public_key()
        self.evaluation_key = self._generate_evaluation_key()
        
        # Encryption noise bound
        self.noise_budget = self.params.coeff_modulus_bits
    
    def _generate_secret_key(self) -> np.ndarray:
        """Generate secret key (small random polynomial)."""
        # In practical systems, this is a ternary polynomial {-1, 0, 1}
        key = np.random.choice([-1, 0, 1], size=self.params.poly_modulus_degree)
        return key
    
    def _generate_public_key(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate public key pair (a, b) where b = a*s + e."""
        modulus = 2 ** self.params.coeff_modulus_bits
        a = np.random.randint(0, modulus, size=self.params.poly_modulus_degree, dtype=np.int64)
        e = np.random.normal(0, 1, size=self.params.poly_modulus_degree)
        
        # b = a * secret_key + small_error
        b = (a * self.secret_key + e) % modulus
        
        return (a, b)
    
    def _generate_evaluation_key(self) -> Dict:
        """Generate evaluation key for homomorphic operations."""
        # Relinearization key: used for multiplication
        evk = {
            'relinkey': self.secret_key ** 2,
            'galois_keys': {}
        }
        return evk
    
    def encrypt(self, plaintext: np.ndarray) -> Ciphertext:
        """
        Encrypt plaintext to ciphertext.
        
        Args:
            plaintext: Array of values to encrypt
            
        Returns:
            Encrypted ciphertext object
        """
        # Normalize plaintext to polynomial degree
        pt = np.zeros(self.params.poly_modulus_degree)
        min_len = min(len(plaintext), self.params.poly_modulus_degree)
        pt[:min_len] = plaintext[:min_len]
        
        # Apply scaling with safety check
        scaled_pt = np.clip(pt * self.params.scale, -1e15, 1e15)
        
        # Create ciphertext: (c0, c1) = (b*u + m + e0, a*u + e1)
        u = np.random.choice([0, 1], size=self.params.poly_modulus_degree)
        e0 = np.random.normal(0, 1, size=self.params.poly_modulus_degree)
        e1 = np.random.normal(0, 1, size=self.params.poly_modulus_degree)
        
        a, b = self.public_key
        modulus = 2 ** self.params.coeff_modulus_bits
        
        c0 = (b * u + scaled_pt + e0) % modulus
        c1 = (a * u + e1) % modulus
        
        # Stack ciphertext components
        ciphertext_data = np.stack([c0, c1])
        
        return Ciphertext(
            data=ciphertext_data,
            scale=self.params.scale,
            level=self.params.coeff_modulus_bits,
            params=self.params
        )
    
    def encrypt_vector(self, plaintext: np.ndarray) -> Ciphertext:
        """
        Encrypt a vector (alias for encrypt method for compatibility).
        
        Args:
            plaintext: Array of values to encrypt
            
        Returns:
            Encrypted ciphertext object
        """
        return self.encrypt(plaintext)
    
    def decrypt(self, ciphertext: Ciphertext) -> np.ndarray:
        """
        Decrypt ciphertext to plaintext.
        
        Args:
            ciphertext: Encrypted ciphertext object
            
        Returns:
            Decrypted plaintext array
        """
        c0, c1 = ciphertext.data[0], ciphertext.data[1]
        modulus = 2 ** self.params.coeff_modulus_bits
        
        # Decrypt: m_scaled = c0 + c1 * s
        m_scaled = (c0 + c1 * self.secret_key) % modulus
        
        # Handle wraparound for negative values
        m_scaled = np.where(m_scaled > modulus // 2, m_scaled - modulus, m_scaled)
        
        # Remove scaling with safety check
        plaintext = m_scaled / ciphertext.scale
        
        # Reduce to original precision
        plaintext = np.round(plaintext, decimals=6)
        
        return plaintext
    
    def add_encrypted(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """
        Add two encrypted values (homomorphic addition).
        
        Args:
            ct1: First ciphertext
            ct2: Second ciphertext
            
        Returns:
            Encrypted sum
        """
        return ct1 + ct2
    
    def multiply_encrypted(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """
        Multiply two encrypted values (homomorphic multiplication).
        Note: Reduces noise budget.
        
        Args:
            ct1: First ciphertext
            ct2: Second ciphertext
            
        Returns:
            Encrypted product
        """
        result = ct1 * ct2
        
        # Reduce noise budget
        result.level -= 1
        if result.level < 5:
            print("WARNING: Low noise budget. Ciphertext becoming noisy.")
        
        return result
    
    def multiply_plain(self, ciphertext: Ciphertext, plaintext: Union[float, np.ndarray]) -> Ciphertext:
        """
        Multiply encrypted value by plaintext (homomorphic scalar multiplication).
        
        Args:
            ciphertext: Encrypted value
            plaintext: Plaintext scalar or array
            
        Returns:
            Encrypted product
        """
        return ciphertext * plaintext
    
    def sum_encrypted(self, ciphertexts: List[Ciphertext]) -> Ciphertext:
        """
        Sum multiple encrypted values efficiently.
        
        Args:
            ciphertexts: List of ciphertexts to sum
            
        Returns:
            Encrypted sum
        """
        if not ciphertexts:
            raise ValueError("Cannot sum empty list of ciphertexts")
        
        result = ciphertexts[0]
        for ct in ciphertexts[1:]:
            result = self.add_encrypted(result, ct)
        
        return result
    
    def average_encrypted(self, ciphertexts: List[Ciphertext]) -> Ciphertext:
        """
        Compute average of encrypted values.
        
        Args:
            ciphertexts: List of ciphertexts
            
        Returns:
            Encrypted average
        """
        encrypted_sum = self.sum_encrypted(ciphertexts)
        n = len(ciphertexts)
        # Average = Sum / n (plaintext division)
        return self.multiply_plain(encrypted_sum, 1.0 / n)
    
    def get_noise_budget(self, ciphertext: Ciphertext) -> int:
        """
        Get remaining noise budget for a ciphertext.
        Indicates how many more operations can be performed.
        
        Args:
            ciphertext: Ciphertext to check
            
        Returns:
            Remaining noise budget in bits
        """
        return ciphertext.level
    
    def relinearize(self, ciphertext: Ciphertext) -> Ciphertext:
        """
        Relinearize ciphertext after multiplication to reduce size.
        
        Args:
            ciphertext: Ciphertext to relinearize
            
        Returns:
            Relinearized ciphertext
        """
        # In practice, converts ciphertext back to 2-component form
        # For this simplified version, returns the same ciphertext
        return ciphertext


class FederatedAggregationWithHE:
    """
    Federated aggregation using homomorphic encryption.
    Enables secure model aggregation without decryption.
    """
    
    def __init__(self, num_clients: int, 
                 scheme: EncryptionScheme = EncryptionScheme.CKKS):
        """
        Initialize federated aggregation with HE.
        
        Args:
            num_clients: Number of federated clients
            scheme: Homomorphic encryption scheme to use
        """
        self.num_clients = num_clients
        self.scheme = scheme
        
        # Initialize HE system with safe parameters
        params = EncryptionParameters(
            scheme=scheme,
            poly_modulus_degree=4096,
            coeff_modulus_bits=28,
            scale=2.0 ** 20
        )
        self.he = SimpleHomomorphicEncryption(params)
        
        # Store encrypted model updates
        self.encrypted_updates = {}
    
    def receive_encrypted_model_update(self, client_id: int, 
                                      encrypted_update: Ciphertext):
        """
        Receive encrypted model update from a client.
        
        Args:
            client_id: Client identifier
            encrypted_update: Encrypted model parameters
        """
        self.encrypted_updates[client_id] = encrypted_update
    
    def aggregate_without_decryption(self) -> Ciphertext:
        """
        Aggregate encrypted updates without decryption.
        
        Returns:
            Encrypted aggregated model
        """
        if not self.encrypted_updates:
            raise ValueError("No encrypted updates to aggregate")
        
        # Average: divide by number of clients
        encrypted_avg = self.he.average_encrypted(
            list(self.encrypted_updates.values())
        )
        
        return encrypted_avg
    
    def decrypt_aggregated_model(self, encrypted_model: Ciphertext) -> np.ndarray:
        """
        Decrypt aggregated model (only server can do this).
        
        Args:
            encrypted_model: Encrypted aggregated model
            
        Returns:
            Decrypted model parameters
        """
        return self.he.decrypt(encrypted_model)
    
    def get_communication_cost(self) -> Dict[str, int]:
        """
        Estimate communication cost of encrypted updates.
        
        Returns:
            Dictionary with communication statistics
        """
        if not self.encrypted_updates:
            return {
                'ciphertext_size_bytes': 0,
                'total_encrypted_updates_bytes': 0,
                'noise_budget': 0,
                'poly_modulus_degree': self.he.params.poly_modulus_degree
            }
        
        sample_ciphertext = next(iter(self.encrypted_updates.values()))
        ciphertext_size = sample_ciphertext.get_size()
        
        return {
            'ciphertext_size_bytes': ciphertext_size,
            'total_encrypted_updates_bytes': ciphertext_size * self.num_clients,
            'noise_budget': sample_ciphertext.level,
            'poly_modulus_degree': self.he.params.poly_modulus_degree
        }
    
    def reset_for_next_round(self):
        """Reset for next aggregation round."""
        self.encrypted_updates = {}


# Example usage and testing
if __name__ == "__main__":
    print("=" * 70)
    print("HOMOMORPHIC ENCRYPTION MODULE - DEMONSTRATION")
    print("=" * 70)
    
    # Initialize HE system with safe parameters
    params = EncryptionParameters(
        scheme=EncryptionScheme.CKKS,
        poly_modulus_degree=4096,
        coeff_modulus_bits=28,
        scale=2.0 ** 20
    )
    
    he = SimpleHomomorphicEncryption(params)
    print(f"\n✓ Initialized HE system with {params.scheme.value} scheme")
    
    # Example 1: Basic Encryption and Decryption
    print("\n" + "-" * 70)
    print("EXAMPLE 1: BASIC ENCRYPTION AND DECRYPTION")
    print("-" * 70)
    
    plaintext = np.array([1.5, 2.3, 3.7])
    print(f"\nOriginal plaintext: {plaintext}")
    
    ct = he.encrypt(plaintext)
    print(f"✓ Encrypted to ciphertext (size: {ct.get_size()} bytes)")
    
    decrypted = he.decrypt(ct)
    print(f"✓ Decrypted plaintext: {decrypted[:3]}")
    
    # Example 2: Homomorphic Addition
    print("\n" + "-" * 70)
    print("EXAMPLE 2: HOMOMORPHIC ADDITION")
    print("-" * 70)
    
    pt1 = np.array([1.0, 2.0, 3.0])
    pt2 = np.array([2.0, 3.0, 4.0])
    
    ct1 = he.encrypt(pt1)
    ct2 = he.encrypt(pt2)
    print(f"\nPlaintext 1: {pt1}")
    print(f"Plaintext 2: {pt2}")
    
    ct_sum = he.add_encrypted(ct1, ct2)
    decrypted_sum = he.decrypt(ct_sum)
    print(f"✓ Encrypted sum (decrypted): {decrypted_sum[:3]}")
    print(f"  Expected: {pt1 + pt2}")
    
    # Example 3: Homomorphic Scalar Multiplication
    print("\n" + "-" * 70)
    print("EXAMPLE 3: HOMOMORPHIC SCALAR MULTIPLICATION")
    print("-" * 70)
    
    plaintext = np.array([2.0, 3.0, 4.0])
    scalar = 2.5
    
    ct = he.encrypt(plaintext)
    ct_scaled = he.multiply_plain(ct, scalar)
    decrypted_scaled = he.decrypt(ct_scaled)
    print(f"\nOriginal: {plaintext}")
    print(f"Scalar: {scalar}")
    print(f"✓ Encrypted × Scalar (decrypted): {decrypted_scaled[:3]}")
    print(f"  Expected: {plaintext * scalar}")
    
    # Example 4: Federated Aggregation with HE
    print("\n" + "-" * 70)
    print("EXAMPLE 4: FEDERATED AGGREGATION WITH HE")
    print("-" * 70)
    
    num_clients = 3
    aggregator = FederatedAggregationWithHE(num_clients)
    
    print(f"\n✓ Initialized federated aggregation with {num_clients} clients")
    
    # Simulate client updates
    client_updates = {
        0: np.array([0.1, 0.2, 0.3]),
        1: np.array([0.15, 0.25, 0.35]),
        2: np.array([0.12, 0.22, 0.32])
    }
    
    print("\nClient model updates (plaintext):")
    for client_id, update in client_updates.items():
        print(f"  Client {client_id}: {update}")
    
    # Encrypt and send updates
    print("\n→ Encrypting and sending updates to server...")
    for client_id, update in client_updates.items():
        encrypted = aggregator.he.encrypt(update)
        aggregator.receive_encrypted_model_update(client_id, encrypted)
    
    print("✓ All updates encrypted and sent")
    
    # Aggregate without decryption
    print("\n→ Aggregating encrypted updates (no decryption)...")
    encrypted_aggregated = aggregator.aggregate_without_decryption()
    print("✓ Aggregation complete")
    
    # Decrypt result
    aggregated_result = aggregator.decrypt_aggregated_model(encrypted_aggregated)
    expected_avg = np.mean(list(client_updates.values()), axis=0)
    
    print(f"\n✓ Decrypted aggregated result: {aggregated_result[:3]}")
    print(f"  Expected average: {expected_avg}")
    
    # Communication cost analysis
    comm_cost = aggregator.get_communication_cost()
    print(f"\n✓ Communication Cost Analysis:")
    for key, value in comm_cost.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 70)

# Backward compatibility alias
HomomorphicEncryption = SimpleHomomorphicEncryption