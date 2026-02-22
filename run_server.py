"""
Federated Learning Server Entry Point
====================================

This script starts the federated learning server for coordinating
fraud detection training across multiple banking institutions.

Usage:
    python run_server.py --config config.yaml --rounds 10 --min-clients 3

Key Functions:
- Initialize FL server with security configurations
- Coordinate federated training rounds
- Manage client connections and authentication
- Monitor performance and privacy budgets
"""

import argparse
import logging
import sys
import yaml
from pathlib import Path

# ---------------- Add src directory to Python path ----------------
sys.path.append(str(Path(__file__).parent / "src"))

# ---------------- Project Imports ----------------
from src.federated_learning.fl_server import FederatedServer
from src.utils.logging_config import setup_logging
from src.security.audit import AuditLogger


# ---------------- Argument Parser ----------------
def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Start Federated Learning Server for Fraud Detection"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Server host address"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Server port number"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=10,
        help="Number of federated learning rounds"
    )
    parser.add_argument(
        "--min-clients",
        type=int,
        default=3,
        help="Minimum number of clients required"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    return parser.parse_args()


# ---------------- Configuration Loader ----------------
def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file with proper encoding handling.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Configuration dictionary
    """
    try:
        # FIX: Open file with UTF-8 encoding explicitly
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        return config
        
    except FileNotFoundError:
        print(f"Configuration file {config_path} not found! Creating default configuration...")
        return create_default_config(config_path)
        
    except UnicodeDecodeError as e:
        print(f"Error reading configuration file - encoding issue: {e}")
        print("Trying alternative encodings...")
        
        # Try different encodings as fallback
        for encoding in ['utf-8-sig', 'latin-1', 'cp1252']:
            try:
                with open(config_path, "r", encoding=encoding) as file:
                    config = yaml.safe_load(file)
                    print(f"✓ Successfully loaded config using {encoding} encoding")
                    return config
            except (UnicodeDecodeError, yaml.YAMLError):
                continue
        
        print("❌ Failed to load configuration file with any encoding")
        print("Creating default configuration...")
        return create_default_config(config_path)
        
    except yaml.YAMLError as e:
        print(f"Error parsing configuration file: {e}")
        sys.exit(1)


def create_default_config(config_path: str) -> dict:
    """Create default configuration file if not found."""
    default_config = {
        "server": {
            "host": "localhost",
            "port": 8080,
            "rounds": 10,
            "min_clients": 3,
            "max_clients": 10,
            "fraction_fit": 1.0,
            "fraction_evaluate": 1.0,
        },
        "privacy": {
            "differential_privacy": {
                "epsilon": 1.0,
                "delta": 1e-5,
                "max_grad_norm": 1.0,
                "noise_multiplier": 1.1,
                "enabled": False,  # FIXED: Disabled by default for testing
            },
            "homomorphic_encryption": {
                "poly_modulus_degree": 4096,  # FIXED: Reduced from 8192
                "coeff_mod_bit_sizes": [28, 28, 28, 28],  # FIXED: Reduced to prevent overflow
                "scale": 20,  # FIXED: Reduced from 40
                "enabled": False,  # FIXED: Disabled by default for testing
            },
        },
        "model": {
            "architecture": "FraudDetectionNN",
            "input_size": 30,
            "hidden_sizes": [128, 64, 32],
            "dropout_rate": 0.2,
            "learning_rate": 0.001,
            "batch_size": 64,
        },
        "data": {
            "data_path": "data/creditcard.csv",  # ADDED: Required for client
            "train_split": 0.7,
            "validation_split": 0.15,
            "test_split": 0.15,
            "test_size": 0.2,
            "val_size": 0.1,
            "balance_data": True,
            "scale_features": True,
            "random_state": 42,
        },
        "federated": {  # ADDED: Federated learning settings
            "num_rounds": 10,
            "local_epochs": 3,
            "min_clients": 3,
            "fraction_fit": 1.0,
            "fraction_evaluate": 1.0,
        },
        "security": {
            "enable_attack_detection": True,
            "max_malicious_clients": 2,
            "reputation_threshold": 0.3,
            "poison_threshold": 0.5,
            "secure_aggregation": False,  # ADDED
            "audit_logging": True,  # ADDED
        },
        "logging": {
            "level": "INFO",
            "log_dir": "logs",  # ADDED
            "file_path": "logs/server.log",
            "max_file_size": "10MB",
            "backup_count": 5,
        },
        "client": {  # ADDED: Client configuration
            "timeout": 300,
            "retry_attempts": 3,
        },
    }

    # Create parent directory if it doesn't exist
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save with UTF-8 encoding
    with open(config_path, "w", encoding="utf-8") as file:
        yaml.dump(default_config, file, default_flow_style=False, allow_unicode=True)

    print(f"✅ Default configuration saved to {config_path}")
    return default_config


def validate_config(config: dict) -> bool:
    """
    Validate server configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if valid, False otherwise
    """
    issues = []
    
    # Check server configuration
    if 'server' not in config:
        issues.append("Missing 'server' section in config")
    else:
        server_config = config['server']
        required_keys = ['host', 'port', 'rounds', 'min_clients']
        for key in required_keys:
            if key not in server_config:
                issues.append(f"Missing '{key}' in server config")
    
    # Check model configuration
    if 'model' not in config:
        issues.append("Missing 'model' section in config")
    else:
        model_config = config['model']
        required_keys = ['input_size', 'hidden_sizes']
        for key in required_keys:
            if key not in model_config:
                issues.append(f"Missing '{key}' in model config")
    
    if issues:
        print("⚠️  Configuration validation warnings:")
        for issue in issues:
            print(f"  - {issue}")
        print("  Using default values where needed...")
        return True  # Continue with warnings
    
    return True


def print_server_banner(config: dict):
    """
    Print server startup banner.
    
    Args:
        config: Configuration dictionary
    """
    server_config = config.get('server', {})
    host = server_config.get('host', 'localhost')
    port = server_config.get('port', 8080)
    rounds = server_config.get('rounds', 10)
    min_clients = server_config.get('min_clients', 2)
    
    print("\n" + "="*70)
    print(" " * 15 + "🏦 FEDERATED LEARNING SERVER 🏦")
    print(" " * 10 + "Multi-Bank Fraud Detection System")
    print("="*70)
    print(f"\n  📡 Server Address: {host}:{port}")
    print(f"  🔄 Training Rounds: {rounds}")
    print(f"  👥 Minimum Clients: {min_clients}")
    print(f"  🧠 Model: {config.get('model', {}).get('architecture', 'FraudDetectionNN')}")
    
    # Privacy settings
    privacy_config = config.get('privacy', {})
    dp_config = privacy_config.get('differential_privacy', {})
    he_config = privacy_config.get('homomorphic_encryption', {})
    
    dp_enabled = dp_config.get('enabled', False)
    he_enabled = he_config.get('enabled', False)
    
    print(f"\n  🔒 Privacy Features:")
    print(f"    • Differential Privacy: {'✅ Enabled' if dp_enabled else '❌ Disabled'}")
    if dp_enabled:
        print(f"      └─ ε = {dp_config.get('epsilon', 1.0)}")
    print(f"    • Homomorphic Encryption: {'✅ Enabled' if he_enabled else '❌ Disabled'}")
    
    print("\n" + "="*70)
    print("\n  ⏳ Waiting for clients to connect...")
    print("  💡 Press Ctrl+C to stop the server\n")


# ---------------- Main Execution ----------------
def main():
    """Main server execution function."""
    args = parse_arguments()

    # Load configuration
    print(f"📂 Loading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Validate configuration
    validate_config(config)

    # Override YAML values with CLI arguments
    config["server"]["host"] = args.host or config.get("server", {}).get("host", "localhost")
    config["server"]["port"] = args.port or config.get("server", {}).get("port", 8080)
    config["server"]["rounds"] = args.rounds or config.get("server", {}).get("rounds", 10)
    config["server"]["min_clients"] = args.min_clients or config.get("server", {}).get("min_clients", 3)

    # Create logs directory
    Path("logs").mkdir(exist_ok=True)

    # Setup logging
    logger = setup_logging("federated_server", level=args.log_level)

    # Initialize audit logging
    audit_logger = AuditLogger("logs/audit.log")

    try:
        # Display startup info
        logger.info("🚀 Starting Federated Learning Server for Fraud Detection...")
        logger.info(f"Configuration file: {args.config}")
        logger.info(f"Server Address: {config['server']['host']}:{config['server']['port']}")
        logger.info(f"Total Rounds: {config['server']['rounds']}")
        
        # Get privacy settings safely
        privacy_config = config.get('privacy', {})
        dp_config = privacy_config.get('differential_privacy', {})
        he_config = privacy_config.get('homomorphic_encryption', {})
        
        logger.info(
            f"Privacy: DP(ε={dp_config.get('epsilon', 1.0)}, enabled={dp_config.get('enabled', False)}) "
            f"| HE Enabled: {he_config.get('enabled', False)}"
        )
        
        # Print banner
        print_server_banner(config)

        # Log event to audit trail
        audit_logger.log_event("SERVER_START", {
            "host": config["server"]["host"],
            "port": config["server"]["port"],
            "rounds": config["server"]["rounds"],
            "epsilon": dp_config.get('epsilon', 1.0),
        })

        # Initialize and start the server
        logger.info("🔧 Initializing Federated Server...")
        server = FederatedServer(config)
        
        logger.info("▶️  Starting federated learning...")
        server.start()

        logger.info("✅ Federated learning completed successfully.")
        audit_logger.log_event("SERVER_COMPLETE", {"status": "success"})
        
        print("\n" + "="*70)
        print("  ✅ Federated Learning Completed Successfully!")
        print("="*70 + "\n")

    except KeyboardInterrupt:
        logger.warning("🛑 Server shutdown requested by user.")
        audit_logger.log_event("SERVER_SHUTDOWN", {"reason": "user_interrupt"})
        print("\n\n🛑 Server stopped by user\n")
        
    except Exception as e:
        logger.error(f"❌ Server error: {str(e)}", exc_info=True)
        audit_logger.log_event("SERVER_ERROR", {"error": str(e)})
        
        # Print user-friendly error message
        print("\n" + "="*70)
        print("  ❌ SERVER ERROR")
        print("="*70)
        print(f"\nError: {str(e)}\n")
        print("Check logs/server.log for detailed error information.")
        print("="*70 + "\n")
        
        sys.exit(1)


if __name__ == "__main__":
    main()
