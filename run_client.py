"""
Federated Learning Client Entry Point
====================================

This script starts a federated learning client representing
a banking institution participating in fraud detection training.

Usage:
    python run_client.py --client-id bank_1 --server localhost:8080 --data-path data/bank1_data.csv

Key Functions:
- Connect to FL server
- Load and preprocess local banking data
- Participate in federated training with privacy preservation
- Evaluate model performance on local test data
"""

import argparse
import logging
import sys
import yaml
import time
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).parent / "src"))

import flwr as fl
from src.federated_learning.fl_client import create_client
from src.utils.logging_config import setup_logging
from src.security.audit import AuditLogger

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Start Federated Learning Client for Banking Institution"
    )
    
    parser.add_argument(
        "--client-id",
        type=str,
        required=True,
        help="Unique identifier for this banking client"
    )
    
    parser.add_argument(
        "--server",
        type=str,
        default="localhost:8080",
        help="Server address (host:port)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--data-path",
        type=str,
        help="Path to local banking data CSV file"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test client setup without connecting to server"
    )
    
    return parser.parse_args()

def load_client_config(config_path: str, client_id: str) -> dict:
    """Load client-specific configuration with proper encoding handling."""
    try:
        # FIX: Open file with UTF-8 encoding explicitly
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        
        # Add client-specific settings
        config['client_id'] = client_id
        
        return config
    except FileNotFoundError:
        print(f"Configuration file {config_path} not found!")
        sys.exit(1)
    except UnicodeDecodeError as e:
        print(f"Error reading configuration file - encoding issue: {e}")
        print("Trying alternative encodings...")
        
        # Try different encodings as fallback
        for encoding in ['utf-8-sig', 'latin-1', 'cp1252']:
            try:
                with open(config_path, 'r', encoding=encoding) as file:
                    config = yaml.safe_load(file)
                    config['client_id'] = client_id
                    print(f"Successfully loaded config using {encoding} encoding")
                    return config
            except (UnicodeDecodeError, yaml.YAMLError):
                continue
        
        print("Failed to load configuration file with any encoding")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing configuration file: {e}")
        sys.exit(1)

def validate_client_setup(config: dict, args) -> bool:
    """Validate client configuration and data availability."""
    issues = []
    
    # Check data path
    if args.data_path:
        data_path = Path(args.data_path)
        if not data_path.exists():
            issues.append(f"Data file not found: {args.data_path}")
    
    # Check server address format
    if ':' not in args.server:
        issues.append("Server address must be in format host:port")
    
    # Check client ID format
    if not args.client_id.replace('_', '').replace('-', '').isalnum():
        issues.append("Client ID should contain only alphanumeric characters, hyphens, and underscores")
    
    if issues:
        print("Client setup validation failed:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    return True

def test_data_loading(config: dict) -> bool:
    """Test data loading and preprocessing."""
    try:
        from src.fraud_detection.data_preprocessing import DataPreprocessor
        
        print(f"Testing data loading for client {config['client_id']}...")
        
        # Initialize data preprocessor
        preprocessor = DataPreprocessor(config['client_id'], config)
        
        # Try to load data
        train_loader, val_loader, test_loader = preprocessor.get_data_loaders(batch_size=32)
        
        print(f"  ✓ Training samples: {len(train_loader.dataset)}")
        print(f"  ✓ Validation samples: {len(val_loader.dataset)}")
        print(f"  ✓ Test samples: {len(test_loader.dataset)}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Data loading failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main client execution function."""
    args = parse_arguments()
    
    # Load configuration
    config = load_client_config(args.config, args.client_id)
    
    # Override config with command line arguments
    if args.data_path:
        config['data_path'] = args.data_path
    
    # Setup logging
    logger = setup_logging(f'federated_client_{args.client_id}', level=args.log_level)
    
    # Initialize audit logging
    audit_logger = AuditLogger(f'logs/client_{args.client_id}_audit.log')
    
    try:
        logger.info(f"Starting Federated Learning Client: {args.client_id}")
        logger.info(f"Server: {args.server}")
        logger.info(f"Configuration: {args.config}")
        
        # Validate setup
        if not validate_client_setup(config, args):
            sys.exit(1)
        
        # Test data loading
        if not test_data_loading(config):
            logger.error("Data loading test failed")
            sys.exit(1)
        
        # Audit log
        audit_logger.log_event("CLIENT_START", {
            "client_id": args.client_id,
            "server": args.server,
            "data_path": args.data_path
        })
        
        if args.dry_run:
            logger.info("Dry run completed successfully")
            print("✓ Client setup validation passed")
            print("✓ Data loading test passed")
            print("✓ Ready to connect to federated server")
            return
        
        # Create federated client
        logger.info("Creating federated learning client...")
        client = create_client(args.client_id, config)
        
        # Parse server address
        host, port = args.server.split(':')
        server_address = f"{host}:{port}"
        
        logger.info(f"Connecting to server at {server_address}...")
        
        # Start federated learning client
        fl.client.start_numpy_client(
            server_address=server_address,
            client=client
        )
        
        logger.info("Federated learning participation completed")
        audit_logger.log_event("CLIENT_COMPLETE", {
            "client_id": args.client_id,
            "status": "success"
        })
        
    except KeyboardInterrupt:
        logger.info("Client shutdown requested by user")
        audit_logger.log_event("CLIENT_SHUTDOWN", {
            "client_id": args.client_id,
            "reason": "user_interrupt"
        })
    except Exception as e:
        logger.error(f"Client error: {str(e)}")
        import traceback
        traceback.print_exc()
        audit_logger.log_event("CLIENT_ERROR", {
            "client_id": args.client_id,
            "error": str(e)
        })
        sys.exit(1)

if __name__ == "__main__":
    main()




