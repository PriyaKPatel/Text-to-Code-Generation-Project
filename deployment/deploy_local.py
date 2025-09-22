#!/usr/bin/env python3
"""
Local deployment script for CodeT5 model using TensorFlow Serving.
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from configs.config import get_args
from src.deploy import ModelDeployer, create_api_server

def main():
    """Deploy model locally."""
    parser = argparse.ArgumentParser(description="Deploy CodeT5 locally")
    parser.add_argument('--model-path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind server to')
    parser.add_argument('--port', type=int, default=8501, help='Port to bind server to')
    parser.add_argument('--api-only', action='store_true', help='Run API server instead of TensorFlow Serving')

    args = parser.parse_args()

    # Load configuration
    config = get_args()
    config.save_dir = args.model_path
    config.model_server_host = args.host
    config.model_server_port = args.port

    try:
        deployer = ModelDeployer(config)

        if args.api_only:
            # Run Flask API server
            create_api_server(config.save_dir, args.host, args.port)
        else:
            # Deploy locally with TensorFlow Serving
            deployer.deploy('local')
            print("Successfully deployed locally!")

    except Exception as e:
        print(f"Local deployment failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
