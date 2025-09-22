#!/usr/bin/env python3
"""
Google Cloud AI Platform/Vertex AI deployment script for CodeT5 model.
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from configs.config import get_args
from src.deploy import ModelDeployer

def main():
    """Deploy model to Google Cloud AI Platform/Vertex AI."""
    parser = argparse.ArgumentParser(description="Deploy CodeT5 to Google Cloud")
    parser.add_argument('--model-path', type=str, help='Path to trained model')
    parser.add_argument('--project-id', type=str, required=True, help='GCP project ID')
    parser.add_argument('--region', type=str, default='us-central1', help='GCP region')
    parser.add_argument('--bucket', type=str, required=True, help='GCS bucket name')

    args = parser.parse_args()

    # Load configuration
    config = get_args()

    # Override with command line arguments
    config.gcp_project_id = args.project_id
    config.gcp_region = args.region
    config.gcp_bucket = args.bucket

    if args.model_path:
        config.save_dir = args.model_path

    try:
        deployer = ModelDeployer(config)
        deployer.deploy('gcp')
        print("Successfully deployed to Google Cloud AI Platform!")
    except Exception as e:
        print(f"Deployment failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
