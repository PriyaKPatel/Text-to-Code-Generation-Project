#!/usr/bin/env python3
"""
AWS SageMaker deployment script for CodeT5 model.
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
    """Deploy model to AWS SageMaker."""
    parser = argparse.ArgumentParser(description="Deploy CodeT5 to AWS SageMaker")
    parser.add_argument('--model-path', type=str, help='Path to trained model')
    parser.add_argument('--region', type=str, default='us-east-1', help='AWS region')
    parser.add_argument('--bucket', type=str, required=True, help='S3 bucket name')
    parser.add_argument('--role-arn', type=str, required=True, help='SageMaker execution role ARN')
    parser.add_argument('--instance-type', type=str, default='ml.m5.large', help='Instance type')

    args = parser.parse_args()

    # Load configuration
    config = get_args()

    # Override with command line arguments
    config.aws_region = args.region
    config.aws_bucket = args.bucket
    config.aws_role_arn = args.role_arn
    config.aws_instance_type = args.instance_type

    if args.model_path:
        config.save_dir = args.model_path

    try:
        deployer = ModelDeployer(config)
        deployer.deploy('aws')
        print("Successfully deployed to AWS SageMaker!")
    except Exception as e:
        print(f"Deployment failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
