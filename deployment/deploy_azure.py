#!/usr/bin/env python3
"""
Azure Machine Learning deployment script for CodeT5 model.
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
    """Deploy model to Azure Machine Learning."""
    parser = argparse.ArgumentParser(description="Deploy CodeT5 to Azure ML")
    parser.add_argument('--model-path', type=str, help='Path to trained model')
    parser.add_argument('--subscription-id', type=str, required=True, help='Azure subscription ID')
    parser.add_argument('--resource-group', type=str, required=True, help='Resource group name')
    parser.add_argument('--workspace-name', type=str, required=True, help='Workspace name')

    args = parser.parse_args()

    # Load configuration
    config = get_args()

    # Override with command line arguments
    config.azure_subscription_id = args.subscription_id
    config.azure_resource_group = args.resource_group
    config.azure_workspace_name = args.workspace_name

    if args.model_path:
        config.save_dir = args.model_path

    try:
        deployer = ModelDeployer(config)
        deployer.deploy('azure')
        print("Successfully deployed to Azure Machine Learning!")
    except Exception as e:
        print(f"Deployment failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
