import time
from pathlib import Path

class Args:
    """Configuration class for hyperparameters and settings."""

    # MODEL
    model_type = 't5'
    tokenizer_name = 'Salesforce/codet5-base'
    model_name_or_path = 'Salesforce/codet5-base'

    # DATA
    train_batch_size = 8
    validation_batch_size = 8
    max_input_length = 48
    max_target_length = 128
    prefix = "Generate Python: "

    # OPTIMIZER
    learning_rate = 3e-4
    weight_decay = 1e-4
    warmup_ratio = 0.2
    adam_epsilon = 1e-8

    # TRAINING
    seed = 2022
    epochs = 20

    # DIRECTORIES
    output_dir = "runs/"
    logging_dir = f"{output_dir}/logs/"
    checkpoint_dir = "checkpoint"
    save_dir = f"{output_dir}/saved_model/"
    cache_dir = '../working/'

    # DEPLOYMENT CONFIGURATIONS
    deployment_platforms = ['aws', 'gcp', 'azure', 'local']
    default_platform = 'local'

    # AWS SageMaker Configuration
    aws_region = 'us-east-1'
    aws_bucket = 'your-sagemaker-bucket'
    aws_role_arn = 'your-sagemaker-role-arn'
    aws_instance_type = 'ml.m5.large'

    # Google Cloud AI Platform/Vertex AI Configuration
    gcp_project_id = 'your-gcp-project'
    gcp_region = 'us-central1'
    gcp_bucket = 'your-gcp-bucket'

    # Azure ML Configuration
    azure_subscription_id = 'your-azure-subscription-id'
    azure_resource_group = 'your-resource-group'
    azure_workspace_name = 'your-workspace-name'

    # Model serving configuration
    model_server_port = 8501
    model_server_host = '0.0.0.0'

    # Create directories
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(logging_dir).mkdir(parents=True, exist_ok=True)
    Path(save_dir).mkdir(parents=True, exist_ok=True)

def get_args():
    """Get configuration arguments."""
    return Args()
