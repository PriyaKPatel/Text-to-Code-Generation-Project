# My Text-to-Code Generation with TensorFlow

I implemented this text-to-code generation system using the CodeT5 model fine-tuned on the MBPP dataset using TensorFlow.

## Project Structure

```
text_to_code_project/
├── configs/
│   ├── __init__.py
│   └── config.py          # Configuration and hyperparameters
├── src/
│   ├── __init__.py
│   ├── utils.py           # Utility functions (logging, progress bar, etc.)
│   ├── data_loader.py     # Data processing and loading functions
│   ├── model.py           # Model setup and optimization functions
│   ├── train.py           # Training logic and Trainer class
│   ├── predict.py         # Prediction and inference functions
│   └── deploy.py         # Cloud deployment functionality
├── deployment/
│   ├── deploy_aws.py     # AWS SageMaker deployment script
│   ├── deploy_gcp.py     # Google Cloud AI Platform deployment script
│   ├── deploy_azure.py    # Azure ML deployment script
│   └── deploy_local.py   # Local deployment script
├── scripts/
│   └── main.py            # Main script to run training, prediction, or deployment
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Navigate to the project directory:
   ```bash
   cd /Users/kush/text2code/text_to_code_project
   ```

## Usage

### Training

Run the main script to start training:
```bash
python scripts/main.py --mode train
```

This will:
- Download the MBPP dataset
- Preprocess the data using my custom data loading pipeline
- Fine-tune the CodeT5 model with my custom training loop
- Save the trained model and tokenizer to my specified directories

### Prediction

Run predictions on the trained model:
```bash
python scripts/main.py --mode predict
```

Or run predictions automatically (default mode):
```bash
python scripts/main.py
```

### Deployment

My project supports deployment to multiple cloud platforms:

#### AWS SageMaker
```bash
python deployment/deploy_aws.py --bucket your-bucket-name --role-arn your-role-arn
```

Or using main script:
```bash
python scripts/main.py --mode deploy --platform aws
```

#### Google Cloud AI Platform/Vertex AI
```bash
python deployment/deploy_gcp.py --project-id your-project --bucket your-bucket
```

#### Azure Machine Learning
```bash
python deployment/deploy_azure.py --subscription-id your-subscription --resource-group your-rg --workspace-name your-workspace
```

#### Local Deployment
```bash
python deployment/deploy_local.py --model-path path/to/model --api-only
```

**Note**: Before deploying, make sure to:
1. Configure cloud credentials (AWS CLI, gcloud, Azure CLI)
2. Update configuration in `configs/config.py` with your cloud-specific settings
3. Ensure the model is trained and saved

## Configuration

All hyperparameters and settings are defined in `configs/config.py`. Key parameters include:

- Model configuration (CodeT5 base)
- Training parameters (batch size, learning rate, epochs)
- Data processing parameters (max lengths, prefix)
- Directory paths for outputs, logs, and checkpoints

## Features

- **Modular Design**: I separated the system into logical modules for easy maintenance
- **Distributed Training**: Supports multi-GPU training with TensorFlow strategies
- **Mixed Precision**: Optional mixed precision training for efficiency
- **Custom Training Loop**: Full control over the training process
- **Progress Tracking**: Custom progress bar with ETA and metrics
- **Logging**: Comprehensive logging for training progress and errors
- **Multi-Platform Deployment**: Support for AWS SageMaker, Google Cloud AI Platform/Vertex AI, Azure ML, and local deployment
- **API Serving**: REST API for model inference
- **Containerization Ready**: Prepared for Docker deployment

## Dependencies

### Core Dependencies
- TensorFlow 2.13.0
- Transformers 4.34.0
- Datasets
- Matplotlib
- NumPy

### Cloud Deployment Dependencies
- boto3>=1.26.0 (AWS SDK)
- google-cloud-aiplatform>=1.25.0 (Google Cloud AI Platform)
- azure-ai-ml>=1.5.0 (Azure ML SDK)
- docker>=6.0.0 (For containerization)
- requests>=2.28.0 (HTTP requests for API calls)

## Cloud Deployment Notes

### AWS SageMaker
- Requires AWS CLI configured with appropriate credentials
- Update `aws_bucket`, `aws_role_arn`, and `aws_region` in my `configs/config.py`
- Supports real-time inference endpoints that I configured

### Google Cloud AI Platform/Vertex AI
- Requires gcloud CLI authentication
- Update `gcp_project_id`, `gcp_region`, and `gcp_bucket` in my `configs/config.py`
- Supports both AI Platform and Vertex AI endpoints

### Azure Machine Learning
- Requires Azure CLI authentication
- Update Azure credentials in my `configs/config.py`
- Supports managed endpoints with scaling capabilities I implemented

### Local Deployment
- Uses TensorFlow Serving or Flask API server
- Great for testing and development
- Can be containerized with Docker

## General Notes

- My project uses CodeT5-base model for code generation
- Training data: MBPP (Mostly Basic Python Problems) dataset
- Task prefix: "Generate Python: " for input processing
- Supports training, inference, and deployment modes
- All cloud deployments include model artifact preparation and serving setup that I implemented
