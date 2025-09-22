import os
import json
import logging
import subprocess
from pathlib import Path
import tensorflow as tf
import requests

# Cloud platform imports
try:
    import boto3
    from botocore.exceptions import NoCredentialsError
except ImportError:
    boto3 = None

try:
    from google.cloud import aiplatform
    from google.cloud.aiplatform import gapic as aip
except ImportError:
    aiplatform = None

try:
    from azure.ai.ml import MLClient
    from azure.ai.ml.entities import Environment, Model
    from azure.identity import DefaultAzureCredential
except ImportError:
    MLClient = None

logger = logging.getLogger(__name__)

class ModelDeployer:
    """Handles model deployment to various cloud platforms."""

    def __init__(self, args):
        self.args = args
        self.model_path = args.save_dir
        self.model_name = f"codet5-{args.model_type}"

    def prepare_model_for_deployment(self):
        """Prepare the model for deployment by creating deployment artifacts."""
        logger.info("Preparing model for deployment")

        # Create deployment directory
        deployment_dir = Path(self.model_path) / "deployment"
        deployment_dir.mkdir(exist_ok=True)

        # Save model configuration
        config = {
            "model_type": self.args.model_type,
            "tokenizer_name": self.args.tokenizer_name,
            "max_input_length": self.args.max_input_length,
            "max_target_length": self.args.max_target_length,
            "prefix": self.args.prefix
        }

        with open(deployment_dir / "model_config.json", "w") as f:
            json.dump(config, f, indent=2)

        # Create inference script
        inference_script = """
import json
import tensorflow as tf
from transformers import TFT5ForConditionalGeneration, RobertaTokenizer

def load_model(model_path):
    model = TFT5ForConditionalGeneration.from_pretrained(model_path)
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    return model, tokenizer

def predict(model, tokenizer, text, prefix="Generate Python: ", max_length=128):
    query = prefix + text
    encoded_text = tokenizer(query, return_tensors='tf', padding='max_length', truncation=True, max_length=48)
    generated = model.generate(
        encoded_text["input_ids"],
        attention_mask=encoded_text["attention_mask"],
        max_length=max_length,
        top_p=0.95,
        top_k=50,
        repetition_penalty=2.0,
        num_return_sequences=1
    )
    return tokenizer.decode(generated.numpy()[0], skip_special_tokens=True)

if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else "."
    model, tokenizer = load_model(model_path)
    text = sys.argv[2] if len(sys.argv) > 2 else "Write a function to add two numbers"
    result = predict(model, tokenizer, text)
    print(result)
"""

        with open(deployment_dir / "inference.py", "w") as f:
            f.write(inference_script)

        return str(deployment_dir)

    def deploy_to_aws_sagemaker(self):
        """Deploy model to AWS SageMaker."""
        if boto3 is None:
            raise ImportError("boto3 is required for AWS deployment")

        logger.info("Deploying to AWS SageMaker")

        # Check if model exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Prepare model artifacts
        deployment_dir = self.prepare_model_for_deployment()

        try:
            # Initialize SageMaker client
            sagemaker = boto3.client('sagemaker', region_name=self.args.aws_region)

            # Create model
            model_data = f"s3://{self.args.aws_bucket}/{self.model_name}/model.tar.gz"

            # Upload model to S3 (simplified - in production, use proper upload)
            logger.info(f"Model will be uploaded to {model_data}")

            # Create SageMaker model
            sagemaker.create_model(
                ModelName=self.model_name,
                PrimaryContainer={
                    'Image': '763104351884.dkr.ecr.us-east-1.amazonaws.com/tensorflow-inference:2.13.0-cpu-py310-ubuntu20.04',
                    'ModelDataUrl': model_data,
                    'Environment': {
                        'SAGEMAKER_PROGRAM': 'inference.py',
                        'SAGEMAKER_SUBMIT_DIRECTORY': '/opt/ml/model'
                    }
                },
                ExecutionRoleArn=self.args.aws_role_arn
            )

            # Create endpoint configuration
            sagemaker.create_endpoint_config(
                EndpointConfigName=f"{self.model_name}-config",
                ProductionVariants=[
                    {
                        'VariantName': 'primary',
                        'ModelName': self.model_name,
                        'InitialInstanceCount': 1,
                        'InstanceType': self.args.aws_instance_type,
                    }
                ]
            )

            # Create endpoint
            sagemaker.create_endpoint(
                EndpointName=f"{self.model_name}-endpoint",
                EndpointConfigName=f"{self.model_name}-config"
            )

            logger.info(f"Model deployed to SageMaker endpoint: {self.model_name}-endpoint")

        except Exception as e:
            logger.error(f"Failed to deploy to AWS SageMaker: {str(e)}")
            raise

    def deploy_to_google_cloud(self):
        """Deploy model to Google Cloud AI Platform/Vertex AI."""
        if aiplatform is None:
            raise ImportError("google-cloud-aiplatform is required for GCP deployment")

        logger.info("Deploying to Google Cloud AI Platform/Vertex AI")

        # Check if model exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Prepare model artifacts
        deployment_dir = self.prepare_model_for_deployment()

        try:
            # Initialize Vertex AI
            aiplatform.init(project=self.args.gcp_project_id, location=self.args.gcp_region)

            # Upload model to GCS
            bucket = f"gs://{self.args.gcp_bucket}"
            blob_path = f"{bucket}/{self.model_name}/"

            logger.info(f"Model will be uploaded to {blob_path}")

            # Create model in Vertex AI
            model = aiplatform.Model.upload(
                display_name=self.model_name,
                artifact_uri=blob_path,
                serving_container_image_uri="tensorflow/serving:2.13.0"
            )

            # Create endpoint
            endpoint = aiplatform.Endpoint.create(display_name=f"{self.model_name}-endpoint")

            # Deploy model to endpoint
            model.deploy(
                endpoint=endpoint,
                deployed_model_display_name=self.model_name,
                machine_type="n1-standard-4"
            )

            logger.info(f"Model deployed to Vertex AI endpoint: {endpoint.resource_name}")

        except Exception as e:
            logger.error(f"Failed to deploy to Google Cloud: {str(e)}")
            raise

    def deploy_to_azure_ml(self):
        """Deploy model to Azure Machine Learning."""
        if MLClient is None:
            raise ImportError("azure-ai-ml is required for Azure deployment")

        logger.info("Deploying to Azure Machine Learning")

        # Check if model exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Prepare model artifacts
        deployment_dir = self.prepare_model_for_deployment()

        try:
            # Initialize Azure ML client
            credential = DefaultAzureCredential()
            ml_client = MLClient(
                credential=credential,
                subscription_id=self.args.azure_subscription_id,
                resource_group_name=self.args.azure_resource_group,
                workspace_name=self.args.azure_workspace_name
            )

            # Register model
            model = Model(
                path=deployment_dir,
                name=self.model_name,
                description="CodeT5 model for text-to-code generation",
                type="custom"
            )

            ml_client.models.create_or_update(model)

            # Create environment
            env = Environment(
                name=f"{self.model_name}-env",
                image="mcr.microsoft.com/azureml/tensorflow-2.13-ubuntu20.04-py310-cpu-inference:latest",
                conda_file="conda.yml"  # Would need to create this
            )

            # Create deployment
            deployment = ml_client.deployments.create_or_update(
                name=f"{self.model_name}-deployment",
                model=model,
                environment=env
            )

            logger.info(f"Model deployed to Azure ML: {deployment.name}")

        except Exception as e:
            logger.error(f"Failed to deploy to Azure ML: {str(e)}")
            raise

    def deploy_locally(self):
        """Deploy model locally using TensorFlow Serving."""
        logger.info("Deploying model locally")

        # Check if model exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Prepare model artifacts
        deployment_dir = self.prepare_model_for_deployment()

        try:
            # Create TensorFlow SavedModel for serving
            model, tokenizer = self._load_model_for_serving()

            # Create a serving function
            @tf.function(input_signature=[
                tf.TensorSpec(shape=[None], dtype=tf.int32, name="input_ids"),
                tf.TensorSpec(shape=[None], dtype=tf.int32, name="attention_mask")
            ])
            def serving_fn(input_ids, attention_mask):
                outputs = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_length=self.args.max_target_length,
                    top_p=0.95,
                    top_k=50,
                    repetition_penalty=2.0
                )
                return {"generated_tokens": outputs}

            # Save as SavedModel
            tf.saved_model.save(
                model,
                deployment_dir,
                signatures={"serving_default": serving_fn}
            )

            # Start TensorFlow Serving (in a real scenario, you'd use Docker)
            logger.info(f"Model prepared for local deployment at {deployment_dir}")
            logger.info("To serve locally, run: tensorflow_model_server --rest_api_port=8501 --model_name=codet5 --model_base_path=<path>")

        except Exception as e:
            logger.error(f"Failed to deploy locally: {str(e)}")
            raise

    def _load_model_for_serving(self):
        """Load model and tokenizer for serving."""
        from transformers import TFT5ForConditionalGeneration, RobertaTokenizer

        model = TFT5ForConditionalGeneration.from_pretrained(self.model_path)
        tokenizer = RobertaTokenizer.from_pretrained(self.model_path)
        return model, tokenizer

    def deploy(self, platform=None):
        """Deploy model to specified platform."""
        if platform is None:
            platform = self.args.default_platform

        if platform not in self.args.deployment_platforms:
            raise ValueError(f"Unsupported platform: {platform}")

        logger.info(f"Deploying model to {platform}")

        if platform == 'aws':
            self.deploy_to_aws_sagemaker()
        elif platform == 'gcp':
            self.deploy_to_google_cloud()
        elif platform == 'azure':
            self.deploy_to_azure_ml()
        elif platform == 'local':
            self.deploy_locally()
        else:
            raise ValueError(f"Unknown platform: {platform}")

def create_api_server(model_path, host='0.0.0.0', port=8501):
    """Create a simple API server for model inference."""
    from flask import Flask, request, jsonify

    app = Flask(__name__)

    # Load model
    model, tokenizer = None, None

    @app.route('/predict', methods=['POST'])
    def predict():
        nonlocal model, tokenizer

        if model is None or tokenizer is None:
            from transformers import TFT5ForConditionalGeneration, RobertaTokenizer
            model = TFT5ForConditionalGeneration.from_pretrained(model_path)
            tokenizer = RobertaTokenizer.from_pretrained(model_path)

        data = request.json
        text = data.get('text', 'Write a function to add two numbers')
        prefix = data.get('prefix', 'Generate Python: ')

        # Generate prediction
        query = prefix + text
        encoded_text = tokenizer(query, return_tensors='tf', padding='max_length', truncation=True, max_length=48)
        generated = model.generate(
            encoded_text["input_ids"],
            attention_mask=encoded_text["attention_mask"],
            max_length=128,
            top_p=0.95,
            top_k=50,
            repetition_penalty=2.0
        )

        result = tokenizer.decode(generated.numpy()[0], skip_special_tokens=True)
        return jsonify({'generated_code': result})

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'healthy'})

    logger.info(f"Starting API server on {host}:{port}")
    app.run(host=host, port=port, debug=False)
