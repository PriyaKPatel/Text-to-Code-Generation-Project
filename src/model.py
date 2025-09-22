import tensorflow as tf
from transformers import TFT5ForConditionalGeneration

def setup_strategy(xla, fp16, no_cuda):
    """Setup TensorFlow strategy for training."""
    print("Tensorflow: setting up strategy")

    # Setup XLA
    if xla:
        print("XLA Enabled")
        tf.config.optimizer.set_jit(True)

    # Setup mixed precision training
    if fp16:
        print("Mixed Precision Training Enabled")
        policy = tf.keras.mixed_precision.experimental.Policy("mixed_float16")
        tf.keras.mixed_precision.experimental.set_policy(policy)

    # Setup distribution strategy
    gpus = tf.config.list_physical_devices("GPU")
    if no_cuda:
        strategy = tf.distribute.OneDeviceStrategy(device="/cpu:0")
    else:
        if len(gpus) == 0:
            print("One Device Strategy [CPU] Enabled")
            strategy = tf.distribute.OneDeviceStrategy(device="/cpu:0")
        elif len(gpus) == 1:
            print("One Device Strategy [GPU] Enabled")
            strategy = tf.distribute.OneDeviceStrategy(device="/gpu:0")
        elif len(gpus) > 1:
            print("Mirrored Strategy Enabled")
            strategy = tf.distribute.MirroredStrategy()
        else:
            strategy = tf.distribute.get_strategy()

    return strategy

def n_replicas(strategy):
    """Return number of devices."""
    return strategy.num_replicas_in_sync

def create_optimizer(init_lr, num_train_steps, num_warmup_steps, weight_decay_rate, adam_epsilon):
    """Create optimizer and learning rate scheduler."""
    from transformers import AdamWeightDecay
    import math

    optimizer = AdamWeightDecay(
        learning_rate=init_lr,
        weight_decay_rate=weight_decay_rate,
        epsilon=adam_epsilon
    )

    def lr_scheduler(current_step):
        """Learning rate scheduler with warmup and decay."""
        if current_step < num_warmup_steps:
            return init_lr * (current_step / num_warmup_steps)
        else:
            return init_lr * 0.5 * (1 + math.cos(math.pi * (current_step - num_warmup_steps) / (num_train_steps - num_warmup_steps)))

    return optimizer, lr_scheduler

def load_model(args, strategy):
    """Load the pre-trained model."""
    with strategy.scope():
        model = TFT5ForConditionalGeneration.from_pretrained(args.model_name_or_path, from_pt=True)
    return model
