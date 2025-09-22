import tensorflow as tf
from datasets import load_dataset
from transformers import RobertaTokenizer

def download_dataset(cache_dir):
    """Download the MBPP dataset."""
    _url = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
    dataset_path = tf.keras.utils.get_file("mbpp.jsonl", origin=_url, cache_dir=cache_dir, cache_subdir=cache_dir)
    return dataset_path

def convert_examples_to_features(examples, tokenizer, args):
    """Convert examples to features for model training."""
    texts = examples['text']
    codes = examples['code']

    # Encode texts by prepending the task prefix
    inputs = [args.prefix + text for text in texts]
    model_inputs = tokenizer(inputs, max_length=args.max_input_length, padding="max_length", truncation=True)

    # Encode codes
    labels = tokenizer(codes, max_length=args.max_target_length, padding="max_length", truncation=True).input_ids

    # Replace padding token ids with -100 for loss calculation
    labels_with_ignore_index = []
    for labels_example in labels:
        labels_example = [label if label != 0 else -100 for label in labels_example]
        labels_with_ignore_index.append(labels_example)
    model_inputs["labels"] = labels_with_ignore_index

    return model_inputs

def get_train_tfdataset(train_dataset, num_train_examples, args, strategy):
    """Convert train dataset to TensorFlow dataset."""
    columns = ['input_ids', 'attention_mask', 'labels']
    train_dataset.set_format(type='tensorflow', columns=columns)

    return_types = {'input_ids': tf.int32, 'attention_mask': tf.int32, 'labels': tf.int32}
    return_shapes = {
        'input_ids': tf.TensorShape([None]),
        'attention_mask': tf.TensorShape([None]),
        'labels': tf.TensorShape([None])
    }

    tf_dataset = tf.data.Dataset.from_generator(lambda: train_dataset, return_types, return_shapes)

    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.OFF
    tf_dataset = tf_dataset.with_options(options)

    ds = (
        tf_dataset.repeat()
        .shuffle(num_train_examples, seed=args.seed)
        .batch(args.train_batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return strategy.experimental_distribute_dataset(ds)

def get_validation_tfdataset(eval_dataset, num_validation_examples, args, strategy):
    """Convert validation dataset to TensorFlow dataset."""
    columns = ['input_ids', 'attention_mask', 'labels']
    eval_dataset.set_format(type='tensorflow', columns=columns)

    return_types = {'input_ids': tf.int32, 'attention_mask': tf.int32, 'labels': tf.int32}
    return_shapes = {
        'input_ids': tf.TensorShape([None]),
        'attention_mask': tf.TensorShape([None]),
        'labels': tf.TensorShape([None])
    }

    tf_dataset = tf.data.Dataset.from_generator(lambda: eval_dataset, return_types, return_shapes)

    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.OFF
    tf_dataset = tf_dataset.with_options(options)

    ds = (
        tf_dataset.repeat()
        .batch(args.validation_batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return strategy.experimental_distribute_dataset(ds)
