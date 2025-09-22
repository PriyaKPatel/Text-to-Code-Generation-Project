import random
from datasets import load_dataset
from transformers import TFT5ForConditionalGeneration, RobertaTokenizer

def run_predict(args, text):
    """Run prediction on given text."""
    # Load saved model and tokenizer
    model = TFT5ForConditionalGeneration.from_pretrained(args.save_dir)
    tokenizer = RobertaTokenizer.from_pretrained(args.save_dir)

    # Encode text
    query = args.prefix + text
    encoded_text = tokenizer(query, return_tensors='tf', padding='max_length', truncation=True, max_length=args.max_input_length)

    # Generate code
    generated_code = model.generate(
        encoded_text["input_ids"],
        attention_mask=encoded_text["attention_mask"],
        max_length=args.max_target_length,
        top_p=0.95,
        top_k=50,
        repetition_penalty=2.0,
        num_return_sequences=1
    )

    # Decode generated tokens
    decoded_code = tokenizer.decode(generated_code.numpy()[0], skip_special_tokens=True)
    return decoded_code

def predict_from_dataset(args):
    """Predict code from dataset samples."""
    dataset = load_dataset('json', data_files=f"{args.cache_dir}/mbpp.jsonl")
    dataset = dataset['train'].train_test_split(0.1, shuffle=False)
    test_dataset = dataset['test']

    # Randomly select an index
    index = random.randint(0, len(test_dataset))
    text = test_dataset[index]['text']
    code = test_dataset[index]['code']

    # Run prediction
    decoded_code = run_predict(args, text)

    print("#" * 25)
    print("QUERY: ", text)
    print()
    print('#' * 25)
    print("ORIGINAL: ")
    print("\n", code)
    print()
    print('#' * 25)
    print("GENERATED: ")
    print("\n", decoded_code)

def predict_from_text(args, text):
    """Predict code from custom text."""
    decoded_code = run_predict(args, text)
    print("#" * 25)
    print("QUERY: ", text)
    print()
    print('#' * 25)
    print("GENERATED: ")
    print("\n", decoded_code)
