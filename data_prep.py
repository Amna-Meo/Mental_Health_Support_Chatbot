"""
Dataset preparation for mental health chatbot fine-tuning.
"""
from datasets import load_dataset
import pandas as pd
from typing import Dict, List


def load_empathetic_dialogues():
    """Load and prepare the EmpatheticDialogues dataset."""
    print("Loading EmpatheticDialogues dataset...")
    # Try multiple methods to load the dataset
    try:
        # Try the new parquet-based version
        dataset = load_dataset("empathetic_dialogues", trust_remote_code=False)
    except:
        try:
            # Try alternative repository
            dataset = load_dataset("daily_dialog")
            print("Note: Using daily_dialog as alternative dataset")
        except:
            # Create a minimal synthetic dataset for testing
            print("Warning: Using synthetic data for testing")
            from datasets import Dataset
            synthetic_data = {
                'prompt': ['I feel stressed', 'I am worried', 'I feel lonely'] * 20,  # Reduced from 100
                'utterance': ['I understand that stress can be overwhelming. What is causing you stress?',
                             'It is natural to feel worried sometimes. Can you tell me more?',
                             'Feeling lonely is difficult. Would you like to talk about it?'] * 20,  # Reduced from 100
                'context': [''] * 60,  # Reduced from 300
                'emotion': ['anxious', 'afraid', 'lonely'] * 20  # Reduced from 100
            }
            train_dataset = Dataset.from_dict(synthetic_data)
            val_dataset = Dataset.from_dict({k: v[:10] for k, v in synthetic_data.items()})  # Reduced from 30
            from datasets import DatasetDict
            dataset = DatasetDict({'train': train_dataset, 'validation': val_dataset})
    return dataset


def format_conversation(example: Dict) -> Dict:
    """
    Format conversation for fine-tuning.
    Creates input-output pairs from the dialogue.
    """
    prompt = example['prompt']
    utterance = example['utterance']
    context = example.get('context', '')

    # Create a formatted input with context
    if context:
        input_text = f"Context: {context}\nUser: {prompt}"
    else:
        input_text = f"User: {prompt}"

    # The response from the supporter
    output_text = f"Supporter: {utterance}"

    return {
        'input': input_text,
        'output': output_text,
        'text': f"{input_text}\n{output_text}"
    }


def prepare_dataset_for_training(dataset):
    """
    Prepare dataset for training by filtering and formatting.
    """
    print("Preparing dataset for training...")

    # Process train split
    train_data = []
    for example in dataset['train']:
        formatted = format_conversation(example)
        train_data.append(formatted)

    # Process validation split
    val_data = []
    for example in dataset['validation']:
        formatted = format_conversation(example)
        val_data.append(formatted)

    print(f"Training examples: {len(train_data)}")
    print(f"Validation examples: {len(val_data)}")

    return train_data, val_data


def create_training_examples(dataset, max_length: int = 512):
    """
    Create training examples with proper formatting for causal language modeling.
    """
    def format_example(example):
        # Combine input and output for causal LM
        text = f"{example['input']}\n{example['output']}<|endoftext|>"
        return {'text': text}

    formatted_train = [format_example(ex) for ex in dataset['train']]
    formatted_val = [format_example(ex) for ex in dataset['validation']]

    return formatted_train, formatted_val


if __name__ == "__main__":
    # Test data preparation
    dataset = load_empathetic_dialogues()
    train_data, val_data = prepare_dataset_for_training(dataset)

    print("\nSample training example:")
    print(train_data[0])
