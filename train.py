"""
Training script with progress tracking and better error handling.
"""
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from data_prep import load_empathetic_dialogues, prepare_dataset_for_training
import os
from datetime import datetime


# Configuration
MODEL_NAME = "distilgpt2"  # Can also use "gpt2" or "mistralai/Mistral-7B-v0.1"
OUTPUT_DIR = "./mental_health_chatbot"
MAX_LENGTH = 128  # Reduced from 256
BATCH_SIZE = 2    # Reduced from 8
EPOCHS = 1        # Reduced from 3
LEARNING_RATE = 5e-5


def tokenize_function(examples, tokenizer):
    """Tokenize the text examples."""
    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=MAX_LENGTH,
        padding='max_length'
    )


def train_model():
    """Main training function with progress tracking."""
    print("="*60)
    print("Mental Health Support Chatbot - Training")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {MODEL_NAME}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60 + "\n")

    # Check for GPU
    if torch.cuda.is_available():
        print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    else:
        print("⚠ No GPU detected. Training will use CPU (slower)\n")

    # Load tokenizer and model
    print("Step 1/5: Loading tokenizer and model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        # Set pad token if not exists
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

        # Resize token embeddings if needed
        model.resize_token_embeddings(len(tokenizer))
        print("✓ Model loaded successfully\n")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return

    # Load and prepare dataset
    print("Step 2/5: Loading EmpatheticDialogues dataset...")
    try:
        dataset = load_empathetic_dialogues()
        train_data, val_data = prepare_dataset_for_training(dataset)
        print("✓ Dataset loaded successfully\n")
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return

    # Convert to HuggingFace Dataset format
    print("Step 3/5: Preparing datasets...")
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)

    # Tokenize datasets
    print("  Tokenizing training data...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )

    print("  Tokenizing validation data...")
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names
    )
    print("✓ Datasets prepared\n")

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, not masked LM
    )

    # Training arguments
    print("Step 4/5: Configuring training...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=f"{OUTPUT_DIR}/logs",
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=500,
        save_steps=1000,
        save_total_limit=2,
        learning_rate=LEARNING_RATE,
        fp16=torch.cuda.is_available(),
        report_to="none",
        load_best_model_at_end=True,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    print("✓ Training configured\n")

    # Train
    print("Step 5/5: Training model...")
    print("="*60)
    print("This may take 1-3 hours depending on your hardware.")
    print("You can monitor progress below:")
    print("="*60 + "\n")

    try:
        trainer.train()
        print("\n✓ Training completed successfully!\n")
    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        return

    # Save final model
    print("Saving model...")
    try:
        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"✓ Model saved to: {OUTPUT_DIR}\n")
    except Exception as e:
        print(f"✗ Error saving model: {e}")
        return

    print("="*60)
    print("Training Complete!")
    print("="*60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nNext steps:")
    print("  1. Test with CLI: python cli_chat.py")
    print("  2. Launch web app: streamlit run app.py")
    print("  3. Evaluate model: python evaluate.py")
    print("="*60)


if __name__ == "__main__":
    train_model()
