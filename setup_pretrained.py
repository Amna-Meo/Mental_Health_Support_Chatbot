#!/usr/bin/env python3
"""
Setup script to download and save pre-trained model without fine-tuning.
Use this when memory is too limited for training.
"""
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

MODEL_NAME = "distilgpt2"
OUTPUT_DIR = "./mental_health_chatbot"

def setup_pretrained_model():
    """Download and save pre-trained model."""
    print("="*60)
    print("Setting up pre-trained model (no fine-tuning)")
    print("="*60)
    print(f"Model: {MODEL_NAME}")
    print(f"Output: {OUTPUT_DIR}\n")

    print("Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    print("Downloading model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    print(f"\nSaving to {OUTPUT_DIR}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tokenizer.save_pretrained(OUTPUT_DIR)
    model.save_pretrained(OUTPUT_DIR)

    print("\n" + "="*60)
    print("✓ Pre-trained model ready!")
    print("="*60)
    print("\nNote: This model is NOT fine-tuned on mental health data.")
    print("It will work but responses may not be as empathetic.")
    print("\nYou can now run:")
    print("  python quick_test.py")
    print("  python cli_chat.py")
    print("  streamlit run app.py")
    print("="*60)

if __name__ == "__main__":
    setup_pretrained_model()
