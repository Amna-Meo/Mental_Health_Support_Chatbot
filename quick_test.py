#!/usr/bin/env python3
"""
Quick test script to verify the chatbot works after training.
"""
import sys
import os


def quick_test():
    """Run a quick test of the chatbot."""
    print("="*60)
    print("Quick Test - Mental Health Chatbot")
    print("="*60 + "\n")

    # Check if model exists
    model_path = "./mental_health_chatbot"
    if not os.path.exists(model_path):
        print("✗ Model not found!")
        print(f"  Expected location: {model_path}")
        print("\nPlease train the model first:")
        print("  python train.py")
        return False

    print(f"✓ Model directory found: {model_path}\n")

    # Try to load the model
    print("Loading model...")
    try:
        from model_utils import load_chatbot
        chatbot = load_chatbot(model_path)
        print("✓ Model loaded successfully!\n")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

    # Test with sample inputs
    test_inputs = [
        "I've been feeling stressed lately.",
        "I'm worried about my exams.",
        "I feel lonely sometimes."
    ]

    print("Testing with sample inputs:")
    print("-"*60 + "\n")

    for i, test_input in enumerate(test_inputs, 1):
        print(f"Test {i}:")
        print(f"  Input: {test_input}")

        try:
            response = chatbot.generate_response(
                test_input,
                max_length=100,
                temperature=0.7
            )
            print(f"  Response: {response}")
            print()
        except Exception as e:
            print(f"  ✗ Error: {e}\n")
            return False

    print("="*60)
    print("✓ All tests passed!")
    print("="*60)
    print("\nYour chatbot is working correctly!")
    print("\nNext steps:")
    print("  • Run CLI: python cli_chat.py")
    print("  • Run web app: streamlit run app.py")
    print("  • Run evaluation: python evaluate.py")
    print("="*60)

    return True


if __name__ == "__main__":
    success = quick_test()
    sys.exit(0 if success else 1)
