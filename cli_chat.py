"""
Command-line interface for the mental health support chatbot.
"""
import argparse
from model_utils import load_chatbot


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Mental Health Support Chatbot - CLI Interface"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./mental_health_chatbot",
        help="Path to the fine-tuned model"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0.0-1.0)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=150,
        help="Maximum response length"
    )

    args = parser.parse_args()

    # Load chatbot
    try:
        chatbot = load_chatbot(args.model_path)
        chatbot.chat()
    except Exception as e:
        print(f"Error loading chatbot: {e}")
        print("\nMake sure you've trained the model first by running: python train.py")


if __name__ == "__main__":
    main()
