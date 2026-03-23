"""
Demo script to test the chatbot with sample conversations.
"""
from model_utils import MentalHealthChatbot
import time


def demo_conversation():
    """Run a demo conversation with predefined inputs."""
    print("\n" + "="*60)
    print("DEMO: Mental Health Support Chatbot")
    print("="*60)
    print("\nThis demo shows sample conversations with the chatbot.")
    print("Note: You need to train the model first using train.py\n")

    # Sample conversations
    conversations = [
        {
            "context": "Feeling stressed about work",
            "messages": [
                "I've been feeling really overwhelmed with work lately.",
                "I can't seem to focus on anything and I'm falling behind.",
                "Thank you, that helps a bit."
            ]
        },
        {
            "context": "Anxiety about social situations",
            "messages": [
                "I get really anxious when I have to talk to new people.",
                "What if they judge me or think I'm weird?",
            ]
        },
        {
            "context": "Feeling lonely",
            "messages": [
                "I've been feeling really lonely lately.",
                "All my friends seem busy and I don't want to bother them.",
            ]
        }
    ]

    try:
        chatbot = MentalHealthChatbot()

        for i, conv in enumerate(conversations, 1):
            print(f"\n{'='*60}")
            print(f"Conversation {i}: {conv['context']}")
            print('='*60)

            for message in conv['messages']:
                print(f"\nYou: {message}")
                time.sleep(0.5)

                response = chatbot.generate_response(
                    message,
                    context=conv['context']
                )

                print(f"Supporter: {response}")
                time.sleep(1)

            print("\n" + "-"*60)

    except Exception as e:
        print(f"\nError: {e}")
        print("\nPlease train the model first by running:")
        print("  python train.py")


if __name__ == "__main__":
    demo_conversation()
