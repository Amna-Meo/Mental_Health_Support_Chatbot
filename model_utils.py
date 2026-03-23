"""
Enhanced model utilities with safety features.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional
from safety_utils import detect_crisis, get_crisis_response, sanitize_input, validate_response


class MentalHealthChatbot:
    """Wrapper class for the mental health support chatbot with safety features."""

    def __init__(self, model_path: str = "./mental_health_chatbot"):
        """Initialize the chatbot with a trained model."""
        print(f"Loading model from {model_path}...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)

        self.model.eval()
        print("Model loaded successfully!")

    def generate_response(
        self,
        user_input: str,
        context: Optional[str] = None,
        max_length: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        enable_safety: bool = True
    ) -> str:
        """
        Generate an empathetic response to user input with safety checks.

        Args:
            user_input: The user's message
            context: Optional context about the situation
            max_length: Maximum length of generated response
            temperature: Sampling temperature (higher = more creative)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            enable_safety: Enable safety checks and crisis detection

        Returns:
            Generated supportive response
        """
        # Sanitize input
        if enable_safety:
            user_input = sanitize_input(user_input)

            # Check for crisis keywords
            if detect_crisis(user_input):
                return get_crisis_response()

        # Format the prompt
        if context:
            prompt = f"Context: {context}\nUser: {user_input}\nSupporter:"
        else:
            prompt = f"User: {user_input}\nSupporter:"

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
                no_repeat_ngram_size=3,
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the response part
        if "Supporter:" in generated_text:
            response = generated_text.split("Supporter:")[-1].strip()
        else:
            response = generated_text[len(prompt):].strip()

        # Validate response
        if enable_safety:
            is_valid, reason = validate_response(response)
            if not is_valid:
                response = "I want to make sure I'm providing helpful support. Could you tell me more about what you're experiencing?"

        return response

    def chat(self):
        """Interactive chat loop for CLI."""
        print("\n" + "="*60)
        print("Mental Health Support Chatbot")
        print("="*60)
        print("I'm here to listen and provide support.")
        print("Type 'quit' or 'exit' to end the conversation.")
        print("\n⚠️  This is not a substitute for professional help.")
        print("In crisis? Call 988 (US) or text HOME to 741741")
        print("="*60 + "\n")

        conversation_history = []

        while True:
            user_input = input("You: ").strip()

            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\nSupporter: Take care of yourself. Remember, it's okay to seek help when you need it.")
                break

            if not user_input:
                continue

            # Generate response
            response = self.generate_response(user_input)

            print(f"\nSupporter: {response}\n")

            # Store in history
            conversation_history.append({
                'user': user_input,
                'bot': response
            })


def load_chatbot(model_path: str = "./mental_health_chatbot") -> MentalHealthChatbot:
    """Load and return a chatbot instance."""
    return MentalHealthChatbot(model_path)


if __name__ == "__main__":
    # Test the chatbot
    chatbot = load_chatbot()
    chatbot.chat()
