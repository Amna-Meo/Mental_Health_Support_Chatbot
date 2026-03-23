"""
Configuration file for the mental health chatbot.
"""

# Model configuration
MODEL_CONFIG = {
    "base_model": "distilgpt2",  # Options: "distilgpt2", "gpt2", "mistralai/Mistral-7B-v0.1"
    "output_dir": "./mental_health_chatbot",
    "max_length": 256,
}

# Training configuration
TRAINING_CONFIG = {
    "batch_size": 8,
    "epochs": 3,
    "learning_rate": 5e-5,
    "warmup_steps": 500,
    "weight_decay": 0.01,
    "logging_steps": 100,
    "eval_steps": 500,
    "save_steps": 1000,
}

# Generation configuration
GENERATION_CONFIG = {
    "max_length": 150,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "no_repeat_ngram_size": 3,
}

# Safety guidelines
SAFETY_PROMPTS = [
    "If you're experiencing a crisis, please contact a mental health professional immediately.",
    "Remember, this is a support tool and not a replacement for professional help.",
    "Your feelings are valid, and it's okay to seek professional support.",
]

# Crisis keywords that should trigger additional resources
CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end it all", "want to die",
    "self-harm", "hurt myself", "no reason to live"
]

# Crisis response template
CRISIS_RESPONSE = """
I'm really concerned about what you're sharing. Your safety is the most important thing right now.

Please reach out to a crisis helpline immediately:
- National Suicide Prevention Lifeline: 988 (US)
- Crisis Text Line: Text HOME to 741741
- International: https://www.iasp.info/resources/Crisis_Centres/

You don't have to face this alone. Professional help is available 24/7.
"""
