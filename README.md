# Mental Health Support Chatbot

A fine-tuned language model that provides empathetic and supportive responses for stress, anxiety, and emotional distress.

## 🎯 Features

- **Fine-tuned on EmpatheticDialogues**: Trained on real human conversations for authentic empathy
- **Multiple Interfaces**: CLI and Streamlit web app
- **Configurable Generation**: Adjust temperature, length, and sampling parameters
- **Safety-First Design**: Built-in crisis detection and resource recommendations
- **Lightweight**: Based on DistilGPT-2 for fast inference

## 📋 Requirements

- Python 3.8+
- 8GB+ RAM (16GB recommended for training)
- GPU recommended but not required

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the project directory
cd Mental_Health_Support_Chatbot

# Run the quick start script
bash quick_start.sh

# Or manually:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Test Setup

```bash
python test_setup.py
```

This verifies all dependencies and dataset access.

### 3. Train the Model

```bash
python train.py
```

**Training time**: 1-3 hours depending on hardware
- With GPU: ~1-2 hours
- CPU only: ~3-5 hours

The model will be saved to `./mental_health_chatbot/`

### 4. Run the Chatbot

**CLI Interface:**
```bash
python cli_chat.py
```

**Web Interface:**
```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## 📁 Project Structure

```
Mental_Health_Support_Chatbot/
├── train.py              # Fine-tuning script
├── cli_chat.py           # Command-line interface
├── app.py                # Streamlit web interface
├── model_utils.py        # Model loading and inference
├── data_prep.py          # Dataset preparation
├── config.py             # Configuration settings
├── evaluate.py           # Model evaluation
├── demo.py               # Demo conversations
├── test_setup.py         # Installation verification
├── requirements.txt      # Python dependencies
├── quick_start.sh        # Setup automation script
└── README.md             # This file
```

## 🎮 Usage Examples

### CLI Chat

```bash
$ python cli_chat.py

Mental Health Support Chatbot
============================================================
I'm here to listen and provide support.
Type 'quit' or 'exit' to end the conversation.
============================================================

You: I've been feeling really stressed about work lately.

Supporter: I hear you. Work stress can be really overwhelming...
```

### Python API

```python
from model_utils import load_chatbot

# Load the chatbot
chatbot = load_chatbot("./mental_health_chatbot")

# Generate a response
response = chatbot.generate_response(
    "I'm feeling anxious about an upcoming presentation",
    temperature=0.7,
    max_length=150
)

print(response)
```

## ⚙️ Configuration

Edit `config.py` to customize:

- **Model selection**: Switch between DistilGPT-2, GPT-2, or Mistral-7B
- **Training parameters**: Batch size, learning rate, epochs
- **Generation settings**: Temperature, top-p, max length
- **Safety features**: Crisis keywords and responses

## 📊 Evaluation

Evaluate the model on validation data:

```bash
python evaluate.py --num-samples 100
```

This calculates:
- ROUGE scores (response quality)
- Perplexity (language modeling performance)
- Sample generations for qualitative review

## 🔧 Advanced Options

### Using a Different Base Model

Edit `train.py` and change:

```python
MODEL_NAME = "gpt2"  # or "mistralai/Mistral-7B-v0.1"
```

### Custom Training Parameters

```bash
# Edit config.py or modify train.py directly
BATCH_SIZE = 16        # Increase if you have more GPU memory
EPOCHS = 5             # More epochs for better quality
LEARNING_RATE = 3e-5   # Lower for more stable training
```

### Generation Parameters

In the Streamlit app or when calling `generate_response()`:

- **Temperature** (0.1-1.0): Higher = more creative, lower = more focused
- **Top-p** (0.1-1.0): Nucleus sampling threshold
- **Max length**: Maximum response length in tokens

## ⚠️ Important Disclaimers

1. **Not a Replacement for Professional Help**: This chatbot is for emotional support only and should not replace professional mental health care.

2. **Crisis Situations**: If you or someone you know is in crisis:
   - **US**: Call 988 (Suicide & Crisis Lifeline)
   - **Text**: HOME to 741741 (Crisis Text Line)
   - **International**: Visit https://www.iasp.info/resources/Crisis_Centres/

3. **Limitations**: The model may occasionally generate inappropriate or unhelpful responses. Always use critical judgment.

## 🛠️ Troubleshooting

### "Out of Memory" during training

- Reduce `BATCH_SIZE` in `config.py` (try 4 or 2)
- Use gradient accumulation
- Switch to a smaller model (DistilGPT-2)

### Model not loading

- Ensure training completed successfully
- Check that `./mental_health_chatbot/` directory exists
- Verify all model files are present

### Slow inference

- Use GPU if available
- Reduce `max_length` parameter
- Use DistilGPT-2 instead of larger models

## 📚 Dataset

This project uses the **EmpatheticDialogues** dataset:
- 25k conversations grounded in emotional situations
- 32 emotion categories
- Human-annotated empathetic responses

Citation:
```
@inproceedings{rashkin2019towards,
  title={Towards Empathetic Open-domain Conversation Models: A New Benchmark and Dataset},
  author={Rashkin, Hannah and Smith, Eric Michael and Li, Margaret and Boureau, Y-Lan},
  booktitle={ACL},
  year={2019}
}
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional safety filters
- Multi-turn conversation context
- Emotion detection
- Integration with mental health resources APIs

## 📄 License

This project is for educational purposes. Please ensure compliance with:
- Hugging Face model licenses
- EmpatheticDialogues dataset terms
- Local regulations regarding mental health applications

## 🙏 Acknowledgments

- Hugging Face for Transformers library
- Facebook AI for EmpatheticDialogues dataset
- The open-source ML community

---

**Remember**: This is a learning project. Always prioritize safety and professional care for mental health concerns.
