# Mental Health Support Chatbot - Usage Guide

## Getting Started

### 1. Installation & Setup

```bash
# Navigate to project directory
cd Mental_Health_Support_Chatbot

# Run quick start (creates venv and installs dependencies)
bash quick_start.sh

# Or manually:
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Verify Installation

```bash
python test_setup.py
```

This checks:
- All dependencies are installed
- Dataset access works
- Base model can be downloaded
- GPU availability (optional)

### 3. Train the Model

```bash
python train.py
```

**Expected output:**
```
==============================================================
Mental Health Support Chatbot - Training
==============================================================
Start time: 2026-03-23 18:30:00
Model: distilgpt2
Output directory: ./mental_health_chatbot
==============================================================

✓ GPU detected: NVIDIA GeForce RTX 3080
  Memory: 10.00 GB

Step 1/5: Loading tokenizer and model...
✓ Model loaded successfully

Step 2/5: Loading EmpatheticDialogues dataset...
Loading EmpatheticDialogues dataset...
Training examples: 19533
Validation examples: 2770
✓ Dataset loaded successfully
...
```

**Training time estimates:**
- GPU (RTX 3080 or similar): 1-2 hours
- GPU (older/mobile): 2-3 hours
- CPU only: 3-5 hours

### 4. Test the Chatbot

#### Option A: Command Line Interface

```bash
python cli_chat.py
```

**Example conversation:**
```
==============================================================
Mental Health Support Chatbot
==============================================================
I'm here to listen and provide support.
Type 'quit' or 'exit' to end the conversation.

⚠️  This is not a substitute for professional help.
In crisis? Call 988 (US) or text HOME to 741741
==============================================================

You: I've been feeling really stressed about work lately.

Supporter: I hear you. Work stress can be really overwhelming.
It sounds like you're carrying a lot right now. What aspects
of work are weighing on you the most?

You: I have too many deadlines and can't keep up.

Supporter: That sounds incredibly challenging. Having multiple
deadlines can make it feel like you're drowning. Have you been
able to talk to your manager about your workload?
```

#### Option B: Web Interface (Streamlit)

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

**Features:**
- Clean, modern UI
- Adjustable generation parameters (temperature, length)
- Conversation history
- Crisis resources in sidebar
- Clear conversation button

### 5. Run Demo Conversations

```bash
python demo.py
```

Shows pre-scripted conversations demonstrating the chatbot's capabilities.

### 6. Evaluate Model Performance

```bash
python evaluate.py --num-samples 100
```

**Output includes:**
- ROUGE-1, ROUGE-2, ROUGE-L scores
- Average perplexity
- Sample generated responses vs. references

## Advanced Usage

### Custom Training Configuration

Edit `config.py` before training:

```python
# Use a larger model
MODEL_CONFIG = {
    "base_model": "gpt2",  # or "mistralai/Mistral-7B-v0.1"
    ...
}

# Adjust training parameters
TRAINING_CONFIG = {
    "batch_size": 16,      # Increase if you have more GPU memory
    "epochs": 5,           # More epochs for better quality
    "learning_rate": 3e-5, # Lower for more stable training
    ...
}
```

### Using the Python API

```python
from model_utils import load_chatbot

# Load the chatbot
chatbot = load_chatbot("./mental_health_chatbot")

# Generate a single response
response = chatbot.generate_response(
    user_input="I'm feeling anxious about an upcoming presentation",
    context="Work-related stress",  # Optional
    temperature=0.7,                # 0.1-1.0 (higher = more creative)
    max_length=150,                 # Maximum response length
    top_p=0.9,                      # Nucleus sampling
    enable_safety=True              # Enable crisis detection
)

print(response)
```

### Adjusting Generation Parameters

**Temperature** (0.1 - 1.0):
- Lower (0.3-0.5): More focused, predictable responses
- Medium (0.6-0.8): Balanced creativity and coherence
- Higher (0.8-1.0): More creative, diverse responses

**Top-p** (0.1 - 1.0):
- Controls diversity via nucleus sampling
- 0.9 is a good default
- Lower values = more focused responses

**Max Length**:
- 50-100: Brief responses
- 100-150: Standard responses (recommended)
- 150-300: Longer, more detailed responses

### Safety Features

The chatbot includes built-in safety features:

1. **Crisis Detection**: Automatically detects crisis keywords
2. **Resource Provision**: Provides helpline numbers when needed
3. **Response Validation**: Checks generated responses for harmful content
4. **Input Sanitization**: Cleans and validates user input

To disable safety features (not recommended):

```python
response = chatbot.generate_response(
    user_input="...",
    enable_safety=False
)
```

## Troubleshooting

### Issue: Out of Memory during training

**Solution:**
```python
# In config.py, reduce batch size
TRAINING_CONFIG = {
    "batch_size": 4,  # or even 2
    ...
}
```

Or use gradient accumulation in `train.py`:
```python
training_args = TrainingArguments(
    ...
    gradient_accumulation_steps=4,  # Effective batch size = 4 * 4 = 16
)
```

### Issue: Model generates repetitive responses

**Solution:**
- Increase `temperature` (try 0.8-0.9)
- Adjust `top_p` (try 0.85-0.95)
- The model already uses `no_repeat_ngram_size=3`

### Issue: Responses are too short/long

**Solution:**
```python
response = chatbot.generate_response(
    user_input="...",
    max_length=200,  # Adjust as needed
)
```

### Issue: Training is very slow

**Solutions:**
1. Use a smaller model: `distilgpt2` instead of `gpt2`
2. Reduce dataset size in `data_prep.py`:
   ```python
   train_data = train_data[:10000]  # Use subset
   ```
3. Reduce epochs in `config.py`
4. Use mixed precision training (already enabled with fp16)

### Issue: Model not found error

**Check:**
1. Training completed successfully
2. `./mental_health_chatbot/` directory exists
3. Directory contains: `config.json`, `pytorch_model.bin`, `tokenizer.json`

```bash
ls -la ./mental_health_chatbot/
```

## Best Practices

### For Training:
1. Start with default settings
2. Monitor validation loss - stop if it plateaus
3. Save checkpoints regularly (already configured)
4. Use GPU if available for faster training

### For Inference:
1. Keep temperature between 0.6-0.8 for balanced responses
2. Enable safety features in production
3. Log conversations for quality monitoring
4. Always include crisis resources in your interface

### For Deployment:
1. Test thoroughly with diverse inputs
2. Include clear disclaimers
3. Provide easy access to professional resources
4. Monitor for inappropriate responses
5. Have a human review process

## Performance Benchmarks

**Training (DistilGPT-2, 3 epochs):**
- RTX 3080: ~1.5 hours
- RTX 2060: ~2.5 hours
- CPU (8 cores): ~4 hours

**Inference (per response):**
- GPU: 0.5-1 second
- CPU: 2-4 seconds

**Model Size:**
- DistilGPT-2: ~350MB
- GPT-2: ~550MB
- Mistral-7B: ~14GB

## Next Steps

1. **Improve the model:**
   - Train for more epochs
   - Use a larger base model
   - Fine-tune on domain-specific data

2. **Enhance features:**
   - Add conversation history context
   - Implement emotion detection
   - Add multi-language support

3. **Deploy:**
   - Containerize with Docker
   - Deploy to cloud (AWS, GCP, Azure)
   - Add authentication and logging

4. **Evaluate:**
   - Collect user feedback
   - A/B test different models
   - Monitor response quality

## Resources

- **Hugging Face Transformers**: https://huggingface.co/docs/transformers
- **EmpatheticDialogues Dataset**: https://github.com/facebookresearch/EmpatheticDialogues
- **Streamlit Documentation**: https://docs.streamlit.io
- **Crisis Resources**: https://www.iasp.info/resources/Crisis_Centres/

## Support

For issues or questions:
1. Check this guide first
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Verify model training completed successfully

---

**Remember**: This is an educational project. Always prioritize user safety and professional mental health resources.
