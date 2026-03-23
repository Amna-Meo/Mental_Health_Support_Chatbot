#!/bin/bash

echo "=========================================="
echo "Mental Health Support Chatbot - Quick Start"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Train the model: python train.py"
echo "2. Run CLI interface: python cli_chat.py"
echo "3. Run web interface: streamlit run app.py"
echo ""
echo "Note: Training may take 1-3 hours depending on your hardware."
echo "=========================================="
