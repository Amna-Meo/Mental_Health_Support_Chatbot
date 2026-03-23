#!/bin/bash

# Mental Health Chatbot - Installation Status Check
# Run this to check if installation is complete

echo "Checking installation status..."
echo ""

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found"
    echo "   Run: python3 -m venv venv"
    exit 1
fi

echo "✓ Virtual environment exists"

# Activate and check packages
source venv/bin/activate

echo ""
echo "Checking installed packages..."
echo ""

packages=("torch" "transformers" "datasets" "streamlit" "pandas" "numpy")

all_installed=true
for pkg in "${packages[@]}"; do
    if python -c "import $pkg" 2>/dev/null; then
        echo "✓ $pkg installed"
    else
        echo "❌ $pkg not installed"
        all_installed=false
    fi
done

echo ""
if [ "$all_installed" = true ]; then
    echo "✅ All packages installed successfully!"
    echo ""
    echo "Next steps:"
    echo "  1. Activate venv: source venv/bin/activate"
    echo "  2. Test setup: python test_setup.py"
    echo "  3. Train model: python train.py"
else
    echo "⏳ Installation still in progress..."
    echo "   Wait for 'pip install' to complete"
    echo "   This may take 10-20 minutes for large packages"
fi
