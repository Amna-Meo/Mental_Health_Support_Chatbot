"""
Test script to verify installation and basic functionality.
"""
import sys


def test_imports():
    """Test if all required packages are installed."""
    print("Testing imports...")
    required_packages = [
        ('transformers', 'Hugging Face Transformers'),
        ('torch', 'PyTorch'),
        ('datasets', 'Hugging Face Datasets'),
        ('streamlit', 'Streamlit'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
    ]

    all_good = True
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT INSTALLED")
            all_good = False

    return all_good


def test_dataset_access():
    """Test if we can access the EmpatheticDialogues dataset."""
    print("\nTesting dataset access...")
    try:
        from datasets import load_dataset
        print("  Loading EmpatheticDialogues dataset...")
        dataset = load_dataset("empathetic_dialogues", split="train[:10]")
        print(f"  ✓ Successfully loaded {len(dataset)} sample entries")
        return True
    except Exception as e:
        print(f"  ✗ Error loading dataset: {e}")
        return False


def test_model_download():
    """Test if we can download the base model."""
    print("\nTesting base model download...")
    try:
        from transformers import AutoTokenizer
        print("  Downloading DistilGPT-2 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
        print(f"  ✓ Successfully loaded tokenizer (vocab size: {len(tokenizer)})")
        return True
    except Exception as e:
        print(f"  ✗ Error downloading model: {e}")
        return False


def test_cuda():
    """Test CUDA availability."""
    print("\nTesting CUDA availability...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA is available")
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
            print(f"    Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("  ⚠ CUDA not available - training will use CPU (slower)")
        return True
    except Exception as e:
        print(f"  ✗ Error checking CUDA: {e}")
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("Mental Health Chatbot - Installation Test")
    print("="*60 + "\n")

    results = []
    results.append(("Imports", test_imports()))
    results.append(("Dataset Access", test_dataset_access()))
    results.append(("Model Download", test_model_download()))
    results.append(("CUDA", test_cuda()))

    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {test_name}")

    all_passed = all(result[1] for result in results[:-1])  # Exclude CUDA from required

    print("\n" + "="*60)
    if all_passed:
        print("✓ All tests passed! You're ready to train the model.")
        print("\nNext steps:")
        print("  1. python train.py          # Train the model (1-3 hours)")
        print("  2. python cli_chat.py       # Test with CLI")
        print("  3. streamlit run app.py     # Launch web interface")
    else:
        print("✗ Some tests failed. Please install missing dependencies:")
        print("  pip install -r requirements.txt")

    print("="*60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
