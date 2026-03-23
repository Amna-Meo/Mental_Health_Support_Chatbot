"""
Evaluation script for the mental health chatbot.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from rouge_score import rouge_scorer
import argparse


def evaluate_model(model_path: str, num_samples: int = 100):
    """
    Evaluate the fine-tuned model on the validation set.

    Args:
        model_path: Path to the fine-tuned model
        num_samples: Number of samples to evaluate
    """
    print(f"Loading model from {model_path}...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)

    model.eval()

    # Load validation dataset
    print("Loading validation dataset...")
    dataset = load_dataset("empathetic_dialogues")
    val_data = dataset['validation'].select(range(min(num_samples, len(dataset['validation']))))

    # Initialize ROUGE scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    perplexities = []

    print(f"Evaluating on {len(val_data)} samples...")

    for example in tqdm(val_data):
        prompt = f"User: {example['prompt']}\nSupporter:"
        reference = example['utterance']

        # Generate response
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Calculate perplexity
            full_text = prompt + reference
            full_inputs = tokenizer(full_text, return_tensors="pt", truncation=True).to(device)
            loss = model(**full_inputs, labels=full_inputs['input_ids']).loss
            perplexity = torch.exp(loss).item()
            perplexities.append(perplexity)

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Supporter:" in generated_text:
            generated_response = generated_text.split("Supporter:")[-1].strip()
        else:
            generated_response = generated_text[len(prompt):].strip()

        # Calculate ROUGE scores
        scores = scorer.score(reference, generated_response)
        for key in rouge_scores:
            rouge_scores[key].append(scores[key].fmeasure)

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    print(f"\nROUGE Scores (averaged over {len(val_data)} samples):")
    for key in rouge_scores:
        avg_score = np.mean(rouge_scores[key])
        print(f"  {key.upper()}: {avg_score:.4f}")

    avg_perplexity = np.mean(perplexities)
    print(f"\nAverage Perplexity: {avg_perplexity:.2f}")

    print("\n" + "="*60)

    # Show some examples
    print("\nSample Generations:")
    print("="*60)

    for i in range(min(3, len(val_data))):
        example = val_data[i]
        prompt = f"User: {example['prompt']}\nSupporter:"

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Supporter:" in generated_text:
            generated_response = generated_text.split("Supporter:")[-1].strip()
        else:
            generated_response = generated_text[len(prompt):].strip()

        print(f"\nExample {i+1}:")
        print(f"User: {example['prompt']}")
        print(f"Reference: {example['utterance']}")
        print(f"Generated: {generated_response}")
        print("-"*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the mental health chatbot")
    parser.add_argument(
        "--model-path",
        type=str,
        default="./mental_health_chatbot",
        help="Path to the fine-tuned model"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of validation samples to evaluate"
    )

    args = parser.parse_args()
    evaluate_model(args.model_path, args.num_samples)
