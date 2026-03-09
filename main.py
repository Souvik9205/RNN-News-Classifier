import sys
import os
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from preprocess import load_and_prepare
from train import main as train_model
from eval import load_artifacts, evaluate_model


def main():
    print("=" * 60)
    print("RNN News Classifier Pipeline")
    print("=" * 60)
    
    # Stage 1: Preprocessing
    print("\n[STAGE 1/3] Starting Preprocessing...")
    print("-" * 60)
    try:
        df_processed = load_and_prepare()
        print(f"✓ Preprocessing completed. Dataset shape: {df_processed.shape}")
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        return False
    
    # Stage 2: Training
    print("\n[STAGE 2/3] Starting Model Training...")
    print("-" * 60)
    try:
        train_model()
        print("✓ Training completed successfully")
    except Exception as e:
        print(f"✗ Training failed: {e}")
        return False
    
    # Stage 3: Evaluation
    print("\n[STAGE 3/3] Starting Model Evaluation...")
    print("-" * 60)
    try:
        model, tokenizer, encoder = load_artifacts()
        evaluate_model(model, tokenizer, encoder)
        print("✓ Evaluation completed successfully")
    except Exception as e:
        print(f"✗ Evaluation failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("Pipeline execution completed successfully!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
