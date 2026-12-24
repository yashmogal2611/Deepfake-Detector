import argparse
import sys
from pathlib import Path
from training import run_full_training_from_splits

# Default model combination for the deepfake detector
DEFAULT_MODELS = [
    "efficientnet_b3",
    "faster_vit_2_224",
    "efficientformer_v2_s1"
]

def main():
    parser = argparse.ArgumentParser(description="Train the deepfake detector ensemble models.")
    parser.add_argument(
        "--dataset", 
        type=str, 
        required=True, 
        help="Path to the dataset directory containing train/val/test splits."
    )
    parser.add_argument(
        "--models", 
        nargs="+", 
        default=DEFAULT_MODELS, 
        help=f"List of model names to train. Available models: {DEFAULT_MODELS}"
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: Dataset path '{dataset_path}' does not exist.")
        sys.exit(1)

    run_full_training_from_splits(
        str(dataset_path),
        model_names=args.models
    )

if __name__ == "__main__":
    main()