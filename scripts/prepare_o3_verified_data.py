#!/usr/bin/env python3
"""
Prepare training data from rl-rag/verifiable_synthetic_varied_depth_o3_verified dataset.

This script:
1. Loads the dataset from HuggingFace
2. Filters for entries where o3_is_correct is True
3. Converts to training format compatible with train_dr_tulu_shortform.sh
4. Saves locally and optionally uploads to HuggingFace
"""

import json
from pathlib import Path
from datasets import load_dataset, Dataset, DatasetDict
from huggingface_hub import HfApi


def prepare_training_data(
    source_dataset: str = "rl-rag/verifiable_synthetic_varied_depth_o3_verified",
    output_dir: str = "/gpfs/scrubbed/rulins/dr-tulu/data/o3_verified_training",
    upload_to_hf: bool = True,
    hf_repo_name: str = "rl-research/verifiable_synthetic_o3_verified_training",
):
    """
    Prepare training data from the o3 verified dataset.
    
    Args:
        source_dataset: Source HuggingFace dataset path
        output_dir: Local directory to save the processed data
        upload_to_hf: Whether to upload to HuggingFace
        hf_repo_name: HuggingFace repository name for upload
    """
    print(f"Loading dataset from {source_dataset}...")
    ds = load_dataset(source_dataset, split="train")
    print(f"Loaded {len(ds)} examples")
    
    # Filter for o3_is_correct == True
    print("Filtering for o3_is_correct == True...")
    filtered_ds = ds.filter(lambda x: x.get("o3_is_correct", False) == True)
    print(f"After filtering: {len(filtered_ds)} examples")
    
    # Convert to training format
    print("Converting to training format...")
    training_examples = []
    
    for example in filtered_ds:
        # Create messages format: user asks the question
        messages = [
            {
                "role": "user",
                "content": example["question"]
            }
        ]
        
        # Ground truth is the answer
        ground_truth = example["answer"]
        
        training_example = {
            "messages": messages,
            "ground_truth": ground_truth,
            "dataset": "verifiable_synthetic_o3_verified",
            "question_type": "synthetic_varied_depth",
            # Store o3 response for reference (optional)
            "o3_response": example.get("o3_response", ""),
            "o3_parsed_answer": example.get("o3_parsed_answer", ""),
        }
        training_examples.append(training_example)
    
    print(f"Prepared {len(training_examples)} training examples")
    
    # Create dataset
    training_ds = Dataset.from_list(training_examples)
    
    # Create DatasetDict with train_hard split (as expected by training script)
    dataset_dict = DatasetDict({
        "train_hard": training_ds
    })
    
    # Save locally
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save as parquet
    local_path = output_path / "dataset"
    dataset_dict.save_to_disk(str(local_path))
    print(f"Saved dataset to {local_path}")
    
    # Also save as JSONL for inspection
    jsonl_path = output_path / "train_hard.jsonl"
    with open(jsonl_path, "w") as f:
        for ex in training_examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Saved JSONL to {jsonl_path}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("Dataset Summary:")
    print(f"  Total examples: {len(training_examples)}")
    print(f"  Split: train_hard")
    print(f"  Columns: {training_ds.column_names}")
    print("=" * 50)
    
    # Print a sample example
    if training_examples:
        print("\nSample example:")
        sample = training_examples[0]
        print(f"  Question: {sample['messages'][0]['content'][:200]}...")
        print(f"  Ground truth: {sample['ground_truth']}")
    
    # Upload to HuggingFace
    if upload_to_hf:
        print(f"\nUploading to HuggingFace: {hf_repo_name}...")
        try:
            dataset_dict.push_to_hub(hf_repo_name, private=False)
            print(f"Successfully uploaded to {hf_repo_name}")
        except Exception as e:
            print(f"Error uploading to HuggingFace: {e}")
            print("You may need to login with `huggingface-cli login`")
    
    return dataset_dict


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare o3 verified training data")
    parser.add_argument(
        "--source-dataset",
        default="rl-rag/verifiable_synthetic_varied_depth_o3_verified",
        help="Source HuggingFace dataset"
    )
    parser.add_argument(
        "--output-dir",
        default="/gpfs/scrubbed/rulins/dr-tulu/data/o3_verified_training",
        help="Local output directory"
    )
    parser.add_argument(
        "--upload-to-hf",
        action="store_true",
        help="Upload to HuggingFace"
    )
    parser.add_argument(
        "--hf-repo-name",
        default="rl-research/verifiable_synthetic_o3_verified_training",
        help="HuggingFace repository name"
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Don't upload to HuggingFace (just save locally)"
    )
    
    args = parser.parse_args()
    
    prepare_training_data(
        source_dataset=args.source_dataset,
        output_dir=args.output_dir,
        upload_to_hf=args.upload_to_hf and not args.no_upload,
        hf_repo_name=args.hf_repo_name,
    )


