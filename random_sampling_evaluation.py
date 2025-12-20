import json
import random
import os

# Set seed for reproducibility (Evidence of Fairness)
random.seed(63)  # Use your Exam ID as the seed!

# Load your final dataset
with open('data/dataset_63.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Get all keys and select 25 random ones
all_keys = list(data.keys())
sample_keys = random.sample(all_keys, 25)

print(f"--- VALIDATION SET (n={len(sample_keys)}) ---")
for key in sample_keys:
    entry = data[key]
    print(f"\nImage File: {key}")
    print(f"Gates: {entry['quantum_gates']}")
    print(f"Algo:  {entry['quantum_problem']}")
    print("-" * 30)