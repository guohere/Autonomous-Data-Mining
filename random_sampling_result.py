import json
import random

# 1. Load your final dataset
with open('data/dataset_63.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 2. Set Seed = Your Exam ID (Fairness Proof)
random.seed(63) 

# 3. Pick 25 Random Keys
keys = list(data.keys())
sample_keys = random.sample(keys, 25)

# 4. Print for you to grade
print(f"--- VALIDATION BATCH (10% Sample, N={len(sample_keys)}) ---")
for key in sample_keys:
    entry = data[key]
    print(f"\nImage: {key}")
    print(f"Gates: {entry['quantum_gates']}")
    print(f"Problem: {entry['quantum_problem']}")
    print(f"Context Snippet: {entry['descriptions'][0][:50]}...") 