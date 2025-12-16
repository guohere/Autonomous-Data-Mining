import json
import os

# CONFIGURATION
# Replace with your actual debug log filename
DEBUG_LOG_FILE = "debug_log_20251216_1354.json" 
HIGH_CONFIDENCE_THRESHOLD = 0.90  # We want to see rejected items above 80%

def analyze_rejects():
    if not os.path.exists(DEBUG_LOG_FILE):
        print(f"File {DEBUG_LOG_FILE} not found.")
        return

    with open(DEBUG_LOG_FILE, 'r') as f:
        data = json.load(f)

    print(f"--- Analyzing Rejects with Score > {HIGH_CONFIDENCE_THRESHOLD} ---")
    
    count = 0
    for entry in data:
        status = entry.get('status', '')
        score = entry.get('confidence', 0.0)
        
        # Check if it was REJECTED but had a HIGH score
        if "REJECTED" in status and score > HIGH_CONFIDENCE_THRESHOLD:
            count += 1
            print(f"\n[Entry #{count}]")
            print(f"  Paper ID: {entry.get('paper_id')}")
            print(f"  Figure:   {entry.get('figure')}")
            print(f"  Score:    {score}")
            print(f"  Status:   {status}")
            
            # If there was a model output (Logic Check failure), show it
            if 'model_output' in entry:
                print(f"  Logic Reason: {entry.get('model_output')}")

    if count == 0:
        print("No high-confidence rejects found.")
    else:
        print(f"\nTotal high-confidence rejects found: {count}")

if __name__ == "__main__":
    analyze_rejects()