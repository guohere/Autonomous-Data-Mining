import json
import os
import config

# Path to your "messy" file
BAD_FILE = os.path.join(config.DATA_DIR, f"dataset_63_20251218_0727.jsonl") 
# Path for the clean output
RESCUED_FILE = os.path.join(config.DATA_DIR, f"dataset_{config.EXAM_ID}_rescued.json")

def rescue_data():
    print(f"--- RESCUING DATA FROM: {BAD_FILE} ---")
    
    if not os.path.exists(BAD_FILE):
        print("File not found.")
        return

    # 1. Read the entire file content
    with open(BAD_FILE, 'r', encoding='utf-8') as f:
        raw_data = f.read()

    print(f"File Size: {len(raw_data) / 1024 / 1024:.2f} MB")
    print("Parsing concatenated JSON objects (this might take a moment)...")

    # 2. Parse the stream of JSON objects
    decoder = json.JSONDecoder()
    pos = 0
    all_snapshots = []

    while pos < len(raw_data):
        try:
            # Check for whitespace to avoid "JSONDecodeError: Expecting value"
            if raw_data[pos].isspace():
                pos += 1
                continue
            
            # Extract the next valid JSON object
            obj, idx = decoder.raw_decode(raw_data[pos:])
            all_snapshots.append(obj)
            pos += idx
        except json.JSONDecodeError:
            # If we hit garbage at the end, stop
            break

    print(f"Found {len(all_snapshots)} snapshots in the file.")

    if not all_snapshots:
        print("Error: No valid JSON found!")
        return

    # 3. The LAST snapshot is the Accumulator with ALL the data
    final_dataset = all_snapshots[-1]
    
    print(f"The final snapshot contains {len(final_dataset)} unique images.")
    
    # 4. Save the Clean File
    with open(RESCUED_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=4, ensure_ascii=False)

    print(f"✅ Success! Clean dataset saved to: {RESCUED_FILE}")
    print("Use this file for your validation and submission.")

if __name__ == "__main__":
    rescue_data()