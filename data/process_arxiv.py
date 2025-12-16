import json
from collections import defaultdict

def process_arxiv_jsonl(file_path):
    # Dictionary to store data: arxiv_id -> list of image details
    arxiv_data = defaultdict(list)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # skip empty lines
                if not line.strip():
                    continue
                
                try:
                    entry = json.loads(line)
                    
                    # Extract relevant fields
                    a_id = entry.get('arxiv_id', 'Unknown ID')
                    page = entry.get('page_number', '?')
                    fig = entry.get('figure_number', '?')
                    
                    # Create a readable string for the image
                    image_info = f"Page {page}, Fig {fig}"
                    
                    # Add to the dictionary
                    arxiv_data[a_id].append(image_info)
                    
                except json.JSONDecodeError:
                    print(f"Warning: Could not decode line: {line[:50]}...")
                    continue

        # Print the results
        print(f"{'ARXIV ID':<20} | {'COUNT':<5} | {'IMAGES LIST'}")
        print("-" * 80)
        
        for arxiv_id, images in arxiv_data.items():
            count = len(images)
            # Join the list of images into a single string
            images_str = "; ".join(images)
            print(f"{arxiv_id:<20} | {count:<5} | {images_str}")

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

# --- Usage ---
# Replace 'data.jsonl' with the actual path to your file
if __name__ == "__main__":
    # You can change this filename to match your actual file
    filename = 'data/dataset_full_20251215_2352.jsonl' 
    
    # Create a dummy file for demonstration purposes if it doesn't exist
    # (You can remove this block when running on your real file)
    
    process_arxiv_jsonl(filename)