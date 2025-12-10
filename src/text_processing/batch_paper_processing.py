# main.py
import csv
import argparse

import os
import sys
import json

# Get the directory of the current script (src/text_processing)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory (src)
parent_dir = os.path.dirname(current_dir)

# Add the parent directory to sys.path so Python can find 'utils.py'
sys.path.append(parent_dir)

from utils import QuantumPaperParser, load_arxiv_papers, download_arxiv_paper
from quantum_analysis import QuantumKnowledgeBase

# --- CONFIGURATION ---
EXAM_ID = "63"  
# ... existing imports ...

# 1. current_dir is ".../src/text_processing"
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. parent_dir is ".../src"
parent_dir = os.path.dirname(current_dir)

# 3. NEW: Get the project root by going up one more level (".../NLP")
project_root = os.path.dirname(parent_dir)

# --- CONFIGURATION ---
EXAM_ID = "63"

# 4. Join the root path with your filename
PAPER_LIST_FILE = os.path.join(project_root, "paper_list_63.txt")
CSV_OUTPUT_FILE = os.path.join(project_root, f"paper_list_counts_{EXAM_ID}.csv")

# Batch Control (Process only a subset)
START_INDEX = 0
END_INDEX = 5  # Set to None to run all

def update_csv_log(csv_path, paper_id, count):
    """Appends the result to the CSV file immediately."""
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Write header if new file
        if not file_exists:
            writer.writerow(["Arxiv ID", "Extracted Images"])
        writer.writerow([paper_id, count])

def main():
    # 1. Load the "Brain" (Heavy model, load once)
    print("[System] Initializing Hybrid AI Engine...")
    kb_engine = QuantumKnowledgeBase()

    # 2. Load and Slice Paper List
    all_papers = load_arxiv_papers(PAPER_LIST_FILE)
    if not all_papers:
        print("No papers found. Check filename.")
        return

    # Apply Batch Slicing
    target_papers = all_papers[START_INDEX:END_INDEX] if END_INDEX else all_papers[START_INDEX:]
    print(f"[System] Processing {len(target_papers)} papers (Index {START_INDEX} to {END_INDEX})...\n")

    # 3. Main Processing Loop
    total_circuits_collected = 0
    
    for paper_id in target_papers:
        print(f"--- Processing {paper_id} ---")
        
        # A. Download
        pdf_path = download_arxiv_paper(paper_id)
        if not pdf_path:
            # Log as 0 if download fails [cite: 65]
            update_csv_log(CSV_OUTPUT_FILE, paper_id, 0)
            continue

        valid_circuit_count = 0
        
        try:
            # B. Initialize Parser with the AI Engine
            parser = QuantumPaperParser(pdf_path, paper_id, kb_engine)
            
            # C. Extract Metadata & Filter
            raw_metadata, clean_text = parser.extract_metadata()
            
            # Filter: Keep only "Circuit-like" figures
            final_metadata = []
            for item in raw_metadata:
                caption = item['caption_text']
                
                # USE THE AI FILTER HERE
                if kb_engine.is_potential_circuit(caption):
                    final_metadata.append(item)
                else:
                    print(f"   [Skip] Figure {item['figure_number']} seems to be a plot/graph.")

            valid_circuit_count = len(final_metadata)
            
            # D. Extract Images (Only for the valid ones)
            # You might need to adjust extract_figures to accept a filter list, 
            # or just filter the saved files afterwards. 
            # For now, let's assume extract_figures grabs everything, and we just report the count of *relevant* ones.
            # ideally, update extract_figures to check the caption filter too.
            saved_images = parser.extract_figures() 
            
            # E. Save JSON Dataset
            if valid_circuit_count > 0:
                json_path = os.path.join(parser.output_folder, "dataset.json")
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(final_metadata, f, indent=4)
                print(f"   [Data] Saved {valid_circuit_count} circuit entries to JSON.")
            
            parser.close()
            
        except Exception as e:
            print(f"   [Error] Failed to process {paper_id}: {e}")
            valid_circuit_count = 0

        # F. Log to CSV (Requirement )
        update_csv_log(CSV_OUTPUT_FILE, paper_id, valid_circuit_count)
        total_circuits_collected += valid_circuit_count
        print(f"   [Status] Count: {valid_circuit_count} | Total Collected: {total_circuits_collected}\n")
        
        # Stop condition [cite: 59]
        if total_circuits_collected >= 250:
            print("[Success] Reached 250 images. Stopping early.")
            break

if __name__ == "__main__":
    main()