import csv
import os
import sys
import json
import time
import random
from tqdm import tqdm  # The progress bar library

# --- PATH SETUP ---
# 1. current_dir is ".../src/text_processing"
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. parent_dir is ".../src"
parent_dir = os.path.dirname(current_dir)

# 3. Add parent directory to sys.path so Python can find 'utils.py'
sys.path.append(parent_dir)

# 4. Project root is ".../NLP" (One level up from src)
project_root = os.path.dirname(parent_dir)

from ai_judge import CircuitJudge
from utils import QuantumPaperParser, load_arxiv_papers, download_arxiv_paper
from quantum_analysis import QuantumKnowledgeBase

# --- CONFIGURATION ---
EXAM_ID = "63"
# Robust path joining
PAPER_LIST_FILE = os.path.join(project_root, "paper_list_63.txt")
CSV_OUTPUT_FILE = os.path.join(project_root, f"paper_list_counts_{EXAM_ID}.csv")

# Batch Control (Process only a subset)
START_INDEX = 0
END_INDEX = 21  # Set to None to run all

def update_csv_log(csv_path, paper_id, count):
    """Appends the result to the CSV file immediately."""
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Arxiv ID", "Extracted Images"])
        writer.writerow([paper_id, count])

def main():
    # 1. Load the "Brain"
    print("[System] Initializing Hybrid AI Engine...")
    kb_engine = QuantumKnowledgeBase()
    judge = CircuitJudge(threshold=0.30)

    # 2. Load Paper List
    if not os.path.exists(PAPER_LIST_FILE):
        print(f"[Error] File not found: {PAPER_LIST_FILE}")
        return

    all_papers = load_arxiv_papers(PAPER_LIST_FILE)
    if not all_papers:
        print("No papers found in list.")
        return

    # Apply Batch Slicing
    target_papers = all_papers[START_INDEX:END_INDEX] if END_INDEX else all_papers[START_INDEX:]
    print(f"[System] Processing {len(target_papers)} papers (Index {START_INDEX} to {END_INDEX})...\n")

    # 3. Main Processing Loop
    total_circuits_collected = 0
    
    # WRAPPER: tqdm creates the progress bar
    # We use 'with' so it cleans up automatically
    with tqdm(total=len(target_papers), desc="Processing Papers", unit="paper") as pbar:
        
        for paper_id in target_papers:
            # Use pbar.write() instead of print() to avoid breaking the bar layout
            # pbar.write(f"--- Starting {paper_id} ---")

            # A. Download
            pdf_path = download_arxiv_paper(paper_id)
            if not pdf_path:
                update_csv_log(CSV_OUTPUT_FILE, paper_id, 0)
                pbar.update(1) 
                continue

            valid_circuit_count = 0
            
            try:
                # B. Initialize Parser
                parser = QuantumPaperParser(pdf_path, paper_id, kb_engine)
                
                # C. Extract Metadata & Filter
                raw_metadata, clean_text = parser.extract_metadata()
                print(f"\n[CRITICAL DEBUG] The text inside the PDF is:\n'{clean_text}'\n")
                pbar.write(f"   [DEBUG] Paper {paper_id}: Found {len(raw_metadata)} figures. Text length: {len(clean_text)} chars")

                final_metadata = []
                for item in raw_metadata:
                    caption = item.get('caption_text', '')
                    score = judge.model.encode(caption) # ... (pseudo code)
                    print(f"CAPTION: {caption[:60]}... \nSCORE: {score:.4f}\n")
                    
                    if judge.is_circuit(caption):
                                                # Inside your processing loop
                        final_metadata.append(item)

                valid_circuit_count = len(final_metadata)
                
                # D. Extract Images
                parser.extract_figures() 
                
                # E. Save JSON Dataset
                if valid_circuit_count > 0:
                    json_path = os.path.join(parser.output_folder, "dataset.json")
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(final_metadata, f, indent=4)
                
                parser.close()
                
            except Exception as e:
                pbar.write(f"[Error] {paper_id}: {e}")
                valid_circuit_count = 0

            # F. Log to CSV
            update_csv_log(CSV_OUTPUT_FILE, paper_id, valid_circuit_count)
            total_circuits_collected += valid_circuit_count
            
            # G. Check Stop Condition
            if total_circuits_collected >= 250:
                pbar.write("[Success] Reached 250 images. Stopping early.")
                break

            # --- THE SLEEP TIMER ---
            # Random wait between 3 and 5 seconds to look human/polite
            sleep_time = random.uniform(3, 5)
            
            # Update the sidebar info on the progress bar
            pbar.set_postfix({"Total Images": total_circuits_collected, "Last Sleep": f"{sleep_time:.1f}s"})
            
            time.sleep(sleep_time)
            
            # Move bar forward
            pbar.update(1)

if __name__ == "__main__":
    main()