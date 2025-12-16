import csv
import json
import os
import requests
import shutil
import sys
from tqdm import tqdm
import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor

# --- CONFIGURATION ---
EXAM_ID = config.EXAM_ID

# 1. Output Paths
IMAGE_OUTPUT_DIR = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), f"images_{EXAM_ID}")
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), f"dataset_{EXAM_ID}.json")

# CSV Report (The Resume Checkpoint)
CSV_FILENAME = f"paper_list_counts_{EXAM_ID}.csv"
CSV_PATH = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), CSV_FILENAME)

VISION_THRESHOLD = 0.25 

# Gate Cleaning Helper
GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H", "cnot": "CNOT", "cx": "CNOT", "x": "X", "y": "Y", "z": "Z", 
    "measure": "Measurement", "measurement": "Measurement", "toffoli": "Toffoli", "swap": "SWAP"
    # (Add the rest of your mapping here)
}

def clean_gates(raw_list):
    """Normalizes gate names."""
    cleaned = []
    if not isinstance(raw_list, list): return []
    for item in raw_list:
        g_name = item.get("gate", str(item)) if isinstance(item, dict) else str(item)
        g_clean = g_name.strip().replace("gate", "").strip().lower()
        
        if g_clean in GATE_MAPPING: 
            cleaned.append(GATE_MAPPING[g_clean])
        elif len(g_clean) < 15 and " " not in g_clean: 
            cleaned.append(g_name.strip()) 
    return list(set(cleaned))

def main():
    print(f"--- Starting PIPELINE (Exam ID: {EXAM_ID}) ---")
    
    # Setup Directories
    os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    # 1. Load Paper List
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: {config.PAPER_LIST_PATH} not found.")
        return
    with open(config.PAPER_LIST_PATH, 'r') as f:
        full_paper_list = [line.strip() for line in f if line.strip()]

    # 2. Resume Logic (Read CSV)
    processed_papers = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if row and len(row) > 0 and row[0] != "Arxiv ID": 
                    processed_papers.add(row[0])
        print(f"--- Resuming: {len(processed_papers)} papers already processed ---")

    # 3. Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # 4. Prepare Data Stores
    final_dataset = {} 
    
    # Load existing JSON if we are appending to a previous run
    if os.path.exists(FINAL_DATASET_PATH):
        try:
            with open(FINAL_DATASET_PATH, 'r') as f:
                final_dataset = json.load(f)
        except: pass # Start fresh if corrupt

    # 5. Open CSV in APPEND mode (Incremental Saving)
    csv_file = open(CSV_PATH, 'a', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    
    # Write Header only if file is new
    if os.path.getsize(CSV_PATH) == 0:
        csv_writer.writerow(["Arxiv ID", "Extracted Images", "Details"])

    current_image_count = len(final_dataset)
    print(f"--- Current Image Count: {current_image_count} / {config.TARGET_IMAGES} ---")

    try:
        # Loop strictly through the list order
        for paper_id in tqdm(full_paper_list, desc="Processing"):
            
            # Skip if already in CSV
            if paper_id in processed_papers:
                continue 

            # Check Goal
            if current_image_count >= config.TARGET_IMAGES:
                print("--- TARGET REACHED. Stopping. ---")
                break

            # 1. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                csv_writer.writerow([paper_id, 0, "Download Failed"])
                csv_file.flush() # Force write to disk
                continue

            pdf_processor = PDFProcessor(pdf_path)
            valid_images_this_paper = 0
            
            try:
                full_text = pdf_processor.get_full_text()
                figures = extractor.extract_figures(pdf_path, IMAGE_OUTPUT_DIR)
                
                if not figures:
                    csv_writer.writerow([paper_id, 0, "No raw figures"])
                    csv_file.flush()
                    continue

                processed_paths = set()
                
                for fig in figures:
                    if current_image_count >= config.TARGET_IMAGES: break
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    # Vision
                    score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    
                    if score > VISION_THRESHOLD:
                        # Text Mining (Refined Context)
                        descs, positions = miner.extract_context(full_text, fig['figure_number'])
                        context_str = " ".join(descs)
                        
                        # Extraction
                        details = vision.extract_details(fig['image_path'], fig['caption'], context_str)
                        
                        if details.get("is_circuit", False):
                            # --- SUCCESS ---
                            filename = os.path.basename(fig['image_path'])
                            
                            # Add to Memory Dictionary
                            final_dataset[filename] = {
                                "arxiv_number": str(paper_id),
                                "page_number": int(fig['page']),
                                "figure_number": int(fig['figure_number']),
                                "quantum_gates": clean_gates(details.get('gates', [])),
                                "quantum_problem": details.get('algorithm', 'Unknown'),
                                "descriptions": descs,
                                "text_positions": [tuple(p) for p in positions]
                            }
                            
                            valid_images_this_paper += 1
                            current_image_count += 1
                            tqdm.write(f"   [+] ADDED: {filename}")
                        else:
                            try: os.remove(fig['image_path'])
                            except: pass
                    else:
                        try: os.remove(fig['image_path'])
                        except: pass

                # Log to CSV immediately (Incremental)
                csv_writer.writerow([paper_id, valid_images_this_paper, "Processed"])
                csv_file.flush() 

            except Exception as e:
                print(f"Error on {paper_id}: {e}")
                csv_writer.writerow([paper_id, 0, "Error"])
                csv_file.flush()
            
            finally:
                if pdf_processor: pdf_processor.close()

    except KeyboardInterrupt:
        print("\n--- Stopping... Saving JSON before exit... ---")

    finally:
        # --- FINAL SAVE BLOCK ---
        # This runs whether the loop finishes naturally OR if you crash/stop it.
        csv_file.close()
        session.close()
        
        print(f"--- Saving {len(final_dataset)} entries to {FINAL_DATASET_PATH} ---")
        try:
            with open(FINAL_DATASET_PATH, 'w', encoding='utf-8') as f:
                json.dump(final_dataset, f, indent=4, ensure_ascii=False)
            print("--- Save Complete ---")
        except Exception as e:
            print(f"CRITICAL ERROR SAVING JSON: {e}")
            # Emergency Backup Dump
            with open(f"emergency_dump_{EXAM_ID}.json", 'w') as f:
                json.dump(final_dataset, f)

if __name__ == "__main__":
    main()