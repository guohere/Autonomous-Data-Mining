import csv
import json
import os
import requests
import shutil
from datetime import datetime
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor

# --- CONFIGURATION & SETUP ---
EXAM_ID = config.EXAM_ID  # Ensure this is set in your config.py
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

# 1. Output Paths (Strictly named per PDF instructions)
# Images must go to "images_<exam ID>"
IMAGE_OUTPUT_DIR = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), f"images_{EXAM_ID}")
# Dataset must be a single JSON file
FINAL_DATASET_NAME = f"dataset_{EXAM_ID}.json" 
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)
# CSV Report
CSV_FILENAME = f"paper_list_counts_{EXAM_ID}.csv"
CSV_PATH = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), CSV_FILENAME)
# Debug Log (Internal use)
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"

VISION_THRESHOLD = 0.25 

GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H", "cnot": "CNOT", "cx": "CNOT", 
    "controlled-x": "CNOT", "controlled-not": "CNOT", "paulix": "X", "x-gate": "X", "x": "X", 
    "not": "X", "pauliy": "Y", "y-gate": "Y", "y": "Y", "pauliz": "Z", "z-gate": "Z", "z": "Z", 
    "phase-flip": "Z", "measure": "Measurement", "measurement": "Measurement", "meter": "Measurement", 
    "m": "Measurement", "toffoli": "Toffoli", "ccx": "Toffoli", "swap": "SWAP", "s": "S", 
    "s-gate": "S", "s†": "S_dag", "t": "T", "t-gate": "T", "t†": "T_dag", "rx": "Rx", "ry": "Ry", "rz": "Rz"
}

def clean_gates(raw_list):
    """Normalizes gate names to a standard set."""
    cleaned = []
    if not isinstance(raw_list, list): return []
    for item in raw_list:
        g_name = ""
        if isinstance(item, dict): g_name = item.get("gate", str(item))
        elif isinstance(item, str): g_name = item
        
        if g_name:
            g_clean = str(g_name).strip().replace("gate", "").strip()
            g_lower = g_clean.lower()
            
            if g_lower in GATE_MAPPING: 
                cleaned.append(GATE_MAPPING[g_lower])
            elif len(g_clean) < 15 and " " not in g_clean: 
                cleaned.append(g_clean)
                
    return list(set(cleaned))

def save_debug(entry):
    """Appends debug info to a JSON list safely."""
    if not os.path.exists(DEBUG_LOG_PATH):
        with open(DEBUG_LOG_PATH, 'w') as f: json.dump([entry], f, indent=4)
    else:
        try:
            with open(DEBUG_LOG_PATH, 'r+') as f:
                data = json.load(f)
                data.append(entry)
                f.seek(0)
                json.dump(data, f, indent=4)
        except: pass

def main():
    print(f"--- Starting PROJECT PIPELINE (Exam ID: {EXAM_ID}) ---")
    print(f"--- Target Goal: {config.TARGET_IMAGES} Images ---")
    
    # Ensure Image Directory Exists
    if not os.path.exists(IMAGE_OUTPUT_DIR):
        os.makedirs(IMAGE_OUTPUT_DIR)

    # Load Paper List
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        # Keep strict order as per PDF requirement
        paper_list = [line.strip() for line in f if line.strip()]
        
    print(f"--- Loaded {len(paper_list)} papers to process ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    
    # Setup Requests
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # Data Structures for Results
    final_dataset_dict = {}  # Requirement: Main key is filename, item is dict
    paper_counts = {pid: None for pid in paper_list} # Track counts. None = Unvisited.
    total_extracted = 0

    try:
        # Iterate strictly in order
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            
            # Check Goal
            if total_extracted >= config.TARGET_IMAGES:
                # If goal reached, we stop processing new papers.
                # Remaining papers in paper_counts stay as None (Blank in CSV)
                break

            # Mark paper as visited (0 count initially)
            paper_counts[paper_id] = 0

            # 1. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                save_debug({"paper_id": paper_id, "status": "DOWNLOAD_FAILED"})
                continue

            # Initialize Per-Paper Processor
            pdf_processor = PDFProcessor(pdf_path)
            
            try:
                full_text = pdf_processor.get_full_text()
                
                # 2. Extract Figures (Spatial Matching)
                # Pass the correct exam image dir here
                confirmed_figures = extractor.extract_figures(pdf_path, IMAGE_OUTPUT_DIR)
                
                if not confirmed_figures: 
                    continue
                
                processed_paths = set() 

                # 3. Vision Pipeline
                for fig in confirmed_figures:
                    if total_extracted >= config.TARGET_IMAGES: break
                    
                    # Ensure file exists and isn't duplicate
                    if not os.path.exists(fig['image_path']): continue
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    debug_entry = { "paper_id": paper_id, "figure": f"P{fig['page']}-Fig{fig['figure_number']}", "status": "PENDING" }

                    # A. Vision Classification
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > VISION_THRESHOLD:
                        # B. Text Mining
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        
                        # Ensure positions are strictly list of tuples
                        clean_positions = [tuple(p) for p in positions] if positions else []
                        paper_context_str = " ".join(descriptions)

                        # C. Hybrid RAG Extraction
                        details = vision.extract_details(fig['image_path'], fig['caption'], paper_context_str)
                        
                        if details.get("is_circuit") is False:
                            debug_entry['status'] = "REJECTED_LOGIC_CHECK"
                            try: os.remove(fig['image_path'])
                            except: pass
                            save_debug(debug_entry)
                            continue 

                        debug_entry['status'] = "ACCEPTED"
                        
                        # Data Cleaning
                        cleaned_gates_list = clean_gates(details.get('gates', []))
                        algo_name = details.get('algorithm', 'Unknown')
                        
                        # --- DATASET CONSTRUCTION (STRICT FORMAT) ---
                        # Requirement: Main key is the filename
                        filename = os.path.basename(fig['image_path'])
                        
                        entry_data = {
                            "arxiv_number": str(paper_id),          # PDF: "arxiv number ... (type: string)"
                            "page_number": int(fig['page']),        # PDF: "page number ... (type: integer)"
                            "figure_number": int(fig['figure_number']), # PDF: "figure number ... (type: integer)"
                            "quantum_gates": cleaned_gates_list,    # PDF: "quantum gates ... (type: list of strings)"
                            "quantum_problem": algo_name,           # PDF: "quantum problem ... (type: string)"
                            "descriptions": descriptions,           # PDF: "descriptions ... (type: list of strings)"
                            "text_positions": clean_positions       # PDF: "text positions ... (type: list of tuples)"
                        }

                        # Add to main dictionary
                        final_dataset_dict[filename] = entry_data

                        # Update counters
                        paper_counts[paper_id] += 1
                        total_extracted += 1
                        
                        tqdm.write(f"   [+] ADDED: {filename}")

                    else:
                        # Cleanup rejected images to save space/confusion
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)
                
            except Exception as e:
                print(f"[Error Processing Paper] {paper_id}: {e}")
            
            finally:
                if pdf_processor: pdf_processor.close()

    finally:
        session.close()

        # --- FINAL OUTPUT GENERATION ---

        # 1. Save JSON Dataset
        print(f"--- Saving Dataset to {FINAL_DATASET_PATH} ---")
        try:
            with open(FINAL_DATASET_PATH, 'w', encoding='utf-8') as f:
                json.dump(final_dataset_dict, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"CRITICAL ERROR SAVING JSON: {e}")

        # 2. Save CSV Report (Strict Formatting)
        # Columns: Arxiv ID, Extracted Images
        # Logic: Visited -> count, Unvisited -> blank
        print(f"--- Saving CSV Report to {CSV_PATH} ---")
        try:
            with open(CSV_PATH, 'w', newline='') as f:
                writer = csv.writer(f)
                # Header isn't strictly defined but good practice, or follow sample if provided.
                # PDF says "add a second column". Assuming simple header.
                # If strictly no header is wanted, comment the next line.
                writer.writerow(["Arxiv ID", "Extracted Images"]) 
                
                for pid in paper_list:
                    count = paper_counts.get(pid)
                    if count is not None:
                        writer.writerow([pid, count]) # Analyzed (0 or >0)
                    else:
                        writer.writerow([pid, ""])    # Unanalyzed (Blank)
        except Exception as e:
            print(f"CRITICAL ERROR SAVING CSV: {e}")

        print("--- Pipeline Finished ---")

if __name__ == "__main__":
    main()