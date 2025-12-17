import csv
import json
import os
import requests
from datetime import datetime
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor

# --- CONFIGURATION ---
EXAM_ID = config.EXAM_ID
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

# Logs
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"
FINAL_DATASET_NAME = f"dataset_{EXAM_ID}_{TIMESTAMP}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

VISION_THRESHOLD = 0.5

import re

# Enhanced Mapping
GATE_MAPPING = {
    # Basic
    "hadamard": "H", "h-gate": "H", "h": "H",
    "x": "X", "x-gate": "X", "paulix": "X", "not": "X",
    "y": "Y", "y-gate": "Y", "pauliy": "Y",
    "z": "Z", "z-gate": "Z", "pauliz": "Z", "phase-flip": "Z",
    
    # Controlled
    "cnot": "CNOT", "cx": "CNOT", "controlled-x": "CNOT", "controlled-not": "CNOT",
    "cz": "CZ", "controlled-z": "CZ", # Added CZ (very common)
    
    # Phase / Rotation
    "s": "S", "s-gate": "S",
    "t": "T", "t-gate": "T",
    "rx": "Rx", "ry": "Ry", "rz": "Rz",
    "p": "Phase", "phase": "Phase",
    
    # Conjugates (The Tricky Part)
    "s†": "S_dag", "sdag": "S_dag", "s+": "S_dag", "sdagger": "S_dag",
    "t†": "T_dag", "tdag": "T_dag", "t+": "T_dag", "tdagger": "T_dag",
    
    # Multi-Qubit / Other
    "swap": "SWAP",
    "toffoli": "Toffoli", "ccx": "Toffoli",
    "measure": "Measurement", "measurement": "Measurement", 
    "meter": "Measurement", "m": "Measurement",
    "barrier": "Barrier" # Added Barrier
}

def clean_gates(raw_list):
    cleaned = set()
    if not isinstance(raw_list, list): return []

    for item in raw_list:
        # Extract string
        g_raw = item.get("gate", str(item)) if isinstance(item, dict) else str(item)
        
        # 1. Lowercase immediately
        g_clean = g_raw.lower().strip()
        
        # 2. Remove "gate" suffix
        g_clean = re.sub(r'\s*gate\s*', '', g_clean)
        
        # 3. Parameter Strip (UPDATED)
        # We now allow letters, numbers, AND the dagger symbol (†)
        # We also stop at open parenthesis '(' or brackets '['
        match = re.match(r'^([a-z0-9†]+)', g_clean)
        
        if match:
            core_name = match.group(1)
            
            # Check map
            if core_name in GATE_MAPPING:
                cleaned.add(GATE_MAPPING[core_name])
            
            # Fallback for unknown valid gates (e.g., U3, Rxx)
            elif len(core_name) <= 6 and core_name.isalnum():
                cleaned.add(core_name.upper())

    return list(cleaned)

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
    print(f"--- Starting FULL PIPELINE ---")
    print(f"--- Dataset Output: {FINAL_DATASET_PATH} ---")
    print(f"--- Target Goal: {config.TARGET_IMAGES} Images ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]
        
    print(f"--- Processing {len(paper_list)} papers ---")

    # Initialize Modules
    extractor = FigureExtractor() 
    vision = VisionAgent()        
    miner = TextMiner()
    pdf_processor = None
    
    # Setup Requests
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # CSV for Grading Requirements
    csv_filename = f"paper_list_counts_{EXAM_ID}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)
    
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Arxiv ID", "Extracted Images"])

    full_dataset_payload = {}

    processed_papers = set()

    total_extracted = 0

    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[GOAL REACHED] Collected {total_extracted} images.")
                break

            # 1. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0, "Download Failed"])
                continue

            valid_count_this_paper = 0
            current_paper_figs = []
            
            # Initialize Per-Paper Processor for Full Text mining later
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                
                # 2. Extract Figures (Spatial Matching is now handled INSIDE here)
                # This returns a clean list of correctly named figures.
                confirmed_figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if not confirmed_figures: 
                    with open(csv_path, 'a', newline='') as f:
                         csv.writer(f).writerow([paper_id, 0, "No raw figures found"])
                    continue
                
                processed_paths = set() 

                # 3. Vision Pipeline (Iterate confirmed figures directly)
                for i, fig in confirmed_figures:
                    if total_extracted >= config.TARGET_IMAGES: 
                        print(f"Goal reached. Cleaning up remaining {len(confirmed_figures) - i} images from disk...")
                        
                        for remaining_fig in confirmed_figures[i:]:
                            if os.path.exists(remaining_fig['image_path']):
                                try:
                                    os.remove(remaining_fig['image_path'])
                                except OSError:
                                    pass
                        break
                    if not os.path.exists(fig['image_path']): continue
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    debug_entry = { "paper_id": paper_id, "figure": f"P{fig['page']}-Fig{fig['figure_number']}", "status": "PENDING" }

                    # B. Vision Classification
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > VISION_THRESHOLD:
                        # C. Text Mining (Context Retrieval)
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        # D. Hybrid RAG Extraction
                        details = vision.extract_details(fig['image_path'], fig['caption'], paper_context_str)
                        debug_entry['model_output'] = details
                        
                        if details.get("is_circuit") is False:
                            debug_entry['status'] = "REJECTED_LOGIC_CHECK"
                            try: os.remove(fig['image_path'])
                            except: pass
                            save_debug(debug_entry)
                            continue 

                        debug_entry['status'] = "ACCEPTED"
                        
                        # Post-Processing
                        raw_gates = details.get('gates', [])
                        cleaned_gates_list = clean_gates(raw_gates)
                        algo_name = details.get('algorithm', 'Unknown')

                        # Build Final Dataset Entry
                        entry_data = {
                            "arxiv_id": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['figure_number'],
                            "caption": fig['caption'],
                            "quantum_gates": cleaned_gates_list,
                            "quantum_problem": algo_name,
                            "descriptions": descriptions,
                            "text_position": positions,
                        }

                        full_dataset_payload[entry_key] = entry_data

                        # Save Immediately (Stream)
                        try:
                            with open(FINAL_DATASET_PATH, 'w', encoding='utf-8') as f:
                                json.dump(full_dataset_payload, f, indent=4, ensure_ascii=False)
                        except Exception as e: print(f"Error Saving JSONL: {e}")

                        valid_count_this_paper += 1
                        total_extracted += 1
                        current_paper_figs.append(f"P{fig['page']}F{fig['figure_number']}({real_score:.2f})")
                        tqdm.write(f"   [+] HIT ({total_extracted}/{config.TARGET_IMAGES}): {entry_key}")

                    else:
                        debug_entry['status'] = f"REJECTED_LOW_CONF ({real_score:.2f})"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)

                # Log paper result to CSV
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, valid_count_this_paper])
                
                processed_papers.add(paper_id)

                if valid_count_this_paper > 0:
                    tqdm.write(f"[Finished Paper] {paper_id}: Added +{valid_count_this_paper} images.")

            except Exception as e:
                print(f"[Error Processing Paper] {paper_id}: {e}")
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0])
                    
                    processed_papers.add(paper_id)
            
            finally:
                if pdf_processor: pdf_processor.close()

        print("--- Finalizing CSV with remaining papers ---")
    
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for pid in paper_list:
                if pid not in processed_papers:
                    # Requirement: "For the papers... you did not look into, leave the value blank" 
                    writer.writerow([pid, ""]) 
    finally:
        session.close()
        print(f"--- Done. Final Dataset: {FINAL_DATASET_PATH} ---")
        print(f"--- Final CSV Log: {csv_path} ---")

if __name__ == "__main__":
    main()