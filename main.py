# -*- coding: utf-8 -*-
import csv
import json
import os
import requests
import re
import torch 
import gc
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

# Output Paths
DEBUG_LOG_PATH = f"debug_log_{TIMESTAMP}.json"
FINAL_DATASET_NAME = f"dataset_{EXAM_ID}.jsonl"
FINAL_DATASET_PATH = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), FINAL_DATASET_NAME)

# Threshold: Since "Poison Pill" drops plots to < 0.2, 0.5 is a safe cutoff.
VISION_THRESHOLD = 0.5

# --- ENHANCED GATE MAPPING ---
GATE_MAPPING = {
    # Basic
    "hadamard": "H", "h-gate": "H", "h": "H",
    "x": "X", "x-gate": "X", "paulix": "X", "not": "X",
    "y": "Y", "y-gate": "Y", "pauliy": "Y",
    "z": "Z", "z-gate": "Z", "pauliz": "Z", "phase-flip": "Z",
    
    # Controlled
    "cnot": "CNOT", "cx": "CNOT", "controlled-x": "CNOT", "controlled-not": "CNOT",
    "cz": "CZ", "controlled-z": "CZ",
    
    # Phase / Rotation
    "s": "S", "s-gate": "S",
    "t": "T", "t-gate": "T",
    "rx": "Rx", "ry": "Ry", "rz": "Rz",
    "p": "Phase", "phase": "Phase",
    
    # Conjugates
    "s†": "S_dag", "sdag": "S_dag", "s+": "S_dag", "sdagger": "S_dag",
    "t†": "T_dag", "tdag": "T_dag", "t+": "T_dag", "tdagger": "T_dag",
    
    # Multi-Qubit / Other
    "swap": "SWAP",
    "toffoli": "Toffoli", "ccx": "Toffoli",
    "measure": "Measurement", "measurement": "Measurement", 
    "meter": "Measurement", "m": "Measurement",
    "barrier": "Barrier"
}

def clean_gates(raw_list):
    """
    Normalizes gate names using the GATE_MAPPING.
    Handles 'Rx(theta)' -> 'Rx' stripping.
    """
    cleaned = set()
    if not isinstance(raw_list, list): return []

    for item in raw_list:
        # Extract string if it's a dict (some models output {"gate": "H"})
        g_raw = item.get("gate", str(item)) if isinstance(item, dict) else str(item)
        
        # 1. Lowercase & Strip
        g_clean = g_raw.lower().strip()
        
        # 2. Remove "gate" suffix (e.g., "h gate" -> "h")
        g_clean = re.sub(r'\s*gate\s*', '', g_clean)
        
        # 3. Regex: Capture the first alphanumeric sequence (including dagger)
        # Stops at parenthesis '(', brackets '[', or spaces
        match = re.match(r'^([a-z0-9†]+)', g_clean)
        
        if match:
            core_name = match.group(1)
            
            # Check map
            if core_name in GATE_MAPPING:
                cleaned.add(GATE_MAPPING[core_name])
            
            # Fallback for valid-looking gates not in map (e.g. U3)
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
        paper_list = [line.strip() for line in f if line.strip()] [:30]
        
    print(f"--- Processing {len(paper_list)} papers ---")

    if os.path.exists(FINAL_DATASET_PATH):
        os.remove(FINAL_DATASET_PATH)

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

    processed_papers = set()
    total_extracted = 0

    try:
        for paper_id in tqdm(paper_list, desc="Processing Papers"):
            if total_extracted >= config.TARGET_IMAGES:
                print(f"\n[GOAL REACHED] Collected {total_extracted} images.")
                break

            # --- 1. Download ---
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0])
                continue

            valid_count_this_paper = 0
            
            # --- 2. Initialize PDF Processor ---
            pdf_processor = PDFProcessor(pdf_path) 
            
            try:
                full_text = pdf_processor.get_full_text()
                
                # --- 3. Extract Figures ---
                confirmed_figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
                
                if not confirmed_figures: 
                    with open(csv_path, 'a', newline='') as f:
                         csv.writer(f).writerow([paper_id, 0])
                    continue
                
                processed_paths = set() 
                accepted_files_this_paper = set()

                # --- 4. Vision Pipeline ---
                for i, fig in enumerate(confirmed_figures):
                    if total_extracted >= config.TARGET_IMAGES: 
                        break # Break inner loop
                    
                    if not os.path.exists(fig['image_path']): continue
                    if fig['image_path'] in processed_paths: continue
                    processed_paths.add(fig['image_path'])

                    debug_entry = { "paper_id": paper_id, "figure": f"P{fig['page']}-Fig{fig['figure_number']}", "status": "PENDING" }

                    # A. Vision Classification (The "Ruthless Hunter")
                    # If it's a plot, score will be ~0.05 to 0.3. If circuit, ~0.8+
                    real_score = vision.get_classification_score(fig['image_path'], fig['caption'])
                    debug_entry['confidence'] = round(real_score, 4)
                    
                    if real_score > VISION_THRESHOLD:
                        # B. Text Mining (Context Retrieval)
                        descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                        entry_key = os.path.basename(fig['image_path'])
                        paper_context_str = " ".join(descriptions)

                        # C. Detail Extraction (Hybrid RAG)
                        details = vision.extract_details(fig['image_path'], fig['caption'], paper_context_str)
                        debug_entry['model_output'] = details
                        
                        # Logic Check: Did extraction fail or return invalid JSON?
                        if details.get("is_circuit") is False:
                            debug_entry['status'] = "REJECTED_EXTRACTION_FAILURE"
                            try: os.remove(fig['image_path'])
                            except: pass
                            save_debug(debug_entry)
                            continue 

                        debug_entry['status'] = "ACCEPTED"
                        
                        # Post-Processing
                        raw_gates = details.get('gates', [])
                        cleaned_gates_list = clean_gates(raw_gates)
                        quantum_problem = details.get('quantum_problem', 'Unknown')
                        reasoning = details.get('reasoning', 'Empty')
                        current_positions = [(-1, -1)] + positions

                        try:
                            final_fig_num = int(fig['figure_number'])
                        except:
                            final_fig_num = 0 # Fallback if data is bad

                        # Build Final Dataset Entry
                        entry_data = {
                            "arxiv_number": paper_id,
                            "page_number": int(fig['page']),
                            "figure_number": final_fig_num,
                            "quantum_gates": cleaned_gates_list,
                            "quantum_problem": quantum_problem,
                            "descriptions": [fig['caption']] + descriptions,
                            "text_position": current_positions,
                            "reasoning": reasoning
                        }


                        try:
                            with open(FINAL_DATASET_PATH, 'a', encoding='utf-8') as f:
                                single_entry = {entry_key: entry_data}
                                f.write(json.dumps(single_entry, ensure_ascii=False) + "\n")
                        except Exception as e: print(f"Error Saving JSONL: {e}")

                        accepted_files_this_paper.add(entry_key)

                        valid_count_this_paper += 1
                        total_extracted += 1
                        tqdm.write(f"   [+] HIT ({total_extracted}/{config.TARGET_IMAGES}): {entry_key}")

                    else:
                        # Rejected by Poison Pill
                        debug_entry['status'] = f"REJECTED_POISON_PILL ({real_score:.2f})"
                        try: os.remove(fig['image_path'])
                        except: pass

                    save_debug(debug_entry)
                    
                    # Memory Cleanup per Image to prevent VRAM fragmentation
                    torch.cuda.empty_cache()

                # Log paper result to CSV
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, valid_count_this_paper])
                
                processed_papers.add(paper_id)

                if valid_count_this_paper > 0:
                    tqdm.write(f"[Finished Paper] {paper_id}: Added +{valid_count_this_paper} images.")
                
                # Cleanup: Delete unused images for this paper immediately
                # (Images that were extracted but not added to dataset)
                for fig in confirmed_figures:
                    fname = os.path.basename(fig['image_path'])
                    if os.path.exists(fig['image_path']) and fname not in accepted_files_this_paper:
                        try: 
                            os.remove(fig['image_path'])
                        except: pass

            except Exception as e:
                print(f"[Error Processing Paper] {paper_id}: {e}")
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([paper_id, 0])
                    processed_papers.add(paper_id)
            
            finally:
                if pdf_processor: pdf_processor.close()
                gc.collect()
                torch.cuda.empty_cache()

        print("--- Finalizing CSV with remaining papers ---")
    
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for pid in paper_list:
                if pid not in processed_papers:
                    writer.writerow([pid, ""]) 
    finally:
        # --- NEW: Convert JSONL to Final Dictionary ---
        print("--- Converting temp data to Final JSON Dictionary... ---")
        
        # We will save the final file as .json
        final_valid_json_path = FINAL_DATASET_PATH.replace(".jsonl", ".json")
        final_dict = {}
        
        if os.path.exists(FINAL_DATASET_PATH):
            # 1. Read the Safe Lines
            with open(FINAL_DATASET_PATH, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        final_dict.update(data) 
                    except: continue
            
            # 2. Write the Pretty Dictionary
            with open(final_valid_json_path, 'w', encoding='utf-8') as f:
                json.dump(final_dict, f, indent=4, ensure_ascii=False)
                
            print(f"--- SUCCESS: Dataset saved to {final_valid_json_path} ---")
            
            # Optional: Remove the temp file
            # os.remove(FINAL_DATASET_PATH)

        session.close()
        print(f"--- Done. Final Dataset: {FINAL_DATASET_PATH} ---")
        print(f"--- Final CSV Log: {csv_path} ---")

if __name__ == "__main__":
    main()