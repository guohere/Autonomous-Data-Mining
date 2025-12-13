import csv
import json
import os
import requests
from datetime import datetime
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.pdf_processor import PDFProcessor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.knowledge_base import KnowledgeBase

# --- CONFIGURATION ---
DEBUG_LOG_PATH = "debug_log.json" # <--- NEW: Stores all attempts
HIGH_CONFIDENCE_THRESHOLD = 0.75 
LOW_CONFIDENCE_THRESHOLD = 0.45

STRONG_KEYWORDS = [
    "quantum circuit", "circuit diagram", "circuit schematic", "gate sequence",
    "logical circuit", "pulse sequence", "ansatz", "qubit", "qreg", "quantum register", 
    "control line", "target line", "measurement", "measure", "readout", "ancilla",
    "cnot", "controlled-not", "hadamard", "toffoli", "unitary", "pauli-x", 
    "vqe", "qaoa", "qft", "shor", "surface code", "stabilizer"
]

NEGATIVE_KEYWORDS = [
    "bloch sphere", "state tomography", "fidelity plot", 
    "performance graph", "learning curve", "confusion matrix",
    "neural network", "architecture overview"
]

def main():
    print("--- Starting Project Exam 63 (Debug Mode) ---")
    
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put your paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # 1. Load existing dataset (Resume Capability)
    dataset = {}
    if os.path.exists(config.FINAL_JSON_PATH):
        with open(config.FINAL_JSON_PATH, 'r') as f:
            dataset = json.load(f)
            
    # Optimization: Build list of already processed IDs
    already_mined_ids = set(item['arxiv_number'] for item in dataset.values())
    print(f"[Resume] Found {len(already_mined_ids)} papers already completed.")

    # --- NEW: DEBUG CONTAINER ---
    debug_log = [] 
    if os.path.exists(DEBUG_LOG_PATH):
        try:
            with open(DEBUG_LOG_PATH, 'r') as f:
                debug_log = json.load(f)
        except: pass

    # Initialize Modules
    vision = VisionAgent()
    miner = TextMiner()
    kb = KnowledgeBase()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # Track progress for CSV
    paper_counts = {} 
    paper_details = {}
    total_extracted = len(dataset)
    
    # Debug with 100 papers
    debug_paper_list = paper_list[0:100]

    try:
        for paper_id in tqdm(debug_paper_list, desc="Processing Papers"):
            
            # STOP Condition
            if total_extracted >= config.TARGET_IMAGES:
                break

            # OPTIMIZATION: Skip if done
            if paper_id in already_mined_ids:
                paper_counts[paper_id] = "Skipped"
                paper_details[paper_id] = "Already in Dataset"
                continue
            
            # Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                paper_counts[paper_id] = 0
                paper_details[paper_id] = "Download Failed"
                continue

            valid_count = 0
            current_paper_figs = []
            processor = PDFProcessor(pdf_path)
            
            try:
                full_text = processor.get_full_text()
                figures = processor.extract_figures()
                
                for fig in figures:
                    # Initialize Debug Entry for this Figure
                    debug_entry = {
                        "paper_id": paper_id,
                        "figure": f"Fig {fig['number']}",
                        "caption_start": fig['caption'][:50],
                        "score": 0.0,
                        "model_output": "", # <--- We will fill this
                        "status": "REJECTED"
                    }

                    if not os.path.exists(fig['image_path']):
                        continue

                    # 1. Fast Filter: Text
                    # If it's totally irrelevant, we might not even run vision (optional)
                    # For debugging, let's run vision on everything that passes basic check
                    if not kb.is_potential_circuit_caption(fig['caption']):
                        try: os.remove(fig['image_path']) 
                        except: pass
                        continue

                    # 2. Vision Analysis
                    # Expects analyze to return: {'score': float, 'raw_text': str, ...}
                    analysis = vision.analyze(fig['image_path'], fig['caption'])
                    
                    visual_score = analysis.get('score', 0.0)
                    raw_model_text = analysis.get('raw_text', '') # Capture the text!
                    
                    # Update Debug Entry
                    debug_entry['score'] = round(visual_score, 4)
                    debug_entry['model_output'] = raw_model_text

                    # 3. Decision Logic
                    caption_lower = fig['caption'].lower()
                    
                    # A. Negative Check
                    if any(k in caption_lower for k in NEGATIVE_KEYWORDS):
                        if visual_score < 0.95:
                            debug_entry['status'] = "REJECTED_NEGATIVE_KEYWORD"
                            debug_log.append(debug_entry)
                            try: os.remove(fig['image_path']) 
                            except: pass
                            continue

                    # B. Positive Check
                    has_strong_keyword = any(k in caption_lower for k in STRONG_KEYWORDS)
                    
                    is_visually_certain = visual_score >= HIGH_CONFIDENCE_THRESHOLD
                    is_hybrid_valid = (visual_score >= LOW_CONFIDENCE_THRESHOLD) and has_strong_keyword

                    if is_visually_certain or is_hybrid_valid:
                        # --- ACCEPTED ---
                        debug_entry['status'] = "ACCEPTED"
                        
                        descriptions, positions = miner.extract_context(full_text, fig['number'])
                        context_text = fig['caption'] + " " + " ".join(descriptions)
                        gates = kb.extract_gates_from_text(context_text)
                        
                        entry_key = os.path.basename(fig['image_path'])
                        dataset[entry_key] = {
                            "arxiv_number": paper_id,
                            "page_number": fig['page'],
                            "figure_number": fig['number'],
                            "quantum_gates": gates,
                            "quantum_problem": analysis.get('problem', 'Unknown'),
                            "descriptions": descriptions,
                            "text_positions": positions,
                            "visual_score": visual_score,
                            "model_raw_text": raw_model_text # Save to main dataset too
                        }
                        
                        valid_count += 1
                        total_extracted += 1
                        current_paper_figs.append(f"Fig{fig['number']}({visual_score:.2f})")
                        
                        # Save Main Dataset
                        with open(config.FINAL_JSON_PATH, 'w') as f:
                            json.dump(dataset, f, indent=4)
                    else:
                        # --- REJECTED (Low Score) ---
                        debug_entry['status'] = "REJECTED_LOW_SCORE"
                        try: os.remove(fig['image_path']) 
                        except: pass

                    # Save to Debug Log (Important!)
                    debug_log.append(debug_entry)

            except Exception as e:
                print(f"Error processing {paper_id}: {e}")
                paper_counts[paper_id] = 0
            finally:
                processor.close()
                
            # Periodic Save of Debug Log (every paper)
            with open(DEBUG_LOG_PATH, 'w') as f:
                json.dump(debug_log, f, indent=4)

            paper_counts[paper_id] = valid_count
            paper_details[paper_id] = "; ".join(current_paper_figs) if current_paper_figs else "None"
            tqdm.write(f"[Status] {paper_id}: +{valid_count} new. Total Collected: {total_extracted}")
            
    finally:
        session.close()

    # 3. Final CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    csv_filename = f"paper_list_counts_{config.EXAM_ID}_{timestamp}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)

    print(f"Writing CSV to {csv_path}...")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Arxiv ID", "Extracted Images", "Details"])
        for pid in paper_list: # Use original full list to ensure all rows exist
            if pid in paper_counts:
                writer.writerow([pid, paper_counts[pid], paper_details[pid]])

    print(f"--- Done. Check {DEBUG_LOG_PATH} for model outputs ---")

if __name__ == "__main__":
    main()