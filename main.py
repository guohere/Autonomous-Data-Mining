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

HIGH_CONFIDENCE_THRESHOLD = 0.75  # Trust vision blindly above this
LOW_CONFIDENCE_THRESHOLD = 0.45
STRONG_KEYWORDS = [
    # Explicit Types
    "quantum circuit", "circuit diagram", "circuit schematic", "gate sequence",
    "logical circuit", "pulse sequence", "ansatz", 
    
    # Components & Structure
    "qubit", "qreg", "quantum register", "control line", "target line",
    "measurement", "measure", "readout", "ancilla",
    
    # Specific Gate Names (Very strong signals)
    "cnot", "controlled-not", "hadamard", "toffoli", "unitary", 
    "pauli-x", "pauli-y", "pauli-z", "rotation gate", "phase gate",
    
    # Algorithms that imply circuits
    "vqe", "qaoa", "qft", "quantum fourier transform", "grover", "shor", 
    "teleportation", "error correction", "surface code", "stabilizer"
]

# 2. Negative Filters: Avoid confusion with other types of plots
# e.g., "Bloch sphere" is quantum, but it's not a circuit diagram.
NEGATIVE_KEYWORDS = [
    "bloch sphere", "state tomography", "fidelity plot", 
    "performance graph", "learning curve", "confusion matrix",
    "neural network", "architecture overview" # often generic block diagrams
]


def main():
    # 1. Load Resources
    print("--- Starting Project Exam 63 ---")
    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"Error: Put your paper list in {config.PAPER_LIST_PATH}")
        return

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # Load existing dataset (if resuming)
    dataset = {}
    if os.path.exists(config.FINAL_JSON_PATH):
        with open(config.FINAL_JSON_PATH, 'r') as f:
            dataset = json.load(f)

    # Initialize Modules
    vision = VisionAgent()
    miner = TextMiner()
    kb = KnowledgeBase()

    # Track progress for CSV
    paper_counts = {} 
    paper_details = {}
    total_extracted = len(dataset)

    # --- NEW: INITIALIZE SESSION TO PREVENT BANS ---
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    debug_paper_list = paper_list[0: 100]

    try:
        # 2. Strict Loop (Order is Mandatory) 
        for paper_id in tqdm(debug_paper_list, desc="Processing Papers"):
            
            # STOP Condition: Check if we have enough images [cite: 59]
            if total_extracted >= config.TARGET_IMAGES:
                paper_counts[paper_id] = ""  # Leave blank for papers not looked into [cite: 64]
                paper_details[paper_id] = ""
                continue
            
            # Download using the persistent session
            pdf_path = download_paper(paper_id, session=session)
            
            if not pdf_path:
                paper_counts[paper_id] = 0 # Failed download implies we looked but found nothing [cite: 65]
                paper_details[paper_id] = "Download Failed"
                continue

            valid_count = 0
            current_paper_figs = []
            processor = PDFProcessor(pdf_path)
            
            try:
                full_text = processor.get_full_text()
                figures = processor.extract_figures()
                
                for fig in figures:

                    if not os.path.exists(fig['image_path']):
                             # Sometimes extraction fails silently or path is wrong
                            continue

                    # Fast Filter: Text Check
                    if not kb.is_potential_circuit_caption(fig['caption']):
                        try:
                            os.remove(fig['image_path']) 
                        except OSError:
                            pass
                        continue
                    
                    # Slow Filter: Vision AI (Strict requirement for quality) [cite: 48]
                    analysis = vision.analyze(fig['image_path'], fig['caption'])
                    
                    caption_lower = fig['caption'].lower()

                    has_negative = any(k in caption_lower for k in NEGATIVE_KEYWORDS)
                    if has_negative:
                        # Even if vision says yes, if caption says "Bloch Sphere", trust caption.
                        # (Unless vision score is insanely high, e.g., >0.98)
                        if visual_score < 0.95:
                            try: os.remove(fig['image_path'])
                            except: pass
                            continue
                    # Hybrid Check: Weak visual (0.45-0.80) + Strong Keywords
                    has_strong_keyword = any(k in caption_lower for k in ["quantum circuit", "gate sequence", "qubit line"])
                    visual_score = analysis.get('score', 0.0)
                    is_visually_certain = visual_score >= HIGH_CONFIDENCE_THRESHOLD
                    is_hybrid_valid = (visual_score >= LOW_CONFIDENCE_THRESHOLD) and has_strong_keyword

                    if is_visually_certain or is_hybrid_valid:
                        # Mining Metadata Requirements [cite: 68-77]
                        #hybrid_score = analysis.get('visual_score', analysis.get('score', 1.0))

                        descriptions, positions = miner.extract_context(full_text, fig['number'])
                        
                        # Combine caption and descriptions for better gate extraction
                        context_text = fig['caption'] + " " + " ".join(descriptions)
                        gates = kb.extract_gates_from_text(context_text)
                        
                        entry_key = os.path.basename(fig['image_path'])
                        dataset[entry_key] = {
                            "arxiv_number": paper_id,        # [cite: 68]
                            "page_number": fig['page'],      # [cite: 68]
                            "figure_number": fig['number'],  # [cite: 68]
                            "quantum_gates": gates,          # [cite: 72]
                            "quantum_problem": analysis['problem'], # [cite: 73]
                            "descriptions": descriptions,    # [cite: 74]
                            "text_positions": positions,      # [cite: 75]
                            "visual score": visual_score
                        }
                        valid_count += 1
                        total_extracted += 1
                        
                        current_paper_figs.append(f"P{fig['page']}_Fig{fig['number']}({hybrid_score:.2f})")
                        # Periodic Save (Safety first)
                        with open(config.FINAL_JSON_PATH, 'w') as f:
                            json.dump(dataset, f, indent=4)
                    else:
                        os.remove(fig['image_path']) # Remove non-circuits

                paper_counts[paper_id] = valid_count # Set count for this paper [cite: 63]

                if current_paper_figs:
                    paper_details[paper_id] = "; ".join(current_paper_figs)
                else:
                    paper_details[paper_id] = "None"

            except Exception as e:
                print(f"Error processing {paper_id}: {e}")
                paper_counts[paper_id] = 0 # If error, assume 0 found [cite: 65]
            finally:
                processor.close()

    finally:
        # Cleanup Session
        session.close()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    csv_filename = f"paper_list_counts_{config.EXAM_ID}_{timestamp}.csv"
    csv_path = os.path.join(os.path.dirname(config.CSV_OUTPUT_PATH), csv_filename)

    # 3. Final CSV Generation [cite: 66]
    print(f"Writing CSV to {csv_path}...")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Arxiv ID", "Extracted Images", "Details"]) # Header
        for pid in paper_list:
            # pid is guaranteed to be in paper_counts because we iterated paper_list
            count_val = paper_counts.get(pid, "")
            detail_val = paper_details.get(pid, "")
            writer.writerow([pid, count_val, detail_val])

    print("--- Done ---")

if __name__ == "__main__":
    main()