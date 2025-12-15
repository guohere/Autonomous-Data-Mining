import os
import requests
import json
import config
from src.downloader import download_paper
from src.pdf_processor import PDFProcessor
from src.extractor import FigureExtractor
from src.text_miner import TextMiner
from src.vision_agent import VisionAgent

# --- CONFIGURATION ---
# 1. Paper with Circuits (e.g., Shor's or VQE paper)
# 2. Paper WITHOUT Circuits (e.g., a pure theory or ML paper)
TEST_PAPERS = ["2510.07280", "2504.01914"] # <--- REPLACE WITH YOUR CHOSEN IDs
DEBUG_JSONL_PATH = "debug_dataset.jsonl"

# --- GATE KNOWLEDGE BASE (Same as main.py) ---
GATE_MAPPING = {
    "hadamard": "H", "h-gate": "H", "h": "H",
    "cnot": "CNOT", "cx": "CNOT", "controlled-x": "CNOT", "controlled-not": "CNOT",
    "paulix": "X", "x-gate": "X", "x": "X", "not": "X",
    "pauliy": "Y", "y-gate": "Y", "y": "Y",
    "pauliz": "Z", "z-gate": "Z", "z": "Z", "phase-flip": "Z",
    "measure": "Measurement", "measurement": "Measurement", "meter": "Measurement", "m": "Measurement",
    "toffoli": "Toffoli", "ccx": "Toffoli",
    "swap": "SWAP",
    "s": "S", "s-gate": "S", "s†": "S_dag",
    "t": "T", "t-gate": "T", "t†": "T_dag",
    "rx": "Rx", "ry": "Ry", "rz": "Rz"
}

def clean_gates(raw_list):
    """Normalizes gate names using the knowledge base."""
    cleaned = []
    if not isinstance(raw_list, list): return []
    for item in raw_list:
        g_name = ""
        if isinstance(item, dict): g_name = item.get("gate", "Unknown")
        elif isinstance(item, str): g_name = item
        
        if g_name:
            g_lower = str(g_name).lower().strip()
            if g_lower in GATE_MAPPING:
                cleaned.append(GATE_MAPPING[g_lower])
            else:
                cleaned.append(str(g_name))
    return list(set(cleaned))

def debug_run():
    print("=== STARTING VISION DEBUG RUN ===")
    print(f"--- Saving Debug Dataset to: {DEBUG_JSONL_PATH} ---")
    
    # Clear previous debug file
    if os.path.exists(DEBUG_JSONL_PATH):
        os.remove(DEBUG_JSONL_PATH)

    # Init Agents
    vision = VisionAgent()
    extractor = FigureExtractor()
    miner = TextMiner()
    session = requests.Session()
    
    for paper_id in TEST_PAPERS:
        print(f"\n\n>>> PROCESSING PAPER: {paper_id}")
        
        # 1. Download
        pdf_path = download_paper(paper_id, session=session)
        if not pdf_path:
            print("Download failed.")
            continue
            
        # 2. Text & Figures
        proc = PDFProcessor(pdf_path)
        full_text = proc.get_full_text()
        figures = extractor.extract_figures(pdf_path, config.FINAL_IMAGE_DIR)
        
        print(f"Found {len(figures)} figures/tables.")
        
        for fig in figures:
            print(f"\n   ---------------------------------------------------")
            print(f"   [Image] P{fig['page']}-Fig{fig['figure_number']}")
            print(f"   Caption: {fig['caption'][:100]}...")
            
            # A. Classification Score
            score = vision.get_classification_score(fig['image_path'], fig['caption'])
            print(f"   [SCORE] {score:.4f}")
            
            # For DEBUG, we process anything > 0.1 to see why it fails or succeeds.
            # In MAIN, this is usually 0.5
            if score > 0.1:
                # B. Deep Extraction
                descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                context = " ".join(descriptions)
                
                # C. Run VLM extraction
                details = vision.extract_details(fig['image_path'], fig['caption'], context)
                
                # D. Clean Gates
                raw_gates = details.get('gates_detected', [])
                cleaned_gates = clean_gates(raw_gates)
                
                # E. Logic Check (Simulation)
                is_valid = details.get("is_circuit", False)
                
                print(f"   [LOGIC CHECK] Valid Circuit? {is_valid}")
                if not is_valid:
                     print(f"   [REASON] {details.get('reasoning', 'No reasoning provided')}")

                # F. Construct JSON Entry (Identical to Main)
                entry_data = {
                    "image_id": os.path.basename(fig['image_path']),
                    "arxiv_id": paper_id,
                    "page_number": fig['page'],
                    "figure_number": fig['figure_number'],
                    "caption": fig['caption'],
                    "quantum_gates": cleaned_gates,
                    "quantum_problem": details.get('algorithm', 'Unknown'),
                    "qubit_count": details.get('qubit_count', 0),
                    "descriptions": descriptions,
                    "analysis_full": details,
                    "hybrid_score": score,
                    "DEBUG_STATUS": "ACCEPTED" if (score > 0.5 and is_valid) else "REJECTED"
                }

                # G. Save to JSONL
                with open(DEBUG_JSONL_PATH, 'a', encoding='utf-8') as f:
                    json.dump(entry_data, f, ensure_ascii=False)
                    f.write('\n')
                
                # H. Console Report
                print("   [SAVED ENTRY]:")
                print(json.dumps(entry_data, indent=4))
            else:
                print("   [SKIPPED] Score too low.")

    print(f"\n=== DEBUG RUN COMPLETE. CHECK {DEBUG_JSONL_PATH} ===")

if __name__ == "__main__":
    debug_run()