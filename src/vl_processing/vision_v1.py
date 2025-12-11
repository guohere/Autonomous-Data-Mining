import csv
import os
import sys
import json
import time
import random
from datetime import datetime
from tqdm import tqdm
from sentence_transformers import util

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
project_root = os.path.dirname(parent_dir)

# --- IMPORTS ---
from utils import QuantumPaperParser, load_arxiv_papers, download_arxiv_paper
from quantum_analysis import QuantumKnowledgeBase
from ai_judge import CircuitJudge
from vision_agent import VisionAgent
# Optional: Import Vision Agent (Uncomment when you have src/vision_agent.py)
# from vision_agent import VisionAgent 

# --- CONFIGURATION ---
EXAM_ID = "63"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

# Files
PAPER_LIST_FILE = os.path.join(project_root, "paper_list_63.txt")
# Output CSV now includes timestamp so you can run multiple experiments
CSV_OUTPUT_FILE = os.path.join(project_root, f"paper_list_{EXAM_ID}_{TIMESTAMP}.csv")

# Batch Control
START_INDEX = 0
END_INDEX = 30  

def update_csv_log(csv_path, paper_id, count, locations=""):
    """Appends the result to the CSV file with 3 columns."""
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            # New Header with Locations
            writer.writerow(["Arxiv ID", "Extracted Images", "Circuit Locations"])
        writer.writerow([paper_id, count, locations])

def main():
    # 1. Initialize AI Engines
    print("[System] Initializing Text AI Judge...")
    kb_engine = QuantumKnowledgeBase()
    judge = CircuitJudge(threshold=0.25) # Set your threshold here
    
    # VISION UPGRADE: Uncomment to load the vision model
    print("[System] Initializing Vision Agent...")
    vision_brain = VisionAgent()

    # 2. Load Paper List
    if not os.path.exists(PAPER_LIST_FILE):
        print(f"[Error] File not found: {PAPER_LIST_FILE}")
        return

    all_papers = load_arxiv_papers(PAPER_LIST_FILE)
    if not all_papers:
        print("No papers found.")
        return

    # Apply Batch Slicing
    target_papers = all_papers[START_INDEX:END_INDEX] if END_INDEX else all_papers[START_INDEX:]
    print(f"[System] Processing {len(target_papers)} papers...\n")

    total_circuits_collected = 0
    
    # 3. Main Loop
    with tqdm(total=len(target_papers), desc="Processing", unit="paper") as pbar:
        
        for paper_id in target_papers:
            # A. Download (Uses the cache check internally)
            pdf_path = download_arxiv_paper(paper_id)
            
            if not pdf_path:
                update_csv_log(CSV_OUTPUT_FILE, paper_id, 0, "Download Failed")
                pbar.update(1) 
                continue

            valid_circuit_count = 0
            location_tags = [] # Stores "Pg1_Fig2"
            
            try:
                # B. Initialize Parser
                # Note: Ensure utils.py accepts (pdf_path, paper_id, kb_engine) order!
                parser = QuantumPaperParser(pdf_path, paper_id, kb_engine)
                
                # C. Extract Metadata & Text-Based Filter
                raw_metadata, clean_text = parser.extract_metadata()
                
                # If you want to use vision, you must extract images FIRST
                saved_figures_map = parser.extract_figures() 
                
                if saved_figures_map:
                    # Print first 3 keys to check format (e.g., are they '1' or 'Fig1'?)
                    debug_keys = list(saved_figures_map.keys())[:3] 
                    pbar.write(f"[Debug] Image Map Keys: {debug_keys}") 
                else:
                    pbar.write(f"[Debug] No images extracted for {paper_id}")

                final_metadata = []
                if len(clean_text) < 500:
                    pbar.write(f"[CRITICAL] {paper_id}: Text is empty/too short! ({len(clean_text)} chars). Download might be corrupt.")
                
                # Check if we are finding captions
                if len(raw_metadata) == 0:
                    pbar.write(f"[CRITICAL] {paper_id}: Found 0 captions. Regex issue in utils.py?")
                else:
                    pbar.write(f"[Debug] {paper_id}: Found {len(raw_metadata)} captions.")

                for item in raw_metadata:
                    caption = item.get('caption_text', '').strip()
                    fig_num = item.get('figure_number')

                    if len(caption) < 10: 
                        continue

                    # --- 1. Text Score Calculation ---
                    # We calculate this once and reuse it
                    caption_emb = judge.model.encode(caption, convert_to_tensor=True)
                    text_score = util.cos_sim(judge.anchor_embedding, caption_emb).item()
                    
                    # --- 2. Decision Logic ---
                    is_kept = False
                    
                    hybrid_score = text_score # Default to text score if vision fails
                    if text_score > 0.15:
                        pbar.write(f"   [Check] Fig{fig_num} | Text Score: {text_score:.3f}")

                    lookup_key = str(fig_num).strip()
                    img_path = saved_figures_map.get(lookup_key)
                    
                    pbar.write(f"----------> image path: {img_path}")

                    if img_path and os.path.exists(img_path):
                        # Ask the Vision Model
                        vision_res = vision_brain.analyze_circuit(img_path, caption)
                        visual_score = vision_res['visual_score']
                        
                        # --- STEP 3: HYBRID DECISION ---
                        # 60% Text (Context) + 40% Vision (Reality)
                        hybrid_score = (text_score * 0.6) + (visual_score * 0.4)
                        pbar.write(f"       -> Vision Analysis: {vision_res['analysis'][:50]}... (Score: {visual_score})")
                        pbar.write(f"       -> Hybrid Score: {hybrid_score:.3f}")
                        if hybrid_score > 0.35:
                            is_kept = True
                            # Save the rich description!
                            item['vision_description'] = vision_res['analysis']
                            pbar.write(f"   [Found] Fig{fig_num} | Hybrid: {hybrid_score:.2f} | {vision_res['analysis'][:40]}...")
                        else:
                            # Optional: Delete image if rejected to save space
                            # os.remove(img_path)
                            pass
                    
                    else:
                        # Fallback: If image missing, rely strictly on text
                        if text_score > 0.30:
                            is_kept = True
                        else:
                            is_kept = False
                            if text_score > 0.15:
                                pbar.write(f"       -> [Rejected] Image missing & text score {text_score:.3f} too low (needs >0.45).")

                    # --- SAVE IF KEPT ---
                    if is_kept:
                        item['scores'] = {
                            'text': round(text_score, 4),
                            'hybrid': round(hybrid_score, 4)
                        }
                        final_metadata.append(item)
                        
                        tag = f"Pg{item.get('page_number','?')}_Fig{fig_num}"
                        location_tags.append(tag)

                valid_circuit_count = len(final_metadata)
                locations_str = "; ".join(location_tags)
                
                # E. Save JSON Dataset
                if valid_circuit_count > 0:
                    json_path = os.path.join(parser.output_folder, "dataset.json")
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(final_metadata, f, indent=4)
                
                parser.close()
                
            except Exception as e:
                pbar.write(f"[Error] {paper_id}: {e}")
                valid_circuit_count = 0
                locations_str = "Error"

            # F. Log to CSV
            update_csv_log(CSV_OUTPUT_FILE, paper_id, valid_circuit_count, locations_str)
            total_circuits_collected += valid_circuit_count
            
            # G. Stop Condition
            if total_circuits_collected >= 250:
                pbar.write("[Success] Reached 250 images. Stopping early.")
                break

            # H. Sleep (Politeness)
            sleep_time = random.uniform(3, 4)
            pbar.set_postfix({"Found": total_circuits_collected, "Last": f"{sleep_time:.1f}s"})
            time.sleep(sleep_time)
            pbar.update(1)

if __name__ == "__main__":
    main()