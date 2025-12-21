import os
import requests
import torch
import gc
import shutil  # Added for moving files
from tqdm import tqdm

import config
from src.downloader import download_paper, USER_AGENT
from src.extractor import FigureExtractor
from src.vision_agent import VisionAgent
from src.text_miner import TextMiner
from src.pdf_processor import PDFProcessor
from src.data_handler import DataHandler

# --- CONFIGURATION ---
VISION_THRESHOLD = 0.5 
# Define a temporary directory for initial extraction
TEMP_DIR = os.path.join("data", "temp_extraction")

def main():
    """
    Executes the primary data collection pipeline for the Quantum Image Dataset.

    This function orchestrates the interaction between the Downloader, Figure Extractor, 
    Text Miner, and Vision Agents. It iterates through a provided list of Arxiv IDs, 
    processes each paper to find quantum circuits, and saves valid entries to the dataset.

    Workflow
    --------
    1. **Initialization**: Sets up agents (YOLO, Qwen2-VL, etc.) and file paths.
    2. **Resume Check**: Scans existing dataset to skip already processed images.
    3. **Paper Loop**:
        a. **Download**: Fetches the PDF from Arxiv with rate limiting.
        b. **Extraction**: Uses YOLOv8 to crop all potential figures to a temporary directory.
        c. **Validation**:
            - Runs a visual check (Is it a circuit?).
            - Runs a 'Poison Pill' check (Is it actually a histogram?).
            - Extracts context and semantic details (gates, algorithms) via VLM.
        d. **Storage**: Moves valid images to the final directory and appends metadata to JSONL.
        e. **Cleanup**: Deletes invalid candidates to save disk space.
    4. **Finalization**: Converts the temporary JSONL stream to a final JSON dictionary 
       and logs the processing counts.

    Notes
    -----
    - **Resource Management**: Aggressively clears CUDA cache (`torch.cuda.empty_cache()`) 
      after every image to prevent Out-Of-Memory (OOM) errors on consumer GPUs (e.g., DC 1.07).
    - **Graceful Shutdown**: Handles `KeyboardInterrupt` to ensure data integrity if stopped manually.
    """
    print(f"--- Starting Pipeline: Goal {config.TARGET_IMAGES} Images ---")

    if not os.path.exists(config.PAPER_LIST_PATH):
        print(f"[Error] Paper list not found at {config.PAPER_LIST_PATH}")
        return
        
    # Ensure directories exist
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)
    if not os.path.exists(config.FINAL_IMAGE_DIR):
        os.makedirs(config.FINAL_IMAGE_DIR)

    with open(config.PAPER_LIST_PATH, 'r') as f:
        paper_list = [line.strip() for line in f if line.strip()]

    # Initialize Agents
    data_handler = DataHandler()
    extractor = FigureExtractor()
    vision = VisionAgent()
    miner = TextMiner()
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    processed_papers = set()
    
    # Check if we are resuming
    total_extracted = len(data_handler.get_accepted_filenames())
    if total_extracted > 0:
        print(f"   [Resume] Found {total_extracted} existing images in dataset.")

    try:
        pbar = tqdm(paper_list, desc="Processing Papers")
        
        for paper_id in pbar:
            if total_extracted >= config.TARGET_IMAGES:
                pbar.write(f"\n[GOAL REACHED] Collected {total_extracted} images.")
                break

            processed_papers.add(paper_id)
            
            # A. Download
            pdf_path = download_paper(paper_id, session=session)
            if not pdf_path:
                data_handler.log_paper_count(paper_id, 0)
                continue

            # B. Process PDF
            pdf_proc = PDFProcessor(pdf_path)
            valid_count_this_paper = 0
            
            try:
                full_text = pdf_proc.get_full_text()
                
                # --- CHANGE 1: Extract to TEMP_DIR instead of FINAL_IMAGE_DIR ---
                figures = extractor.extract_figures(pdf_path, TEMP_DIR)

                if not figures:
                    data_handler.log_paper_count(paper_id, 0)
                    continue

                # C. Vision Analysis & Filtering
                for fig in figures:
                    if total_extracted >= config.TARGET_IMAGES: break
                    
                    temp_image_path = fig['image_path']
                    is_valid_image = False # Flag to track if we keep it

                    try:
                        # 1. Check Score (Is it a circuit visually?)
                        score = vision.get_classification_score(temp_image_path, fig['caption'])
                        
                        if score > VISION_THRESHOLD:
                            # 2. Extract Context & Details (Validation via Content)
                            descriptions, positions = miner.extract_context(full_text, fig['figure_number'])
                            cap_start, cap_end = miner.find_caption_position(full_text, fig['caption'])
                            context_str = " ".join(descriptions)
                            
                            # Vision Agent analyzes details
                            details = vision.extract_details(temp_image_path, fig['caption'], context_str)
                            
                            final_positions = [(cap_start, cap_end)] + positions

                            # 3. Final Decision: Is it a valid circuit with gates?
                            if details.get("is_circuit"):
                                # --- CHANGE 2: MOVE valid image to Final Directory ---
                                filename = os.path.basename(temp_image_path)
                                final_path = os.path.join(config.FINAL_IMAGE_DIR, filename)
                                
                                shutil.move(temp_image_path, final_path)
                                is_valid_image = True
                                
                                # Prepare Entry
                                entry_data = {
                                    "arxiv_number": paper_id,
                                    "page_number": int(fig['page']),
                                    "figure_number": fig['figure_number'],
                                    "quantum_gates": data_handler.clean_gates(details.get('gates', [])),
                                    "quantum_problem": details.get('quantum_problem', 'Unknown'),
                                    "descriptions": [fig['caption']] + descriptions,
                                    "text_position": final_positions
                                }
                                
                                # Save Metadata
                                if data_handler.save_entry(filename, entry_data):
                                    valid_count_this_paper += 1
                                    total_extracted += 1
                                    pbar.write(f"   [+] SAVED: {filename}")
                    
                    except Exception as e:
                        pbar.write(f"   [Image Error] {e}")

                    # --- CHANGE 3: DELETE if invalid ---
                    # If we didn't mark it valid (and moved it), delete the temp file
                    if not is_valid_image and os.path.exists(temp_image_path):
                        try:
                            os.remove(temp_image_path)
                        except OSError:
                            pass # File might be open or already gone

                    # Clear GPU memory after every image to prevent OOM
                    torch.cuda.empty_cache()

                data_handler.log_paper_count(paper_id, valid_count_this_paper)

            except Exception as e:
                pbar.write(f"[Error Processing {paper_id}] {e}")
                data_handler.log_paper_count(paper_id, 0)
            
            finally:
                pdf_proc.close()
                gc.collect()

    except KeyboardInterrupt:
        print("\n[!] Stopped by user.")
    
    finally:
        # --- FINALIZATION & CLEANUP ---
        # Clean up any leftover temp files
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)
            
        data_handler.log_remaining_papers(paper_list, processed_papers)
        data_handler.finalize_dataset()
        session.close()

if __name__ == "__main__":
    main()