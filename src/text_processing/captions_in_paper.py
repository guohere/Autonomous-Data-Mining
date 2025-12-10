import os
import sys
import json

# Get the directory of the current script (src/text_processing)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory (src)
parent_dir = os.path.dirname(current_dir)

# Add the parent directory to sys.path so Python can find 'utils.py'
sys.path.append(parent_dir)

from utils import QuantumPaperParser, download_arxiv_paper, load_arxiv_papers
from quantum_analysis import QuantumKnowledgeBase
from ai_judge import CircuitJudge
# ==========================================
# CONFIGURATION
# ==========================================
ARXIV_PAPERS = load_arxiv_papers("paper_list_63.txt") 
    
    # Or use manual list for testing:
    # :20  21:40 41:60
ARXIV_PAPERS = ARXIV_PAPERS[103:104]

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    kb_engine = QuantumKnowledgeBase()
    judge = CircuitJudge(threshold=0.30)
    
    for paper_id in ARXIV_PAPERS:
        print(f"\n--- Processing {paper_id} ---")

        # 1. Download
        pdf_path = download_arxiv_paper(paper_id)

        if pdf_path:
            #print("downloaded!!!!!")
            
            parser = QuantumPaperParser(pdf_path, paper_id, kb_engine)

            # --- Task A: Get list of captions ---
            metadata_list, clean_text = parser.extract_metadata()
            
            print(f"Found {len(metadata_list)} figures.")

            # 2. Save Metadata to JSON (Structured Data)
            json_path = os.path.join(parser.output_folder, "figures_metadata.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(metadata_list, f, indent=4)
            print(f"Metadata saved to: {json_path}")
            
            caption_file_path = os.path.join(parser.output_folder, "captions_list.txt")
            with open(caption_file_path, "w", encoding="utf-8") as f:
                f.write(f"CAPTIONS FOR {paper_id}\n")
                f.write("="*30 + "\n\n")
                
                for item in metadata_list:
                    # Clean format: [Page X] Figure Y: Caption...
                    line = f"[Page {item['page_number']}] {item['caption_text']}\n\n"
                    
                    f.write(line)
            
            print(f"Caption list saved to: {caption_file_path}")

            # 3. Save Clean Text (for verification)
            text_path = os.path.join(parser.output_folder, "clean_body_text.txt")
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(clean_text)

            parser.close()
        
        else:
            print("Skipping due to download error.")