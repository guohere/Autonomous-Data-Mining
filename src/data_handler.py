import os
import csv
import json
import re
import config

class DataHandler:
    """
    Handles all file I/O operations: logging to CSV, saving JSONL entries, 
    finalizing the dataset, and cleaning up unused files.
    """

    def __init__(self):
        self.csv_path = config.CSV_OUTPUT_PATH
        self.jsonl_path = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), f"dataset_{config.EXAM_ID}.jsonl")
        self.final_json_path = config.FINAL_JSON_PATH
        
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Arxiv ID", "Extracted Images"])

    def log_paper_count(self, paper_id, count):
        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([paper_id, count])

    def log_remaining_papers(self, all_paper_ids, processed_ids):
        print("--- Finalizing CSV with remaining papers ---")
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for pid in all_paper_ids:
                if pid not in processed_ids:
                    writer.writerow([pid, ""]) 

    def save_entry(self, entry_key, entry_data):
        try:
            with open(self.jsonl_path, 'a', encoding='utf-8') as f:
                single_entry = {entry_key: entry_data}
                f.write(json.dumps(single_entry, ensure_ascii=False) + "\n")
            return True
        except Exception as e:
            print(f"[DataHandler Error] Could not save entry: {e}")
            return False

    def get_accepted_filenames(self):
        """Returns a set of filenames currently saved in the JSONL dataset."""
        accepted = set()
        if os.path.exists(self.jsonl_path):
            with open(self.jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        accepted.add(list(data.keys())[0])
                    except: pass
        return accepted

    def finalize_dataset(self):
        print("--- Converting temp data to Final JSON Dictionary... ---")
        final_dict = {}
        if os.path.exists(self.jsonl_path):
            with open(self.jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        final_dict.update(data)
                    except: continue
            
            with open(self.final_json_path, 'w', encoding='utf-8') as f:
                json.dump(final_dict, f, indent=4, ensure_ascii=False)
            print(f"--- SUCCESS: Dataset saved to {self.final_json_path} ---")

    def cleanup_orphaned_images(self):
        """
        Deletes any image in the output directory that is NOT in the final dataset.
        This handles cases where extraction finished but processing didn't.
        """
        print("\n--- Performing Final Cleanup of Orphaned Images ---")
        
        # 1. Get official list from JSON
        accepted_files = self.get_accepted_filenames()
        
        # 2. Check disk
        image_dir = config.FINAL_IMAGE_DIR
        if not os.path.exists(image_dir): return
        
        files_on_disk = os.listdir(image_dir)
        deleted_count = 0
        
        for fname in files_on_disk:
            if not fname.lower().endswith(".png"): continue
            
            # If file on disk is NOT in our accepted list -> Delete
            if fname not in accepted_files:
                try:
                    os.remove(os.path.join(image_dir, fname))
                    deleted_count += 1
                except OSError as e:
                    print(f"[Warning] Could not delete {fname}: {e}")
                    
        if deleted_count > 0:
            print(f"   [-] Deleted {deleted_count} unused images (orphans).")
        else:
            print("   [OK] No orphaned images found. Folder is clean.")

    def clean_gates(self, raw_list):
        mapping = {
            "hadamard": "H", "h": "H", "x": "X", "not": "X", "y": "Y", "z": "Z",
            "cnot": "CNOT", "cx": "CNOT", "cz": "CZ", "s": "S", "t": "T",
            "rx": "Rx", "ry": "Ry", "rz": "Rz", "swap": "SWAP",
            "toffoli": "Toffoli", "ccx": "Toffoli", "measure": "Measurement",
            "barrier": "Barrier"
        }
        cleaned = set()
        if not isinstance(raw_list, list): return []

        for item in raw_list:
            g_raw = item.get("gate", str(item)) if isinstance(item, dict) else str(item)
            g_clean = g_raw.lower().strip()
            g_clean = re.sub(r'\s*gate\s*', '', g_clean)
            match = re.match(r'^([a-z0-9†]+)', g_clean)
            
            if match:
                core_name = match.group(1)
                if core_name in mapping:
                    cleaned.add(mapping[core_name])
                elif len(core_name) <= 6 and core_name.isalnum():
                    cleaned.add(core_name.upper())

        return list(cleaned)