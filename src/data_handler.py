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
        """
        Initializes output paths and ensures the CSV header exists.
        """
        self.csv_path = config.CSV_OUTPUT_PATH
        self.jsonl_path = os.path.join(os.path.dirname(config.FINAL_JSON_PATH), f"dataset_{config.EXAM_ID}.jsonl")
        self.final_json_path = config.FINAL_JSON_PATH
        
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Arxiv ID", "Extracted Images"])

    def log_paper_count(self, paper_id, count):
        """
        Logs the number of images extracted for a specific paper to the CSV.

        Parameters
        ----------
        paper_id : str
            The Arxiv ID.
        count : int
            Number of valid images found.
        """
        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([paper_id, count])

    def log_remaining_papers(self, all_paper_ids, processed_ids):
        """
        Fills the CSV with blank entries for papers that were not processed
        (e.g., because the image goal was reached).

        Parameters
        ----------
        all_paper_ids : List[str]
            Full list of papers from the exam text file.
        processed_ids : Set[str]
            Set of paper IDs that were already processed.
        """
        print("--- Finalizing CSV with remaining papers ---")
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for pid in all_paper_ids:
                if pid not in processed_ids:
                    writer.writerow([pid, ""]) 

    def save_entry(self, entry_key, entry_data):
        """
        Appends a single dataset entry to the temporary JSONL file.
        
        Parameters
        ----------
        entry_key : str
            The unique filename of the image.
        entry_data : dict
            The metadata dictionary.

        Returns
        -------
        bool
            True if save was successful, False otherwise.
        """
        try:
            with open(self.jsonl_path, 'a', encoding='utf-8') as f:
                single_entry = {entry_key: entry_data}
                f.write(json.dumps(single_entry, ensure_ascii=False) + "\n")
            return True
        except Exception as e:
            print(f"[DataHandler Error] Could not save entry: {e}")
            return False

    def get_accepted_filenames(self):
        """
        Reads the JSONL file to identify which images have already been processed
        (useful for resuming interrupted runs).

        Returns
        -------
        Set[str]
            A set of filenames found in the dataset.
        """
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
        """
        Converts the temporary JSONL (Lines) file into the final valid JSON dictionary format.
        """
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

    

    def clean_gates(self, raw_list):
        """
        Normalizes a list of quantum gate names into a standard format.
        
        Example transformations:
        - 'rx(0.5)' -> 'RX(0.5)'
        - 'ccx' -> 'Toffoli'
        - 'hadamard' -> 'H'

        Parameters
        ----------
        raw_list : List[str]
            Raw gate strings extracted by the VLM.

        Returns
        -------
        List[str]
            Sorted, normalized list of unique gates.
        """
        if not isinstance(raw_list, list): 
            return []

        # 1. A rich mapping of aliases to standard names
        mapping = {
            "h": "H", "hadamard": "H", 
            "x": "X", "not": "X", "px": "X",
            "y": "Y", "py": "Y", 
            "z": "Z", "pz": "Z",
            "cnot": "CNOT", "cx": "CNOT", "cx_gate": "CNOT",
            "cz": "CZ", "cs": "CS",
            "s": "S", "sdg": "S†",
            "t": "T", "tdg": "T†",
            "rx": "RX", "ry": "RY", "rz": "RZ",
            "u1": "U1", "u2": "U2", "u3": "U3",
            "swap": "SWAP", "iswap": "iSWAP",
            "toffoli": "Toffoli", "ccx": "Toffoli",
            "measure": "Measure", "m": "Measure",
            "barrier": "Barrier", "id": "Identity"
        }

        cleaned = set()

        for item in raw_list:
            # Handle dicts (e.g. from Qiskit dumps) or plain strings
            g_raw = item.get("gate", str(item)) if isinstance(item, dict) else str(item)
            g_str = g_raw.strip()
            
            # 2. Regex to separate the Base Name from the Parameters
            # Matches: "rx", "rx(0.5)", "U3(0.1, 0.2)", "control-Z"
            # Group 1 (Base): Starts with letters, allows numbers (e.g., U3) or 'dagger'
            # Group 2 (Params): Optional content inside parenthesis
            match = re.match(r'^([a-zA-Z0-9†\-\_]+)(?:\((.*)\))?$', g_str)

            if match:
                base_name = match.group(1).lower().replace("gate", "").strip()
                params = match.group(2)  # This is None if no parenthesis existed

                # Normalize the base name using the map, or fallback to Uppercase
                norm_name = mapping.get(base_name, base_name.upper())

                # 3. Reconstruct: If it had params, keep them attached to the normalized name
                if params:
                    final_gate = f"{norm_name}({params})"
                else:
                    final_gate = norm_name
                
                cleaned.add(final_gate)
            
            else:
                # Fallback for very weird formats (just keep them as-is)
                if len(g_str) < 20: 
                    cleaned.add(g_str)

        return sorted(list(cleaned))