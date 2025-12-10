# quantum_analysis.py
import re
from typing import List, Dict, Tuple, Set
from sentence_transformers import SentenceTransformer, util
import torch

# --- STATIC KNOWLEDGE BASES ---
# High precision keywords for Gates (Regex matching is safer here)
QUANTUM_GATES_DICT = {
    "Hadamard": [r"\bH\b", r"\bHadamard\b"],
    "CNOT": [r"\bCNOT\b", r"\bCX\b", r"\bc-not\b", r"\bcontrolled-not\b"],
    "Toffoli": [r"\bToffoli\b", r"\bCCX\b", r"\bCCNOT\b"],
    "Pauli-X": [r"\bPauli-X\b", r"\bbit-flip\b", r"\bX-gate\b"],
    "Pauli-Z": [r"\bPauli-Z\b", r"\bphase-flip\b", r"\bZ-gate\b"],
    "Phase": [r"\bPhase\b", r"\bP-gate\b", r"\bS-gate\b", r"\bT-gate\b"],
    "Measurement": [r"\bMeasurement\b", r"\bMeasure\b", r"\bM\b"],
    "Rotation": [r"\bRotation\b", r"\bRX\b", r"\bRY\b", r"\bRZ\b"],
    "SWAP": [r"\bSWAP\b"]
}

class QuantumKnowledgeBase:
    """
    Handles the semantic understanding of Quantum Concepts.
    Loads the embedding model ONCE to save resources.
    """
    def __init__(self):
        print("[AI Model] Loading Neural Knowledge Base (all-MiniLM-L6-v2)...")
        # Runs locally on GPU if available, fully compliant with requirements
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Define semantic descriptions for Algorithms (Problem types)
        # This allows us to match "factorization" to "Shor's"
        self.algorithm_definitions = {
            "Shor's Algorithm": [
                "integer factorization", "finding prime factors", "period finding", "breaking rsa"
            ],
            "Grover's Algorithm": [
                "unstructured search", "database search", "amplitude amplification", "oracle search"
            ],
            "VQE": [
                "variational quantum eigensolver", "ground state energy", "molecular simulation", "ansatz optimization"
            ],
            "QAOA": [
                "quantum approximate optimization", "combinatorial optimization", "maxcut problem"
            ],
            "Quantum Teleportation": [
                "state transfer", "entanglement distribution", "alice and bob"
            ],
            "QFT": [
                "quantum fourier transform", "frequency domain", "phase estimation subroutine"
            ]
        }
        
        # Pre-compute embeddings for speed
        self.algo_embeddings = {}
        for name, phrases in self.algorithm_definitions.items():
            self.algo_embeddings[name] = self.model.encode(phrases, convert_to_tensor=True)

    def extract_gates(self, text: str) -> List[str]:
        """
        Extracts gates using strict Regex (High Precision).
        """
        found_gates = set()
        for gate_name, patterns in QUANTUM_GATES_DICT.items():
            for pat in patterns:
                # \b ensures we don't match 't' inside 'at'
                if re.search(pat, text, re.IGNORECASE):
                    found_gates.add(gate_name)
                    break # Found this gate, move to next gate type
        return list(found_gates)

    def predict_algorithm(self, text: str, threshold: float = 0.45) -> str:
        """
        Hybrid Search:
        1. Checks for exact keyword matches first (Fastest).
        2. Falls back to Semantic Similarity if unknown (Smartest).
        """
        # 1. Keyword Check (Tier 1)
        text_lower = text.lower()
        if "shor" in text_lower: return "Shor's Algorithm"
        if "grover" in text_lower: return "Grover's Algorithm"
        if "vqe" in text_lower: return "VQE"
        if "qaoa" in text_lower: return "QAOA"
        if "teleport" in text_lower: return "Quantum Teleportation"

        # 2. Semantic Check (Tier 2)
        query_embedding = self.model.encode(text, convert_to_tensor=True)
        
        best_algo = "Unknown"
        max_score = -1.0
        
        for name, target_embs in self.algo_embeddings.items():
            # Calculate cosine similarity with all definition phrases
            cos_scores = util.cos_sim(query_embedding, target_embs)
            best_phrase_score = torch.max(cos_scores).item()
            
            if best_phrase_score > max_score:
                max_score = best_phrase_score
                best_algo = name
        
        if max_score > threshold:
            return best_algo
            
        return "Unknown"
    

    def is_potential_circuit(self, caption: str) -> bool:
        """
        Decides if a figure is likely a Quantum Circuit based on the caption.
        Returns True for circuits/schematics, False for data plots/graphs.
        """
        text = caption.lower()
        
        # 1. Strong Positive Signals (It's a circuit)
        # "setup" often refers to experimental schematic
        positives = ["circuit", "schematic", "network", "ansatz", "setup", "gate sequence", "diagram"]
        
        # 2. Strong Negative Signals (It's a plot)
        negatives = ["plot", "graph", "performance", "fidelity", "error rate", "comparison", "function of", "vs.", "axis"]
        
        # Logic: If it has a negative word, it's likely a plot, UNLESS it effectively says "Circuit diagram"
        if any(neg in text for neg in negatives):
            # Double check: "Performance of the circuit" is a plot, not a circuit.
            return False
            
        if any(pos in text for pos in positives):
            return True
            
        # 3. Neutral/Unknown: Default to True to be safe (High Recall), 
        # or False to be strict. For a baseline, be safe:
        return True