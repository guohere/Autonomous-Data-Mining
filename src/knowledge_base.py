import re
from typing import List

# Regex patterns for high-precision gate detection
QUANTUM_GATES_DICT = {
    "Hadamard": [r"\bH\b", r"\bHadamard\b"],
    "CNOT": [r"\bCNOT\b", r"\bCX\b", r"\bc-not\b"],
    "Toffoli": [r"\bToffoli\b", r"\bCCX\b"],
    "Pauli-X": [r"\bPauli-X\b", r"\bX-gate\b"],
    "Pauli-Z": [r"\bPauli-Z\b", r"\bZ-gate\b"],
    "Phase": [r"\bPhase\b", r"\bP-gate\b", r"\bS-gate\b", r"\bT-gate\b"],
    "Measurement": [r"\bMeasurement\b", r"\bMeasure\b", r"\bM\b"],
    "Rotation": [r"\bRotation\b", r"\bRX\b", r"\bRY\b", r"\bRZ\b"],
    "SWAP": [r"\bSWAP\b"]
}

class KnowledgeBase:
    def extract_gates_from_text(self, text: str) -> List[str]:
        """Returns a list of unique gates found in the text."""
        found_gates = set()
        for gate_name, patterns in QUANTUM_GATES_DICT.items():
            for pat in patterns:
                if re.search(pat, text, re.IGNORECASE):
                    found_gates.add(gate_name)
                    break 
        return list(found_gates)

    def is_potential_circuit_caption(self, caption: str) -> bool:
        """Filter to skip obvious non-circuits (plots/graphs)."""
        text = caption.lower()
        negatives = ["plot", "graph", "performance", "fidelity", "error rate", "vs."]
        positives = ["circuit", "schematic", "network", "ansatz", "setup"]
        
        if any(neg in text for neg in negatives) and not any(pos in text for pos in positives):
            return False
        return True