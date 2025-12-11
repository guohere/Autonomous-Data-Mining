from sentence_transformers import SentenceTransformer, util
import torch

class CircuitJudge:
    def __init__(self, model_name='all-MiniLM-L6-v2', threshold=0.35):
        print(f"[AI Judge] Loading model {model_name}...")
        # This downloads a small, fast BERT model (only ~80MB)
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
        
        # The concept we are looking for
        self.anchor_text = "A schematic diagram of a quantum circuit with qubits and gates."
        self.anchor_embedding = self.model.encode(self.anchor_text, convert_to_tensor=True)

    def is_circuit(self, caption):
        """Returns True if the caption semantically matches a quantum circuit."""
        if not caption or len(caption) < 10:
            return False
            
        # Encode the incoming caption
        caption_embedding = self.model.encode(caption, convert_to_tensor=True)
        
        # Calculate Cosine Similarity (0 to 1)
        score = util.cos_sim(self.anchor_embedding, caption_embedding).item()
        print(f"   [AI Judge] {score:.4f} | {caption[:60]}...")
        # Debug print to help you tune the threshold
        # print(f"   [Judge] Score: {score:.3f} | Caption: {caption[:30]}...")
        
        return score > self.threshold