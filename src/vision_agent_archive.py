import torch
import torch.nn.functional as F
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import gc 
import re
import config

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (Low-VRAM Mode)...")
        try:
            # 1. Aggressive 4-bit Quantization
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,   # Saves extra memory
                bnb_4bit_quant_type="nf4",        # Better accuracy/size ratio
                bnb_4bit_compute_dtype=torch.float16
            )
            
            # 2. Device Map Strategy: "balanced" helps split between GPU/CPU if needed
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True
            )
            
            # 3. Limit Image Resolution (Crucial for VRAM)
            # Reducing max_pixels from 768*28*28 to 512*28*28 significantly drops VRAM usage
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=512*28*28 
            )

            # Setup Tokens
            positive_words = ["Yes", "yes", "Circuit", "circuit", "Diagram", "True"]
            negative_words = ["No", "no", "Plot", "plot", "Graph", "graph", "False", "Chart"]
            self.pos_token_ids = self._get_token_ids(positive_words)
            self.neg_token_ids = self._get_token_ids(negative_words)
            
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def _get_token_ids(self, word_list):
        tokenizer = self.processor.tokenizer
        ids = []
        for word in word_list:
            candidates = [word, " " + word]
            for c in candidates:
                tokens = tokenizer.encode(c, add_special_tokens=False)
                if len(tokens) == 1:
                    ids.append(tokens[0])
        return list(set(ids))

    def _clear_memory(self):
        """Forces CUDA cache clearing. Essential for 8GB cards."""
        gc.collect()
        torch.cuda.empty_cache()

    def get_classification_score(self, image_path, caption):
        self._clear_memory() # Clear before starting
        try:
            image = Image.open(image_path).convert("RGB")
            prompt = f"""Context: {caption[:200]}. 
            Quantum circuit diagram:
              “A schematic showing qubits as parallel horizontal wires with time flowing left to right. 
              Boxes or symbols labeled with gate names (H, X, Z, CNOT, Rx, etc.) sit on the wires. 
              Multi‑qubit gates use control dots connected by vertical lines to target symbols, 
              and measurements use meter or ‘M’ symbols on the right.”​

            Is this strictly a Quantum Circuit diagram? Answer Yes or No.
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                next_token_logits = outputs.logits[0, -1, :]
                probs = F.softmax(next_token_logits, dim=0)
                
                pos_score = probs[self.pos_token_ids].sum().item()
                neg_score = probs[self.neg_token_ids].sum().item()
                
                if (pos_score + neg_score) > 0:
                    return pos_score / (pos_score + neg_score)
                return 0.0

        except Exception as e:
            print(f"[Vision Error] Soft-Score failed: {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        self._clear_memory() 
        try:
            image = Image.open(image_path).convert("RGB")
            
            prompt = f"""
            Analyze this image.
            Context: "{caption[:300]}"
            Excerpt: "{paper_context[:500]}"

            If this is a QUANTUM CIRCUIT, extract details.
            
            Quantum gates: “Individual operations on qubits drawn as labeled boxes or symbols on the wires; 
            single‑qubit gates (H, X, Z, rotations) act on one wire, 
            and controlled gates (CNOT, CZ, Toffoli) show control dots connected to a target symbol on another wire.
            
            1. Algorithm (e.g. Grover, VQE).
            2. List Gates explicitly (H, CNOT, Measure). Do not list labels like "State Preparation".
            
            Output strictly valid JSON:
            {{
                "is_circuit": true,
                "reasoning": "...",
                "algorithm": "...",
                "qubit_count": 0,
                "gates": ["..."]
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
            
            generated_ids = outputs[0][len(inputs.input_ids[0]):]
            response_text = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            if "![ ]" in response_text or "(![]" in response_text:
                return {"is_circuit": False, "reasoning": "Model Collapse Error"}

            clean_text = response_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match:
                data = json.loads(json_match.group(0))
                
                # --- NEW SAFETY LOGIC ---
                # 1. Reject if "is_circuit" is true but gates are empty
                gates = data.get("gates", [])
                if data.get("is_circuit", False) and not gates:
                    data["is_circuit"] = False
                    data["reasoning"] = "Rejected: Model claimed circuit but found 0 gates."
                
                # 2. Reject if gates look like long text descriptions (hallucinations)
                # Example: "Rabi sequence for qubit 1" is NOT a gate.
                valid_gates = [g for g in gates if len(str(g)) < 15] # Standard gates are short (H, CNOT, Rz)
                if data.get("is_circuit", False) and len(valid_gates) == 0:
                     data["is_circuit"] = False
                     data["reasoning"] = "Rejected: Extracted items are descriptions, not gates."

                return data
            else:
                return {"is_circuit": False, "reasoning": "Invalid JSON", "raw": clean_text}

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}