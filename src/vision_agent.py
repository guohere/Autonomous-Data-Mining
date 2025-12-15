import torch
import torch.nn.functional as F
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import gc 
import re
import config
import ast

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (Low-VRAM Mode)...")
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True
            )
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=512*28*28 
            )

            self.pos_token_ids = self._get_token_ids(["Yes", "yes", "Circuit", "circuit", "Diagram", "True"])
            self.neg_token_ids = self._get_token_ids(["No", "no", "Plot", "plot", "Graph", "graph", "False", "Chart"])
            
            self.strong_circuit_keywords = [
                "quantum circuit", "gate sequence", "logic circuit", "compiled circuit", "ansatz"
            ]

        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def _get_token_ids(self, word_list):
        tokenizer = self.processor.tokenizer
        ids = []
        for word in word_list:
            for c in [word, " " + word]:
                tokens = tokenizer.encode(c, add_special_tokens=False)
                if len(tokens) == 1: ids.append(tokens[0])
        return list(set(ids))

    def _clear_memory(self):
        gc.collect()
        torch.cuda.empty_cache()

    def _repair_json(self, json_str):
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        match = re.search(r"(\{.*\})", json_str, re.DOTALL)
        if match: json_str = match.group(1)
        json_str = json_str.replace(": True", ": true").replace(": False", ": false")
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        json_str = re.sub(r"([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', json_str)
        return json_str

    def get_classification_score(self, image_path, caption):
        """
        Pure Vision Score + Text Bonus. 
        Text NEVER lowers the score.
        """
        self._clear_memory()
        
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
                
                pos = probs[self.pos_token_ids].sum().item()
                neg = probs[self.neg_token_ids].sum().item()
                
                vision_score = pos / (pos + neg) if (pos + neg) > 0 else 0.0

            # --- NEW SCORING: Vision is King ---
            final_score = vision_score
            
            # Text only provides a small bonus confidence
            if any(k in str(caption).lower() for k in self.strong_circuit_keywords):
                final_score += 0.15 

            return max(0.0, min(1.0, final_score))

        except Exception as e:
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        self._clear_memory()
        try:
            image = Image.open(image_path).convert("RGB")
            prompt = f"""
            Analyze this image. Context: "{caption[:300]}" Excerpt: "{paper_context[:500]}"
            If this is a QUANTUM CIRCUIT, extract details.

            Quantum gates: 
            “Individual operations on qubits drawn as labeled boxes or symbols on the wires; 
            single‑qubit gates (H, X, Z, rotations) act on one wire, 
            and controlled gates (CNOT, CZ, Toffoli) show control dots connected to a target symbol on another wire.
            

            1. Algorithm.
            2. Gates: List them explicitly. Keep function gates like "add(q2, 1)". IF NO GATES, return [].
            Output strictly valid JSON:
            {{ "is_circuit": true, "reasoning": "...", "algorithm": "...", "qubit_count": 0, "gates": ["..."] }}
            """
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
            
            generated_ids = outputs[0][len(inputs.input_ids[0]):]
            response_text = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            clean_str = self._repair_json(response_text)
            try: data = json.loads(clean_str)
            except:
                try: data = ast.literal_eval(clean_str)
                except: return {"is_circuit": False, "reasoning": "Unrecoverable JSON", "raw": response_text}

            if not isinstance(data, dict): return {"is_circuit": False, "reasoning": "Output not a Dict", "raw": response_text}

            # --- CRITICAL FIX: DO NOT REJECT IF GATES ARE MISSING ---
            # We trust the score. If the score was high enough to get here, it's a circuit.
            if data.get("is_circuit", False):
                gates = data.get("gates", [])
                
                # Filter bad gates, but DO NOT set is_circuit=False if result is empty
                valid_gates = []
                for g in gates:
                    g_str = str(g)
                    if len(g_str) < 15 or any(c in g_str for c in "()_"):
                        valid_gates.append(g)
                
                data["gates"] = valid_gates
                
                # Just add a warning note, don't reject
                if not valid_gates:
                    data["extraction_warning"] = "No standard gates extracted, but classified as circuit."

            return data

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}