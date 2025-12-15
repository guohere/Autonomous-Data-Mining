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
            # 1. Aggressive 4-bit Quantization for Consumer GPUs
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            
            # 2. Load Model
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True
            )
            
            # 3. Limit Image Resolution (Crucial for VRAM)
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=512*28*28 
            )

            # 4. Setup Classification Tokens
            self.pos_token_ids = self._get_token_ids(["Yes", "yes", "Circuit", "circuit", "Diagram", "True"])
            self.neg_token_ids = self._get_token_ids(["No", "no", "Plot", "plot", "Graph", "graph", "False", "Chart"])
            
            # 5. Hybrid Scoring Keywords
            # Strong Boost: Explicitly mentions circuit types
            self.strong_circuit_keywords = [
                "quantum circuit", "gate sequence", "logic circuit", 
                "compiled circuit", "ansatz", "circuit diagram"
            ]
            # Penalty: Explicitly mentions data plots or syntax tables
            self.negative_keywords = [
                "plot", "graph", "data", "curve", "fidelity", 
                "error rate", "syntax", "definition", "table", "performance"
            ]

        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def _get_token_ids(self, word_list):
        """Helper to pre-calculate token IDs for fast scoring."""
        tokenizer = self.processor.tokenizer
        ids = []
        for word in word_list:
            # Check both "Word" and " Word" (prefixed space)
            for c in [word, " " + word]:
                tokens = tokenizer.encode(c, add_special_tokens=False)
                if len(tokens) == 1: ids.append(tokens[0])
        return list(set(ids))

    def _clear_memory(self):
        """Forces CUDA cache clearing."""
        gc.collect()
        torch.cuda.empty_cache()

    def _repair_json(self, json_str):
        """
        Indestructible JSON Repair: Handles JSON, Python Dicts, and broken syntax.
        """
        # 1. Strip Markdown
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        
        # 2. Extract the largest {...} block
        match = re.search(r"(\{.*\})", json_str, re.DOTALL)
        if match:
            json_str = match.group(1)
            
        # 3. Common LLM Fixes
        # Fix Python Booleans (True -> true)
        json_str = json_str.replace(": True", ": true").replace(": False", ": false")
        # Fix Trailing Commas in lists/objects (e.g., [1, 2,] -> [1, 2])
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        # Fix missing quotes around keys (e.g., {gates: ...} -> {"gates": ...})
        json_str = re.sub(r"([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', json_str)
        
        return json_str

    def get_classification_score(self, image_path, caption):
        """
        Calculates HYBRID Score: 70% Vision + 30% Text.
        """
        self._clear_memory()
        
        caption_lower = str(caption).lower()
        text_score = 0.0
        
        # Text Logic
        if any(k in caption_lower for k in self.strong_circuit_keywords):
            text_score = 1.0  # Strong Boost
        if any(k in caption_lower for k in self.negative_keywords):
            text_score = -0.5 # Drag Down
            
        try:
            image = Image.open(image_path).convert("RGB")
            prompt = f"Context: {caption[:200]}. Is this strictly a Quantum Circuit diagram? Answer Yes or No."
            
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

            # Hybrid Combination
            if text_score < 0:
                final_score = vision_score * 0.5 # Penalty
            elif text_score > 0:
                final_score = (vision_score * 0.70) + (text_score * 0.30)
            else:
                final_score = vision_score # Pure vision if text is neutral

            return max(0.0, min(1.0, final_score))

        except Exception as e:
            # Fallback to a low score if Vision fails
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        """
        Extracts structural details (gates, algorithm) using robust parsing.
        """
        self._clear_memory()
        try:
            image = Image.open(image_path).convert("RGB")
            
            prompt = f"""
            Analyze this image. Context: "{caption[:300]}" Excerpt: "{paper_context[:500]}"
            If this is a QUANTUM CIRCUIT, extract details.
            
            1. Algorithm.
            2. Gates: List them explicitly (e.g. H, CNOT, Rz). 
               - Keep function gates like "add(q2, 1)" exactly as shown.
               - IF NO GATES are visible, return empty list [].
            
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
            
            # --- INDESTRUCTIBLE PARSING ---
            data = None
            clean_str = self._repair_json(response_text)
            
            # Attempt 1: Standard JSON
            try:
                data = json.loads(clean_str)
            except:
                # Attempt 2: Python AST (Handles single quotes 'Key': 'Value')
                try:
                    data = ast.literal_eval(clean_str)
                except:
                    return {"is_circuit": False, "reasoning": "Unrecoverable JSON", "raw": response_text}

            if not isinstance(data, dict):
                 return {"is_circuit": False, "reasoning": "Output not a Dict", "raw": response_text}

            # --- LOGIC GATES (Validation) ---
            if data.get("is_circuit", False):
                gates = data.get("gates", [])
                
                # Check 1: Empty Gates
                if not gates:
                     data["is_circuit"] = False
                     data["reasoning"] = "Rejected: Circuit flagged but 0 gates found."
                
                # Check 2: Description vs Gate
                valid_gates = []
                for g in gates:
                    g_str = str(g)
                    # Valid if short (<15 chars) OR contains math/function symbols like ( ) _
                    if len(g_str) < 15 or any(c in g_str for c in "()_"):
                        valid_gates.append(g)
                
                if not valid_gates:
                     data["is_circuit"] = False
                     data["reasoning"] = "Rejected: Extracted items are text descriptions, not gates."
                else:
                    data["gates"] = valid_gates

            return data

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}