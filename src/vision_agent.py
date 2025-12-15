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

            # Tokens
            self.pos_token_ids = self._get_token_ids(["Yes", "yes", "Circuit", "circuit", "Diagram", "True"])
            self.neg_token_ids = self._get_token_ids(["No", "no", "Plot", "plot", "Graph", "graph", "False", "Chart"])
            
            # --- REFINED KEYWORDS ---
            # Only boost if it REALLY sounds like a circuit
            self.strong_circuit_keywords = [
                "quantum circuit", "gate sequence", "logic circuit", "compiled circuit", "ansatz"
            ]
            # Penalize syntax definitions, plots, and tables
            self.negative_keywords = [
                "plot", "graph", "data", "curve", "fidelity", "error rate", "syntax", "definition", "table"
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
        """
        Aggressively repairs broken JSON from LLMs.
        """
        # 1. Remove markdown code blocks
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        
        # 2. Find the outer-most curly braces
        match = re.search(r"(\{.*\})", json_str, re.DOTALL)
        if match:
            json_str = match.group(1)
        
        # 3. Fix trailing commas (common error: ["H", "X",])
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        
        # 4. Fix missing quotes around keys (common error: {gates: [...]})
        # This regex looks for keys that don't have quotes
        json_str = re.sub(r"([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', json_str)
        
        return json_str

    def get_classification_score(self, image_path, caption):
        self._clear_memory()
        
        caption_lower = str(caption).lower()
        text_score = 0.0
        
        # Only boost for STRONG keywords
        if any(k in caption_lower for k in self.strong_circuit_keywords):
            text_score = 1.0
            
        # Immediate penalty for syntax/plots
        if any(k in caption_lower for k in self.negative_keywords):
            text_score = -0.5 # Negative score to drag it down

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

            # 3. Combine 
            # If text_score is negative, it will punish the vision score heavily
            if text_score < 0:
                final_score = vision_score * 0.5 
            elif text_score > 0:
                final_score = (vision_score * 0.70) + (text_score * 0.30)
            else:
                final_score = vision_score # Pure vision if text is neutral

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
            
            1. Algorithm.
            2. Gates: List them explicitly (e.g. H, CNOT, Rz, Measure). 
               - If a box has a function name like "add(q2, 1)", KEEP IT EXACTLY as "add(q2, 1)".
               - If it is a block labeled "Q(j,k)", KEEP IT as "Q(j,k)".
            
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
            
            # --- ROBUST PARSING ---
            try:
                clean_json_str = self._repair_json(response_text)
                data = json.loads(clean_json_str)
            except json.JSONDecodeError:
                return {"is_circuit": False, "reasoning": "JSON Parse Failed", "raw": response_text}
                
            # Logic Checks
            if data.get("is_circuit", False):
                gates = data.get("gates", [])
                
                # Check 1: Empty Gates
                if not gates:
                     data["is_circuit"] = False
                     data["reasoning"] = "Rejected: Circuit flagged but 0 gates found."
                
                # Check 2: Description vs Gate (Refined)
                # We allow long gates IF they contain parenthesis (indicating a function/parameter)
                valid_gates = []
                for g in gates:
                    g_str = str(g)
                    # It's valid if it's short OR contains math/function symbols
                    if len(g_str) < 15 or "(" in g_str or "_" in g_str:
                        valid_gates.append(g)
                
                if not valid_gates:
                     data["is_circuit"] = False
                     data["reasoning"] = "Rejected: Extracted items are text descriptions, not gates."
                else:
                    data["gates"] = valid_gates # Keep only the valid ones

            return data

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}