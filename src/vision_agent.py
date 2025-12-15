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
            
            # --- ONLY BOOSTING KEYWORDS ---
            self.strong_circuit_keywords = [
                "quantum circuit", "gate sequence", "logic circuit", "compiled circuit", "ansatz"
            ]
            # (Negative keywords removed to prevent penalties)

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
        if match:
            json_str = match.group(1)
        json_str = json_str.replace(": True", ": true").replace(": False", ": false")
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        json_str = re.sub(r"([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', json_str)
        return json_str

    def get_classification_score(self, image_path, caption):
        self._clear_memory()
        
        caption_lower = str(caption).lower()
        
        # --- NEW SCORING STRATEGY ---
        # Base Text Score is 0.5 (Neutral). 
        # It never penalizes, only boosts to 1.0 if explicit keywords are found.
        text_score = 0.5 
        
        if any(k in caption_lower for k in self.strong_circuit_keywords):
            text_score = 1.0
            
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

            # --- WEIGHTED COMBINATION ---
            # 80% Vision, 20% Text
            # Example: Noisy Circuit (V=0.4) + Neutral Caption (T=0.5) 
            # Result: (0.4 * 0.8) + (0.5 * 0.2) = 0.32 + 0.10 = 0.42 (PASSES > 0.40)
            final_score = (vision_score * 0.80) + (text_score * 0.20)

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
            
            data = None
            clean_str = self._repair_json(response_text)
            try: data = json.loads(clean_str)
            except:
                try: data = ast.literal_eval(clean_str)
                except: return {"is_circuit": False, "reasoning": "Unrecoverable JSON", "raw": response_text}

            if not isinstance(data, dict): return {"is_circuit": False, "reasoning": "Output not a Dict", "raw": response_text}

            if data.get("is_circuit", False):
                gates = data.get("gates", [])
                if not gates:
                     data["is_circuit"] = False
                     data["reasoning"] = "Rejected: Circuit flagged but 0 gates found."
                
                valid_gates = []
                for g in gates:
                    g_str = str(g)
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