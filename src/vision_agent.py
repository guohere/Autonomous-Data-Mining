import torch
import torch.nn.functional as F
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import os
import re
import config

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (4-bit Mode)...")
        try:
            # 1. Efficient 4-bit Loading Configuration
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int4_enable_fp32_cpu_offload=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            
            # 2. Load Model with Flash Attention if available (Faster)
            use_flash_attn = "flash_attention_2" if torch.cuda.get_device_capability()[0] >= 8 else "eager"
            
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                attn_implementation=use_flash_attn
            )
            
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=768*28*28 
            )

            # 3. Setup Tokens for Soft-Probability Scoring
            positive_words = ["Yes", "yes", "Circuit", "circuit", "Diagram", "True"]
            negative_words = ["No", "no", "Plot", "plot", "Graph", "graph", "False", "Chart"]
            
            self.pos_token_ids = self._get_token_ids(positive_words)
            self.neg_token_ids = self._get_token_ids(negative_words)
            
            print(f"[Vision] Soft-Score Tokens Loaded: {len(self.pos_token_ids)} pos, {len(self.neg_token_ids)} neg")

        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def _get_token_ids(self, word_list):
        """Helper: Resolves token IDs for a list of words, handling tokenizer nuances."""
        tokenizer = self.processor.tokenizer
        ids = []
        for word in word_list:
            candidates = [word, " " + word]
            for c in candidates:
                tokens = tokenizer.encode(c, add_special_tokens=False)
                if len(tokens) == 1:
                    ids.append(tokens[0])
        return list(set(ids))

    def get_classification_score(self, image_path, caption):
        """Returns a 'Soft Probability' (0.0 to 1.0) that the image is a Quantum Circuit."""
        try:
            image = Image.open(image_path).convert("RGB")
            
            prompt = f"""Analyze this image.
            Context: "{caption}"
            
            Is this image a Quantum Circuit diagram? 
            (Versus a data plot, graph, or bar chart).
            
            Answer:""" 
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                next_token_logits = outputs.logits[0, -1, :]
                probs = F.softmax(next_token_logits, dim=0)
                
                pos_score = probs[self.pos_token_ids].sum().item()
                neg_score = probs[self.neg_token_ids].sum().item()
                
                if (pos_score + neg_score) > 0:
                    final_score = pos_score / (pos_score + neg_score)
                else:
                    final_score = 0.0 
                    
                return final_score

        except Exception as e:
            print(f"[Vision Error] Soft-Score failed: {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        """
        Extracts structural details AND algorithm names into JSON.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- UPDATED PROMPT FOR ALGORITHM EXTRACTION ---
            prompt = f"""
            Analyze this Quantum Physics image.
            Context Caption: "{caption}"
            Paper Excerpt: "{paper_context[:800]}"

            Task: Extract details if this is a QUANTUM CIRCUIT.
            
            1. **Reasoning**: Briefly explain visual features (wires, gates).
            2. **Algorithm**: Identify the specific algorithm (e.g., "Grover", "Shor", "VQE", "QFT", "Teleportation") based on the caption or specific gate patterns. If generic/unknown, use "Unknown".
            3. **Qubit Count**: Count horizontal lines.
            4. **Gates**: List text inside boxes (e.g. H, X, CNOT).
            
            Output strictly valid JSON. No markdown.
            Format:
            {{
                "is_circuit": true,
                "reasoning": "...",
                "algorithm": "...",
                "qubit_count": 0,
                "gates": ["..."]
            }}
            """
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            
            generated_ids = outputs[0][len(inputs.input_ids[0]):]
            response_text = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            # Parsing Logic
            clean_text = response_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match:
                return json.loads(json_match.group(0))
            else:
                return {
                    "is_circuit": False, 
                    "reasoning": "Model output invalid JSON", 
                    "raw_output": clean_text
                }

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}