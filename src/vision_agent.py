import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import os
import gc
import math
import config

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH}...")
        try:
            # --- STABILITY FIX ---
            # using float32 for compute prevents NaN/Infinity in the logits
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int4_enable_fp32_cpu_offload=True,
                bnb_4bit_compute_dtype=torch.float32  # <--- CHANGED FROM float16
            )
            
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                attn_implementation="eager"
            )
            
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=768*28*28 
            )
            
            # Pre-compute token IDs for the "Forced Choice"
            self.tokenizer = self.processor.tokenizer
            
            # We explicitly define the "buckets" of tokens we care about
            self.yes_tokens = ["Yes", "yes", "YES", " Yes", " yes"]
            self.no_tokens = ["No", "no", "NO", " No", " no"]
            
            self.yes_ids = [self.tokenizer.encode(t, add_special_tokens=False)[0] for t in self.yes_tokens]
            self.no_ids = [self.tokenizer.encode(t, add_special_tokens=False)[0] for t in self.no_tokens]
            
            print(f"[Vision] Target Token IDs -> YES: {self.yes_ids} | NO: {self.no_ids}")

        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def get_classification_score(self, image_path, caption):
        torch.cuda.empty_cache()
        gc.collect()
        try:
            image = Image.open(image_path).convert("RGB")
            
            prompt = f"""
            Task: Classify this image.
            Context: {caption}
            Labels:
            - YES: Quantum Circuit (wires, gates H/X/CNOT, qubit lines)
            - NO: Data Plot (axes, scatter, curves, bars, histograms)

            Is this a Quantum Circuit? Answer YES or NO.
            Answer:""" 
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Grab logits for the NEXT token (last position)
                next_token_logits = outputs.logits[0, -1, :]

            # --- DEBUGGING X-RAY ---
            # Print the Top 3 things the model actually wants to say
            top_k_scores, top_k_ids = torch.topk(next_token_logits, 3)
            debug_tokens = [self.tokenizer.decode([i]) for i in top_k_ids]
            # ----------------------

            # 1. Extract Max Logits
            max_yes_logit = max([next_token_logits[i].item() for i in self.yes_ids])
            max_no_logit = max([next_token_logits[i].item() for i in self.no_ids])

            # 2. Check for NaN (The silent killer)
            if math.isnan(max_yes_logit) or math.isnan(max_no_logit):
                print(f"[Vision Debug] NaN Detected! Raw Logits -> Yes: {max_yes_logit}, No: {max_no_logit}")
                return 0.0

            # 3. Softmax Normalization (Forced Choice)
            stabilizer = max(max_yes_logit, max_no_logit)
            exp_yes = math.exp(max_yes_logit - stabilizer)
            exp_no = math.exp(max_no_logit - stabilizer)
            prob_yes = exp_yes / (exp_yes + exp_no)

            # Debug print to console so you can see it working
            print(f"   [Debug] {os.path.basename(image_path)} | Model predicted: {debug_tokens} | Score: {prob_yes:.4f}")

            return prob_yes
            
        except Exception as e:
            print(f"[Vision Error] Scoring failed: {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        # ... (Keep your existing extraction logic here) ...
        # Ensure you use self.model.generate() for extraction, not self.model(**inputs)
        return {"is_circuit": True, "reasoning": "Placeholder for extraction logic"}