import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import os
import re
import gc
import config

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (Probabilistic Mode)...")
        
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True # Safety net if GPU gets full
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
            
            # PRE-CALCULATE TOKEN IDs for "Yes" and "No"
            # This allows us to check the raw probability of these specific words
            # Note: Qwen tokenizer might have different IDs for "Yes" vs " Yes"
            # We will look for the most common versions.
            self.yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
            self.no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
            
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def get_classification_score(self, image, caption):
        """
        Step 1: Returns the probability (0.0 - 1.0) that the image is a circuit.
        """
        prompt = f"""
        Caption: "{caption}"
        Question: Is this image a QUANTUM CIRCUIT diagram?
        Answer strictly Yes or No.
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
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=1, # We only need the first word ("Yes" or "No")
                return_dict_in_generate=True, 
                output_scores=True,
                do_sample=False
            )
            
        # --- MATH MAGIC HERE ---
        # Get the logits (raw scores) for the first generated token
        first_token_scores = outputs.scores[0][0] # Shape: [vocab_size]
        
        # Extract score for YES and NO
        yes_score = first_token_scores[self.yes_token_id].item()
        no_score = first_token_scores[self.no_token_id].item()
        
        # Softmax: Convert raw numbers to probabilities (0.0 to 1.0)
        # p(Yes) = e^yes / (e^yes + e^no)
        probs = torch.softmax(torch.tensor([yes_score, no_score]), dim=0)
        confidence_yes = probs[0].item()
        
        return confidence_yes

    def analyze_circuit(self, image_path: str, caption: str) -> dict:
        if not os.path.exists(image_path):
            return {"is_circuit": False, "error": "File Missing"}
        
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()

        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- STEP 1: CALCULATE REAL CONFIDENCE ---
            score = self.get_classification_score(image, caption)
            
            # Filter Logic: If confidence is low, don't bother extracting
            if score < 0.7: # Adjustable threshold
                return {
                    "is_circuit": False,
                    "confidence": score,
                    "reason": "Low Probability"
                }
            
            # --- STEP 2: EXTRACT GATES (Only if score is high) ---
            prompt = f"""
            This is a quantum circuit diagram.
            Context Caption: "{caption}"
            
            Task:
            1. List every specific quantum gate symbol seen (e.g., H, CNOT, Measure, RZ).
            2. Identify the Algorithm name if possible.
            
            Output strictly in JSON:
            {{
                "gates": ["Gate1", "Gate2"],
                "algorithm": "Name or Unknown"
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
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=256,
                    do_sample=False
                )
            
            # Decode Text
            if hasattr(outputs, 'sequences'): ids = outputs.sequences
            else: ids = outputs
            
            output_text = self.processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            
            # Parse JSON
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            data = {"gates": [], "algorithm": "Unknown"}
            
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                except: pass
            
            return {
                "is_circuit": True,
                "confidence": score, # Real calculated probability
                "gates": data.get("gates", []),
                "algorithm": data.get("algorithm", "Unknown"),
                "raw_text": output_text
            }

        except Exception as e:
            if "CUDA out of memory" in str(e):
                print(f"[Vision Error] OOM on {os.path.basename(image_path)}")
                torch.cuda.empty_cache()
            else:
                print(f"[Vision Error] {e}")
            return {"is_circuit": False, "error": str(e)}