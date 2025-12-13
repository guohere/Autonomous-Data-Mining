import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import config
import os

class VisionAgent:
    def __init__(self):
        print("[Vision] Loading Qwen2-VL (4-bit Optimization)...")
        
        # FIX: Use 4-bit quantization instead of 8-bit.
        # This reduces VRAM usage from ~16GB to ~8GB, preventing crashes.
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

        try:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto"
            )
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=1280*28*28
            )
            
            # Pre-fetch token IDs
            # Note: We use "Yes" and "No" (capitalized) as Qwen is case-sensitive
            self.yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
            self.no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
            print(f"[Vision] Initialized. Token IDs -> Yes: {self.yes_token_id}, No: {self.no_token_id}")

        except Exception as e:
            print(f"[Vision Critical Error] Failed to load model: {e}")
            raise e

    def analyze(self, image_path: str, caption: str) -> dict:
        """
        Returns dictionary with: is_circuit (bool), gates (list), problem (str).
        """

        if not os.path.exists(image_path):
            print(f"[Vision Warning] File not found: {image_path}")
            return {"is_circuit": False, "problem": "File Missing"}
        
        prompt = f"""
        Caption: "{caption}"
        Task: Analyze if this image is a QUANTUM CIRCUIT diagram.
        Output exactly in this format:
        IS_CIRCUIT: [Yes/No]
        GATES: [List visible gates like H, CNOT, etc., or None]
        PROBLEM: [Name of algorithm e.g., Shor's, VQE, or Unknown]
        """
        
        try:
            image = Image.open(image_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
                
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to("cuda")
            
            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_new_tokens=100)
                
            output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # Simple parsing of the response
            is_circuit = "IS_CIRCUIT: Yes" in output_text
            
            # Extract problem (naive parsing)
            problem = "Unknown"
            if "PROBLEM:" in output_text:
                problem = output_text.split("PROBLEM:")[1].split("\n")[0].strip()
                
            return {
                "is_circuit": is_circuit,
                "raw_output": output_text,
                "problem": problem
            }
        except Exception as e:
            print(f"[Vision Error] {e}")
            return {"is_circuit": False, "problem": "Error"}
        
    def analyze_soft(self, image_path: str, caption: str) -> dict:
        if not os.path.exists(image_path):
            print(f"[Vision Warning] File not found: {image_path}")
            return {"is_circuit": False, "score": 0.0, "problem": "File Missing"}
        
        # 1. Prompt Engineering: Force the "Yes/No" to be the FIRST token generated.
        prompt = f"""
        Caption: "{caption}"
        
        Question: Is this image a QUANTUM CIRCUIT diagram? 
        Answer YES or NO immediately, then list the gates and the algorithm name.
        
        Format your answer exactly like this:
        [Yes/No]
        Gates: [List]
        Algorithm: [Name]
        """
        
        try:
            image = Image.open(image_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
                
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            # 2. Process Inputs
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt")
            inputs = inputs.to(self.model.device)
            
            # 3. Generate with Scores
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=150,
                    return_dict_in_generate=True, # Required to access scores
                    output_scores=True            # Required to get raw logits
                )
                
            # --- CALCULATE SOFT PROBABILITY ---
            
            # outputs.scores is a tuple where each element is the logits for that generation step.
            # We want the logits for the VERY FIRST token generated (index 0).
            first_token_logits = outputs.scores[0][0] # Shape: [Vocab_Size]
            
            # Extract score (energy) for Yes and No
            yes_score = first_token_logits[self.yes_token_id].item()
            no_score = first_token_logits[self.no_token_id].item()
            
            # Calculate Probability of Yes vs (Yes + No)
            # This normalizes it so Yes + No = 1.0
            # Formula: e^Yes / (e^Yes + e^No)
            visual_score = torch.softmax(torch.tensor([yes_score, no_score]), dim=0)[0].item()
            
            # ----------------------------------

            # 4. Decode the text rest of the text
            # Calculate input length to skip the prompt in decoding
            input_len = inputs.input_ids.shape[1]
            generated_ids = outputs.sequences[:, input_len:]
            output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # Simple text parsing for the other fields
            problem = "Unknown"
            if "Algorithm:" in output_text:
                problem = output_text.split("Algorithm:")[1].split("\n")[0].strip()

            return {
                "is_circuit": visual_score > 0.8, # You can now use a threshold here!
                "score": visual_score,            # The float value (e.g. 0.982)
                "raw_text": output_text,
                "problem": problem
            }

        except Exception as e:
            print(f"[Vision Error] {e}")
            return {"is_circuit": False, "score": 0.0, "problem": "Error"}