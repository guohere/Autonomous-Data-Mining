import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import os
import re
import config  # Importing your config file

class VisionAgent:
    def __init__(self):
        # Use the model path from your config
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (Low VRAM Mode)...")
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        try:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                quantization_config=quantization_config,
                device_map="auto",
                attn_implementation="eager" 
            )
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=1280*28*28
            )
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def analyze_circuit(self, image_path: str, caption: str) -> dict:
        if not os.path.exists(image_path):
            return {"is_circuit": False, "error": "File Missing"}
        
        # Optimized Prompt for the 2B Model
        prompt = f"""
        Analyze this scientific figure. 
        Context Caption: "{caption}"

        Task 1: Is this a Quantum Circuit diagram? (Answer YES/NO).
        - Must have horizontal qubit lines and gate symbols.
        - Graphs, plots, and equipment photos are NO.

        Task 2: If YES, list all quantum gate symbols visible.
        - Examples: H, X, Z, CNOT, Measure, RX, RZ, Toffoli.
        - Ignore generic text like labels (q0, q1).

        Task 3: Identify the Algorithm or Protocol.
        - E.g., VQE, QAOA, Teleportation, Error Correction.

        Output strictly in JSON format:
        {{
            "is_circuit": true,
            "confidence": 0.9,
            "gates": ["H", "CNOT"],
            "algorithm": "Name"
        }}
        """
        
        try:
            image = Image.open(image_path).convert("RGB")
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            # --- CRITICAL FIXES FOR 2B MODEL ---
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=256,
                    
                    # 1. Enable sampling so 'temperature' doesn't throw a warning
                    do_sample=True,      
                    temperature=0.1,     # Keep it factual
                    top_p=0.9,
                    
                    # 2. Force output to be a dictionary so we can find 'sequences'
                    return_dict_in_generate=True,
                    output_scores=False
                )
            
            # 3. Robust Sequence Extraction (Fixes 'Tensor object has no attribute sequences')
            if hasattr(outputs, 'sequences'):
                generated_ids = outputs.sequences
            else:
                generated_ids = outputs
            
            # Trim input tokens
            input_len = inputs.input_ids.shape[1]
            generated_ids = generated_ids[:, input_len:]
            
            output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # 4. Parse JSON Cleanly
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            
            # Regex fallback to find the JSON block
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            if json_match:
                clean_text = json_match.group(0)

            try:
                data = json.loads(clean_text)
                data["raw_text"] = output_text # Keep for debug
                return data
            except json.JSONDecodeError:
                # Fallback if model is chatty
                is_circuit = "yes" in output_text.lower()[:50] and "plot" not in output_text.lower()
                return {
                    "is_circuit": is_circuit,
                    "gates": [],
                    "algorithm": "Parse Error",
                    "raw_text": output_text
                }

        except Exception as e:
            # Handle OOM gracefully
            if "CUDA out of memory" in str(e):
                print(f"[Vision Error] OOM! Skipping image.")
                torch.cuda.empty_cache()
            else:
                print(f"[Vision Error] {e}")
            
            return {"is_circuit": False, "error": str(e)}