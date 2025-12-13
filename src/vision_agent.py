import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import json
import os
import re
import config

class VisionAgent:
    def __init__(self):
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (Stable Greedy Mode)...")
        
        try:
            # Check if GPU supports bfloat16 (Ampere or newer). 
            # If yes, it's much more stable than float16. If not, fallback to float16.
            # Using "auto" lets valid hardware pick the best type.
            dtype = torch.float16 
            if torch.cuda.is_bf16_supported():
                print("[Vision] BF16 supported. Using bfloat16 for stability.")
                dtype = torch.bfloat16

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL_PATH,
                torch_dtype=dtype, 
                device_map="auto",
                attn_implementation="eager"
            )
            
            self.processor = AutoProcessor.from_pretrained(
                config.VISION_MODEL_PATH, 
                min_pixels=256*28*28, 
                max_pixels=1024*28*28 
            )
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def analyze_circuit(self, image_path: str, caption: str) -> dict:
        if not os.path.exists(image_path):
            return {"is_circuit": False, "error": "File Missing"}
        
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
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=256,
                    
                    # --- CRITICAL FIX: GREEDY SEARCH ---
                    do_sample=False,  # <--- DISALES RANDOMNESS. PREVENTS 'NaN' CRASHES.
                    # temperature=0.1, # Removed (Not used when do_sample=False)
                    # top_p=0.9,       # Removed (Not used when do_sample=False)
                    
                    return_dict_in_generate=True,
                    output_scores=False
                )
            
            # Extract Text
            if hasattr(outputs, 'sequences'):
                generated_ids = outputs.sequences
            else:
                generated_ids = outputs
            
            input_len = inputs.input_ids.shape[1]
            generated_ids = generated_ids[:, input_len:]
            output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # Parse JSON
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            if json_match:
                clean_text = json_match.group(0)

            try:
                data = json.loads(clean_text)
                data["raw_text"] = output_text 
                return data
            except json.JSONDecodeError:
                # Fallback
                is_circuit = "yes" in output_text.lower()[:50] and "plot" not in output_text.lower()
                return {
                    "is_circuit": is_circuit,
                    "gates": [],
                    "algorithm": "Parse Error",
                    "raw_text": output_text
                }

        except Exception as e:
            if "CUDA out of memory" in str(e):
                print(f"[Vision Error] OOM! Skipping image.")
                torch.cuda.empty_cache()
            else:
                print(f"[Vision Error] {e}")
            
            return {"is_circuit": False, "error": str(e)}