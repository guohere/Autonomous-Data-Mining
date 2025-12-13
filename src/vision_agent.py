import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import os

class VisionAgent:
    def __init__(self):
        print("[Vision] Loading Qwen2-VL (4-bit Safe Mode)...")
        
        # 1. Quantization Config
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        try:
            # 2. Load Model (Force 'eager' to prevent silent 4-bit failures)
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2-VL-7B-Instruct",
                quantization_config=quantization_config,
                device_map="auto",
                attn_implementation="eager" 
            )
            self.processor = AutoProcessor.from_pretrained(
                "Qwen/Qwen2-VL-7B-Instruct", 
                min_pixels=256*28*28, 
                max_pixels=1280*28*28
            )
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def analyze_circuit(self, image_path: str, caption: str) -> dict:
        """
        Returns structured JSON: {is_circuit, gates, algorithm}
        """
        if not os.path.exists(image_path):
            return {"is_circuit": False, "error": "File Missing"}
        
        # 3. The New "All-in-One" Prompt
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

        Output strictly in JSON format like this:
        {{
            "is_circuit": true,
            "confidence": 0.95,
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
                    max_new_tokens=200, 
                    min_new_tokens=1, # Force output
                    do_sample=False
                )
            
            # Decode
            input_len = inputs.input_ids.shape[1]
            output_text = self.processor.batch_decode(outputs.sequences[:, input_len:], skip_special_tokens=True)[0]
            
            # Parse JSON
            # Clean markdown wrappers (```json ... ```)
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            try:
                data = json.loads(clean_text)
                data["raw_text"] = output_text # Keep raw text for debug log
                return data
            except json.JSONDecodeError:
                # Fallback if model chats instead of giving JSON
                return {
                    "is_circuit": "circuit" in output_text.lower() and "plot" not in output_text.lower(),
                    "raw_text": output_text,
                    "gates": [],
                    "algorithm": "Parse Error"
                }

        except Exception as e:
            print(f"[Vision Error] {e}")
            return {"is_circuit": False, "error": str(e)}