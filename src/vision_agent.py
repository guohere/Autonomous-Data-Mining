import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import config
import os

class VisionAgent:
    def __init__(self):
        print("[Vision] Loading Qwen2-VL (8-bit)...")
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_4bit_compute_dtype=torch.float16
        )
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            config.VISION_MODEL_PATH,
            quantization_config=quantization_config,
            device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(config.VISION_MODEL_PATH, min_pixels=256*28*28, max_pixels=1280*28*28)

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