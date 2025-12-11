import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
from transformers import BitsAndBytesConfig

class VisionAgent:
    def __init__(self, model_path="Qwen/Qwen2-VL-2B-Instruct", device="cuda"):
        print(f"[Vision] Loading {model_path} with 8-bit quantization...")
        
        # Define 8-bit configuration to save ~50% VRAM
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_4bit_compute_dtype=torch.float16
        )

        self.device = device # Note: With device_map="auto", we don't manually .to(device) inputs usually
        
        # Load Model with Quantization
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto"  # This automatically manages GPU memory
        )
        
        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=256*28*28, max_pixels=1280*28*28)
        print("[Vision] Model Loaded Successfully (8-bit mode).")
    def analyze_circuit(self, image_path, original_caption):
        """
        Returns a dict: { 'is_circuit': bool, 'confidence': float, 'description': str }
        """
        try:
            image = Image.open(image_path)
            
            # Hybrid Prompt: We feed the caption to the model so it knows the context!
            prompt = f"""
            Analyze this image. The caption provided is: "{original_caption}".
            
            Task 1: Is this a Quantum Circuit diagram with qubits lines and gates? (Yes/No)
            Task 2: If Yes, list the specific quantum gates (H, CNOT, X, Measurement) visible.
            Task 3: Briefly describe the algorithm or process shown.
            """
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            # Prepare inputs
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
            inputs = inputs.to(self.device)

            # Generate
            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            
            output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # --- PARSE THE OUTPUT (Simple Heuristic) ---
            # You can make this more robust with Regex later
            response_lower = output_text.lower()
            
            # Weighted Decision: If model says "Yes" explicitly or mentions "qubit/gate"
            is_circuit_visual = "yes" in response_lower[:50] or "qubit" in response_lower or "gate" in response_lower
            
            return {
                "is_circuit": is_circuit_visual,
                "analysis": output_text, # The full description of gates
                "visual_score": 0.9 if is_circuit_visual else 0.1
            }

        except Exception as e:
            print(f"[Vision Error] {e}")
            return {"is_circuit": False, "analysis": "Error", "visual_score": 0.0}