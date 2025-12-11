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
            
            input_len = inputs.input_ids.shape[1]
        
            # Only decode the NEW tokens (the answer)
            generated_ids_trimmed = generated_ids[:, input_len:]
            
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0]

            # --- PARSE THE OUTPUT (Simple Heuristic) ---
            # You can make this more robust with Regex later
            response_lower = output_text.lower().strip()
        
            # Check 1: Did it start with "yes"? (High Confidence)
            if response_lower.startswith("yes"):
                score = 0.95
            # Check 2: Did it mention key components? (Medium Confidence)
            elif "qubit" in response_lower and "gate" in response_lower:
                score = 0.8
            # Check 3: Did it say "no"? (Low Confidence)
            elif response_lower.startswith("no"):
                score = 0.05
            # Fallback: Unsure/Messy output
            else:
                score = 0.1

            return {
                "is_circuit": score > 0.5,
                "visual_score": score,
                "analysis": output_text
            }

        except Exception as e:
            print(f"[Vision Error] {e}")
            return {"is_circuit": False, "analysis": "Error", "visual_score": 0.0}