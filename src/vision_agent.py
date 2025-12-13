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
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (8-bit RAG Mode)...")
        
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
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
            
            self.yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
            self.no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
            
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def get_classification_score(self, image_path, caption):
        """
        PHASE 1: Pure Visual Filtering. 
        Returns probability (0.0 - 1.0) that image is a circuit.
        """
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()
        
        try:
            image = Image.open(image_path).convert("RGB")
            prompt = f"""Caption: "{caption}"\nQuestion: Is this image a QUANTUM CIRCUIT diagram?\nAnswer strictly Yes or No.\nAnswer:"""
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=1, return_dict_in_generate=True, output_scores=True, do_sample=False)
            
            yes_score = outputs.scores[0][0][self.yes_token_id].item()
            no_score = outputs.scores[0][0][self.no_token_id].item()
            probs = torch.softmax(torch.tensor([yes_score, no_score]), dim=0)
            return probs[0].item()
            
        except Exception as e:
            print(f"[Vision Error] Score failed: {e}")
            return 0.0

    def extract_details(self, image_path, caption, ocr_text, paper_context):
        """
        PHASE 2: Deep RAG Extraction.
        Combines Image + Caption + OCR Text + Paper Descriptions.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- THE SUPER PROMPT ---
            prompt = f"""
            You are a Quantum Physics Researcher. Analyze this circuit diagram using the provided context.

            CONTEXT DATA:
            1. Image Caption: "{caption}"
            2. Text visible in Image (OCR): "{ocr_text}"
            3. Excerpts from Paper: "{paper_context[:1000]}"... (truncated)

            TASK:
            1. Correct the OCR text using the visual image (e.g., if OCR says 'H0', but image shows 'H' on 'q0').
            2. List specific gates found (e.g., H, CNOT, RZ, Measure).
            3. Identify the specific Quantum Algorithm (e.g., VQE, QFT, Teleportation) based on the paper excerpts and gate structure.

            Output strictly in JSON format:
            {{
                "algorithm": "Name of Algorithm (or Unknown)",
                "gates": ["Gate1", "Gate2", "Gate3"],
                "reasoning": "One sentence explaining why."
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
            
            # Decode
            if hasattr(outputs, 'sequences'): ids = outputs.sequences
            else: ids = outputs
            output_text = self.processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            
            # Parse JSON
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match:
                try:
                    return json.loads(json_match.group(0))
                except: pass
            
            return {"algorithm": "Unknown", "gates": [], "raw_text": output_text}

        except Exception as e:
            return {"algorithm": "Error", "error": str(e)}