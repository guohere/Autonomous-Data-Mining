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
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (8-bit Anti-Plot Mode)...")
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
        Calculates probability with CONTRASTIVE prompting to reduce plots/graphs.
        """
        torch.cuda.empty_cache()
        gc.collect()
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- IMPROVED PROMPT ---
            prompt = f"""
            Analyze this image.
            Context Caption: "{caption}"

            Visual Checklist:
            1. POSITIVE SIGNS (Quantum Circuit): Horizontal wire lines, Box gates (H, X, U), Measurement Dials, Control dots (black dots on lines).
            2. NEGATIVE SIGNS (Data Plot): X/Y Axis with numbers, Tick marks, Scatter points, Continuous function curves, Bar charts, Histograms.

            Question: Is this strictly a QUANTUM CIRCUIT diagram (not a data plot)?
            Answer strictly Yes or No.
            Answer:"""
            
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
        try:
            image = Image.open(image_path).convert("RGB")
            prompt = f"""
            You are a Quantum Physics Researcher.
            CONTEXT:
            Caption: "{caption}"
            OCR Text: "{ocr_text}"
            Paper Text: "{paper_context[:1000]}"

            TASK: extract details into JSON.
            {{
                "algorithm": "Name or Unknown",
                "gates": ["Gate1", "Gate2"],
                "reasoning": "Brief explanation"
            }}
            """
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match: return json.loads(json_match.group(0))
            return {"algorithm": "Unknown", "gates": [], "raw_text": output_text}
        except Exception as e:
            return {"algorithm": "Error", "error": str(e)}