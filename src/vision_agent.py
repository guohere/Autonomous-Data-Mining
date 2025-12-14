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

    def extract_details(self, image_path, caption, paper_context):
        """
        Extracts quantum circuit details without external OCR. 
        Relies on the VLM's ability to read gates and wires directly.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- IMPROVED PROMPT FOR GATE RECOGNITION ---
            prompt = f"""
            You are an expert Quantum Physicist. Analyze this circuit diagram image in detail.
            
            CONTEXT:
            Caption: "{caption}"
            Paper Excerpt: "{paper_context[:800]}"

            YOUR TASKS:
            1. **Identify Qubits**: Look for horizontal lines (wires). How many are there? Are they labeled (e.g., q0, q1, |0>)?
            2. **Read Gates**: Read the text inside the boxes and symbols on the lines (e.g., H, X, Y, Z, CNOT, Measure, Rx, Ry, Rz, U3).
            3. **Trace the Logic**: Describe the sequence of operations from left to right.
            
            OUTPUT FORMAT (JSON ONLY):
            {{
                "circuit_type": "Variational / Error Correction / Algorithm / Unknown",
                "qubit_labels": ["q0", "q1", ...],
                "gates_detected": [
                    {{"gate": "H", "location": "q0"}},
                    {{"gate": "CNOT", "control": "q0", "target": "q1"}}
                ],
                "description": "A brief summary of the circuit flow."
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False) # Increased tokens for detailed JSON
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # Cleaning the JSON output
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match: 
                return json.loads(json_match.group(0))
            else:
                # Fallback if model chatters instead of giving JSON
                return {
                    "circuit_type": "Unknown", 
                    "gates_detected": [], 
                    "raw_text_fallback": clean_text
                }

        except Exception as e:
            return {"error": str(e)}
        
    def extract_details(self, image_path, caption, paper_context):
        try:
            image = Image.open(image_path).convert("RGB")
            
            # Keep the prompt simple and strict
            prompt = f"""
            Analyze this quantum circuit image. 
            Caption: "{caption}"
            
            Return a strictly valid JSON object. Do not add comments. Do not wrap in markdown.
            Format:
            {{
                "circuit_type": "Algorithm Name or Unknown",
                "gates_detected": [
                    {{"gate": "H", "count": 2}},
                    {{"gate": "CNOT", "count": 1}}
                ],
                "qubit_count": 3,
                "description": "Brief summary of the logic."
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # --- ROBUST CLEANING LOGIC ---
            # 1. Remove Markdown code blocks (```json ... ```)
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            
            # 2. Find the first '{' and the last '}' to isolate JSON
            start_idx = clean_text.find("{")
            end_idx = clean_text.rfind("}")
            
            if start_idx != -1 and end_idx != -1:
                json_str = clean_text[start_idx : end_idx + 1]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # Fallback: Return raw text so you can debug later
                    return {
                        "error": "JSON Parse Failed", 
                        "raw_output": clean_text[:200] # Save snippet to see what went wrong
                    }
            else:
                return {"error": "No JSON braces found", "raw_output": clean_text[:100]}

        except Exception as e:
            return {"error": str(e)}