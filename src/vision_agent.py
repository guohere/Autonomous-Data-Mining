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
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (8-bit Mode)...")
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
            # Token IDs for fast classification (Yes/No)
            self.yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
            self.no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def get_classification_score(self, image_path, caption):
        """
        Fast binary classification to filter out obvious non-circuits (Plots, Graphs).
        Returns a probability score (0.0 to 1.0).
        """
        torch.cuda.empty_cache()
        gc.collect()
        try:
            image = Image.open(image_path).convert("RGB")
            
            prompt = f"""
            Analyze this image.
            Context Caption: "{caption}"

            Visual Checklist:
            1. POSITIVE SIGNS (Quantum Circuit): Horizontal wire lines, Box gates (H, X, U), Measurement Dials, Control dots.
            2. NEGATIVE SIGNS (Data Plot): X/Y Axis, Scatter points, Curves, Bar charts.

            Question: Is this strictly a QUANTUM CIRCUIT diagram? Answer strictly Yes or No.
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
        Deep extraction with Visual Dictionary and Logical Validation.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- HYBRID PROMPT: VISUAL DICTIONARY + OCR STRATEGY ---
            prompt = f"""
            You are an expert Quantum Physicist. Analyze this image to determine if it is a valid Quantum Circuit Diagram.
            
            CONTEXT:
            Caption: "{caption}"
            Paper Excerpt: "{paper_context[:800]}"

            --- VISUAL DICTIONARY ---
            1. **Quantum Circuit**: Must have parallel horizontal lines (wires) representing qubits. 
               - Wires: Distinct, parallel horizontal lines. Labels on left (e.g., $|0\rangle$, $q_0$).
               - Flow: Time flows left to right.
            2. **Quantum Gates**: 
               - **Single-Qubit**: Boxes on wires. **STRATEGY: READ THE TEXT INSIDE THE BOX.** (e.g., H, X, Z, Ry, U3, Vf, A).
               - **Multi-Qubit**: Vertical lines connecting wires with dots ($\bullet$) or crossed circles ($\oplus$).
               - **Measurement**: Meter icons or boxes labeled 'M'.
            
            --- TASK ---
            STEP 1: **Verification (Crucial)**
            - Does this image contain **Axis Ticks**, **Scatter Points**, **Bar Charts**, or **Function Curves**? 
              -> If YES, it is a PLOT. Return "is_circuit": false.
            - Does this image contain **Horizontal Wires** with **Gate Boxes**?
              -> If YES, it is a CIRCUIT. Return "is_circuit": true.

            STEP 2: **Extraction (Only if Circuit)**
            - **Algorithm**: Look at the Caption. Does it name a specific algorithm (e.g., "Grover", "VQE")? If not, return "Unknown".
            - **Gates**: Read the exact text labels inside every box or symbol you see. Do not guess. If a box says "Vf", output "Vf".
            
            --- OUTPUT FORMAT (Strict JSON) ---
            {{
                "is_circuit": true,
                "qubit_count": 3,
                "algorithm": "Unknown", 
                "gates_detected": [
                    {{"gate": "READ_TEXT_FROM_BOX_1"}},
                    {{"gate": "READ_TEXT_FROM_BOX_2"}},
                    {{"gate": "if more..."}}
                ],
                "description": "Brief summary of the circuit."
            }}
            
            OR (If Invalid):
            {{
                "is_circuit": false,
                "reasoning": "This is a performance plot with X/Y axes."
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                # Increased tokens to allow for detailed JSON
                outputs = self.model.generate(**inputs, max_new_tokens=350, do_sample=False)
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # --- PARSING FIX: ISOLATE RESPONSE FROM PROMPT ---
            # This prevents the regex from grabbing the example JSON in the prompt
            if "assistant" in output_text:
                response_text = output_text.split("assistant")[-1]
            else:
                response_text = output_text
                
            clean_text = response_text.replace("```json", "").replace("```", "").strip()
            
            # Regex to find JSON object
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match:
                return json.loads(json_match.group(0))
            else:
                # Fallback: Model refused to output JSON or output plain text
                return {
                    "is_circuit": False, 
                    "reasoning": "Model output invalid JSON", 
                    "raw": clean_text[:200]
                }

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}