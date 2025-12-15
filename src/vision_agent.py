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
        print(f"[Vision] Loading {config.VISION_MODEL_PATH} (4-bit Mode)...")
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int4_enable_fp32_cpu_offload=True,
                bnb_4bit_compute_dtype=torch.float16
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
        Fast binary classification to filter out obvious non-circuits.
        Includes NaN/Inf safeguards.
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
            
            # --- SAFEGUARD BLOCK ---
            # 1. Extract raw logits
            yes_logit = outputs.scores[0][0][self.yes_token_id]
            no_logit = outputs.scores[0][0][self.no_token_id]

            # 2. Check for NaN or Infinity in raw outputs before math
            if torch.isnan(yes_logit) or torch.isnan(no_logit) or \
               torch.isinf(yes_logit) or torch.isinf(no_logit):
                print(f"[Vision Warning] Model output NaN/Inf for {os.path.basename(image_path)}")
                return 0.0 # Default to reject if model is broken

            # 3. Calculate softmax safely
            probs = torch.softmax(torch.tensor([yes_logit.item(), no_logit.item()]), dim=0)
            score = probs[0].item()

            # 4. Final NaN check on the result
            if str(score).lower() == 'nan': 
                return 0.0
                
            return score
            
        except Exception as e:
            print(f"[Vision Error] Score failed: {e}")
            return 0.0

    def extract_details(self, image_path, caption, paper_context):
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- 7B OPTIMIZED PROMPT ---
            # 7B models are good at "Chain of Thought". We ask it to "think" first.
            prompt = f"""
            Analyze this image from a Quantum Physics paper.
            
            Context: "{caption}"
            Paper Excerpt: "{paper_context[:800]}"

            --- VISUAL DICTIONARY ---
            1. **Quantum Circuit**: Must have parallel horizontal lines (wires) representing qubits. 
               - Wires: Distinct, parallel horizontal lines. Labels on left (e.g., $|0\rangle$, $q_0$).
               - Flow: Time flows left to right.
            2. **Quantum Gates**: 
               - **Single-Qubit**: Boxes on wires. **STRATEGY: READ THE TEXT INSIDE THE BOX.** (e.g., H, X, Z, Ry, U3, Vf, A).
               - **Multi-Qubit**: Vertical lines connecting wires with dots ($\bullet$) or crossed circles ($\oplus$).
               - **Measurement**: Meter icons or boxes labeled 'M'.

            --- TASK 1: REASONING ---
            First, describe what you see.
            - Do you see X/Y axes with numerical ticks? (If yes, it is a Plot).
            - Do you see parallel horizontal lines with boxes on them? (If yes, it is a Circuit).
            
            --- TASK 2: EXTRACTION ---
            If it is a CIRCUIT:
            1. **Algorithm**: Is a specific algorithm named in the caption (e.g., Grover, VQE)? If not, use "Unknown".
            2. **Gates**: Read the text inside the boxes explicitly. List them exactly as they appear.
            
            --- OUTPUT FORMAT (JSON ONLY) ---
            Return a valid JSON object. Do not output markdown code blocks.
            
            Example of Valid Output:
            {{
                "is_circuit": true,
                "reasoning": "I see horizontal qubit lines and H gates. No axes found.",
                "qubit_count": 3,
                "gates": ["H", "CNOT", "Rz"]
                "algorithm_name": "Unknown",
            }}
            
            Example of Invalid Output:
            {{
                "is_circuit": false,
                "reasoning": "This image contains a coordinate system with data points.",
                "gates": []
            }}
            """
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                # 7B needs a bit more room to think
                outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # --- PARSING ---
            if "assistant" in output_text:
                response_text = output_text.split("assistant")[-1]
            else:
                response_text = output_text
                
            clean_text = response_text.replace("```json", "").replace("```", "").strip()
            
            # Robust Regex
            import re
            json_match = re.search(r"\{.*\}", clean_text, re.DOTALL)
            
            if json_match:
                return json.loads(json_match.group(0))
            else:
                return {"is_circuit": False, "reasoning": "Model output invalid JSON", "raw": clean_text}

        except Exception as e:
            return {"is_circuit": False, "error": str(e)}