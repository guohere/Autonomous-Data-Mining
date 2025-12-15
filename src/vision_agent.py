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
        Robust "Forced Choice" Classification.
        Forces the model to choose between 'Yes' and 'No' probabilities, 
        ignoring all other distractions (spaces, newlines, verbose explanations).
        """
        torch.cuda.empty_cache()
        gc.collect()
        try:
            image = Image.open(image_path).convert("RGB")
            
            # Shorter, punchier prompt works better for classification
            prompt = f"""
            Task: Classify this image.
            Context: {caption}
            Labels:
            - YES: Quantum Circuit (wires, gates H/X/CNOT, qubit lines)
            - NO: Data Plot (axes, scatter, curves, bars, histograms)

            Is this a Quantum Circuit? Answer YES or NO.
            Answer:""" 
            
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(self.model.device)
            
            # Run one forward pass to get the logits (raw scores) for the next token
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Get the logits for the very last token in the sequence
                next_token_logits = outputs.logits[0, -1, :]

            # --- ROBUST SCORING STRATEGY ---
            
            # 1. define the "buckets" of tokens we care about
            tokenizer = self.processor.tokenizer
            yes_tokens = ["Yes", "yes", "YES", " Yes", " yes"]
            no_tokens = ["No", "no", "NO", " No", " no"]
            
            yes_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in yes_tokens]
            no_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in no_tokens]

            # 2. Extract the max logit (strongest signal) for each group
            # We use max() because if the model predicts " yes", the score for "Yes" might be low,
            # but the score for " yes" will be high. We want the highest confidence in that group.
            max_yes_logit = max([next_token_logits[i].item() for i in yes_ids])
            max_no_logit = max([next_token_logits[i].item() for i in no_ids])

            # 3. Handle NaN/Inf in logits (numerical safety)
            import math
            if math.isnan(max_yes_logit) or math.isnan(max_no_logit):
                return 0.0

            # 4. Softmax Normalization (The "Forced Choice" Math)
            # Formula: e^yes / (e^yes + e^no)
            # This mathematically ignores all 30,000 other words in the dictionary.
            # We subtract the max value first for numerical stability (prevents overflow).
            stabilizer = max(max_yes_logit, max_no_logit)
            exp_yes = math.exp(max_yes_logit - stabilizer)
            exp_no = math.exp(max_no_logit - stabilizer)
            
            prob_yes = exp_yes / (exp_yes + exp_no)

            return prob_yes
            
        except Exception as e:
            print(f"[Vision Error] Scoring failed: {e}")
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