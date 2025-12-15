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
            # Token IDs for fast classification
            self.yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
            self.no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
        except Exception as e:
            print(f"[Vision Critical Error] {e}")
            raise e

    def get_classification_score(self, image_path, caption):
        """
        Fast binary classification to filter out obvious non-circuits (Plots, Graphs).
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
        Deep extraction with a LOGICAL CHECK.
        The model can reject the image if it realizes it's not a circuit, even if classification passed.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            
            # --- IMPROVED PROMPT WITH "ESCAPE HATCH" ---
            prompt = f"""
            You are an expert Quantum Physicist. Analyze this image to determine if it is a valid Quantum Circuit Diagram.
            
            CONTEXT:
            Caption: "{caption}"
            Paper Excerpt: "{paper_context[:800]}"

            --- VISUAL DICTIONARY ---
            1. **Quantum Circuit**: Must have parallel horizontal lines (wires) representing qubits. 
                - Wires: Distinct, parallel horizontal lines.Labels: Often text on the far left (e.g., $|0\rangle$, $q_0$, $q_1$).
                - Structure: A "grid-like" appearance where objects (gates) are aligned sequentially on the lines.
                - Flow: Time flows left to right; the right side often ends with measurement blocks.

            2. **Quantum Gates**: 
               - **Single-Qubit**: Boxes on wires labeled [H, X, Y, Z, S, T, Rx, Ry, Rz, U].
               - **Multi-Qubit**: Vertical lines connecting wires. Look for Control Dots (black circles) and Targets (circled plus '⊕' for CNOT).
               - **Measurement**: Box with a 'meter' arc/dial icon or labeled 'M'.
            
            --- TASK ---
            STEP 1: **Verification (Crucial)**
            Does this image contain **Axis Ticks**, **Scatter Points**, **Bar Charts**, or **Function Curves**? 
            -> If YES, it is a PLOT. Return "is_circuit": false.
            Does this image contain **Horizontal Wires** with **Gate Boxes**?
            -> If YES, it is a CIRCUIT. Return "is_circuit": true.

            STEP 2: **Extraction (Only if Circuit)**
            - Count the horizontal wires (qubits).
            - List every gate found. Read the text inside the boxes.
            
            --- OUTPUT FORMAT (Strict JSON) ---
            {{
                "is_circuit": true,
                "qubit_count": 3,
                "qubit_labels": ["q0", "q1", "q2"],
                "gates_detected": [
                    {{"gate": "H", "location": "q0"}},
                    {{"gate": "CNOT", "control": "q0", "target": "q1"}},
                    {{"gate": "Rz", "location": "q2", "param": "theta"}}
                ],
                "description": "State preparation circuit using Hadamard and CNOTs."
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
                outputs = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
            
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # --- ROBUST PARSING LOGIC ---
            # 1. Strip Markdown
            clean_text = output_text.replace("```json", "").replace("```", "").strip()
            
            # 2. Find JSON content
            start = clean_text.find("{")
            end = clean_text.rfind("}")
            
            if start != -1 and end != -1:
                json_str = clean_text[start : end + 1]
                try:
                    data = json.loads(json_str)
                    return data
                except json.JSONDecodeError:
                    return {"is_circuit": False, "error": "JSON Parse Error", "raw": output_text}
            else:
                return {"is_circuit": False, "error": "No JSON found", "raw": output_text}

        except Exception as e:
            return {"error": str(e)}