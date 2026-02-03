# 📊 QuantumCircuit-VLM: Automated Image-to-Text Pipeline

A robust, hardware-optimized pipeline for extracting and labeling quantum circuit schematics from scientific literature. Developed for the Natural Language Processing course (Winter 2025) at OTH Amberg-Weiden.

## 🚀 Overview

Generic Vision-Language Models (VLMs) often struggle with specialized schematic domains. This project implements an end-to-end **Agentic Pipeline** that mines arXiv for quantum computing papers, isolates circuit diagrams using computer vision, and utilizes a quantized **Qwen2-VL-7B** model to generate semantic metadata.

### **Key Technical Highlights:**

* **Hardware-Optimized:** Designed to run on consumer-grade GPUs (RTX 2080, 8GB VRAM) using **4-bit NF4 Quantization**.
* **Hybrid Extraction:** Combines **PDFium** for high-res rendering and **PyMuPDF** for high-speed text layer parsing.
* **Layout-Invariant Detection:** Utilizes **YOLOv8** (fine-tuned on DocLayNet) to detect figures regardless of academic layout (single vs. double column).
* **Expert-in-the-Loop Filtering:** Implements a "Poison Pill" prompt strategy to automatically reject statistical plots and graphs, ensuring 88% dataset purity.

---

## 🏗 System Architecture

The pipeline consists of four specialized stages:

1. **Ethical Downloader:** Randomized sleep-timers and session management to respect arXiv API limits.
2. **Visual Extraction Engine:** Dual-stream processing for rendering and text mining.
3. **Spatial Matcher:** A geometric heuristic algorithm to link detected figures with their corresponding captions.
4. **Vision Agent (Qwen2-VL):** Performs topological reasoning to identify quantum gates and algorithmic context.

---

## 🛠 Installation & Usage

### **Requirements**

* Python 3.10+
* CUDA-capable GPU (Min. 8GB VRAM for 4-bit inference)

### **Setup**

```bash
git https://github.com/guohere/Autonomous-Data-Mining.git
cd Autonomous-Data-Mining
pip install -r requirements.txt

```

### **Run the Pipeline**

The entire process—from downloading PDFs to generating the final JSON dataset—is encapsulated in a single entry point:

```bash
python main.py

```

---

## 📁 Dataset Schema

The pipeline outputs a validated JSON dataset. Each entry captures the visual and textual context of the circuit:

```json
{
    "arxiv_id": "2402.00118",
    "page_number": 3,
    "figure_number": 1,
    "quantum_gates": [ "H", "CNOT", "Rz", "Measurement" ],
    "quantum_problem": "VQE Algorithm",
    "descriptions": [ 
        "Fig. 1 illustrates the ansatz used for the molecule...",
    ],
    "text_position": [ [1540, 1680], [2100, 2250] ]
}

```

---

## 📈 Performance & Results

* **Throughput:** 10.43 seconds per paper.
* **Yield:** ~250 validated images from 667 papers in < 2 hours.
* **Accuracy:** 88% precision in circuit identification; 76% accuracy in dense gate extraction.

---