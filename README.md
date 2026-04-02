# NYU DL Spring 2026 Midterm — Text-to-SVG Generation

Fine-tune a small language model to generate SVG code from natural language descriptions.

## Task

Given a text prompt (e.g., "a green tree with brown trunk"), generate valid SVG code that visually matches the description. SVGs must satisfy competition constraints: 256×256 canvas, ≤8000 characters, ≤256 path elements.

## Method

- **Model:** Qwen2.5-Coder-1.5B-Instruct (1.5B parameters)
- **Fine-tuning:** QLoRA (4-bit NF4 quantization + LoRA adapters)
- **Framework:** Unsloth (training), HuggingFace Transformers (inference)
- **Data:** Competition-provided train.csv (50,000 prompt-SVG pairs)

## Repository Structure

```
├── train.ipynb              # Training notebook (run on Google Colab with GPU)
├── inference.ipynb          # Inference notebook (run after restarting runtime)
├── requirements.txt         # Python dependencies
└── README.md
```

## How to Reproduce

### Prerequisites
- Google Colab Pro (GPU required: T4/L4/A100)
- Competition data (`train.csv`, `test.csv`) in Google Drive at `MyDrive/kaggle-svg/`

### Step 1: Training
1. Open `train.ipynb` in Google Colab
2. Select GPU runtime (L4 recommended)
3. Modify `CONFIG` dict for different ablation experiments:
   - `lora_r`: LoRA rank (tested: 16, 32)
   - `learning_rate`: (tested: 2e-4)
   - `num_train_epochs`: (tested: 1)
4. Run all cells. Training takes ~2-3 hours on A100, ~3-4 hours on L4.
5. Model adapter is saved to Google Drive automatically.

### Step 2: Inference
1. **Restart runtime** (important: clears Unsloth patches)
2. Open `inference.ipynb`
3. Set `ADAPTER_NAME` to match your training experiment (e.g., `"svg-lora-r32_lr0.0002_ep1"`)
4. Run all cells. Inference takes ~4-5 hours on T4.
5. Download `submission.csv` and upload to Kaggle.

## Ablation Experiments

### Training Ablations

| Experiment | lora_r | lora_alpha | lr   | epochs | Kaggle Score |
|------------|--------|------------|------|--------|--------------|
| Baseline   | 16     | 16         | 2e-4 | 1      | 12.70811     |
| Ablation 1 | 32     | 16         | 2e-4 | 1      | 16.36549     |

Increasing LoRA rank from 16 to 32 produced the largest performance gain in the entire workflow, suggesting that model representational capacity was the key bottleneck after basic inference stability was achieved.

### Inference Ablations (fixed model: lora_r=32)

| Experiment | Decoding | max_new_tokens | Retry | Validation | Kaggle Score |
|------------|----------|----------------|-------|------------|--------------|
| Baseline inference | greedy | 256 | none | basic | 12.70811 |
| Stricter validation | greedy | 256 | none | strict | 10.70 |
| Sampling + retry | sampling (temp 0.5–1.0) | 1024–2048 | 5x | strict | 10.90 |
| **Final (best)** | **greedy** | **~512** | **none** | **moderate** | **16.36549** |

Key findings from inference ablations:
- **Stricter validation hurt performance** — overly strict filtering rejected imperfect but scoreable SVGs, increasing fallback usage
- **Sampling-based decoding was harmful** — SVG is a structured format; randomness introduced syntax errors and reduced consistency
- **Longer generation did not help** — max_new_tokens > 512 produced noisy, malformed outputs
- **Greedy decoding + moderate validation** was the most stable and effective combination

## Key Design Decisions

- **Qwen2.5-Coder** chosen over generic Qwen2.5 because SVG is structured code
- **QLoRA** enables fine-tuning on consumer GPUs (trains <1.2% of parameters)
- **Unsloth** used for ~2x training speedup; native HuggingFace used for inference due to compatibility issues
- **SVG repair logic** in inference handles truncated outputs by closing incomplete tags
- **Greedy decoding** (`do_sample=False`) produces more consistent SVG structure

## Model Weights

- https://drive.google.com/drive/folders/13GRwxoGUEBPBrMbgc7ATttstV_BhxmmQ?usp=sharing

## Environment

- Python 3.12
- PyTorch 2.10+
- CUDA 12.8
- See `requirements.txt` for full dependency list

## Random Seeds

All random seeds are fixed to `42` for reproducibility:
```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
```

## AI Tool Disclosure

Claude (Anthropic) was used for coding assistance, debugging, and report drafting.
