# Fine-Tuning Flan-T5 on FairytaleQA

This repository contains the complete training pipeline, evaluation results, and inference code for fine-tuning **`google/flan-t5-small`** on the **`GEM/FairytaleQA`** narrative comprehension dataset.

---

## 1. Approach & Model Selection

- **Base Model:** `google/flan-t5-small` (80M parameters, encoder-decoder architecture)
- **Dataset:** [`GEM/FairytaleQA`](https://huggingface.co) — 10,580 explicit and implicit question-answer pairs across 278 fairytale stories (8,548 train / 1,025 validation / 1,007 test).
- **Why Encoder-Decoder (`Flan-T5`)?** FairytaleQA tests 7 narrative comprehension skills (*character, setting, action, feeling, causal relationship, outcome resolution,* and *prediction*), including implicit questions where the answer is not a direct span in the text. A sequence-to-sequence model handles both extractive and abstractive answer generation naturally.
- **Input Formatting:** `question: <question> context: <story_section>`

---

## 2. Training Details & Hyperparameters

- **Max Input Length:** `384` tokens
- **Max Target Length:** `64` tokens
- **Optimizer & Learning Rate:** AdamW, `1e-4` with weight decay `0.01`
- **Batch Size:** `16` (train) / `32` (eval)
- **Epochs:** `3` (1,605 total optimization steps on NVIDIA T4 GPU)
- **Model Selection Criterion:** Best checkpoint selected via validation `ROUGE-L`

### Training & Validation Progression

| Epoch | Training Loss | Validation Loss | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.8904 | 0.7246 | 46.92 | 34.54 | 46.36 |
| **2** | 0.8626 | 0.7095 | 49.37 | 36.71 | 48.83 |
| **3** | 0.7871 | 0.7111 | 49.70 | 37.48 | **49.11** |

---

## 3. Final Evaluation Results (Test Split)

Evaluated on the held-out test set (`1,007` QA pairs):

| Metric | Score |
| :--- | :---: |
| **Test Loss** | `0.6990` |
| **ROUGE-1** | **51.43** |
| **ROUGE-2** | **37.51** |
| **ROUGE-L** | **50.92** |
| **ROUGE-Lsum** | **50.91** |

---

## 4. Sample Test Predictions

**Story:** `the-wee-bannock`

1. **Q:** *where did the old man and his wife live ?*
   - **Ground Truth:** `in a dear little cottage by the side of a burn .`
   - **Prediction:** `in a dear little cottage by the side of a burn .`

2. **Q:** *who were a very canty and contented couple ?*
   - **Ground Truth:** `an old man and his wife .`
   - **Prediction:** `an old man and his wife .`

3. **Q:** *what animals did the couple own ?*
   - **Ground Truth:** `two sleek cows , five hens and a cock , an old cat , and two kittens .`
   - **Prediction:** `two sleek cows , five hens and a cock , an old cat , and two kittens .`

---

## 5. How to Run

### Install Dependencies
```bash
pip install transformers datasets evaluate rouge_score accelerate torch
```

### Run Training & Inference
Execute the Jupyter Notebook (`fairytaleqa_finetuning.ipynb`) or Python script (`train_fairytaleqa.py`) in this repository.
