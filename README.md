# PersianGPT — Character-Level Language Model

A GPT-style autoregressive language model trained from scratch on Persian text using PyTorch.

This project explores the implementation and training of a small decoder-only Transformer, following the character-level language modeling approach demonstrated in Andrej Karpathy's *Let's build GPT* lecture.

The model learns Persian text patterns through next-character prediction, without relying on pretrained weights or an existing language model.

## Architecture

PersianGPT is a decoder-only Transformer with the following configuration:

| Component | Configuration |
|---|---|
| Parameters | 3.97M |
| Transformer blocks | 4 |
| Attention heads | 4 |
| Embedding dimension | 256 |
| Head dimension | 64 |
| Feed-forward dimension | 1,024 |
| Context length | 256 |
| Vocabulary size | 1,455 |
| Dropout | 0.1 |
| Normalization | Pre-LayerNorm |
| Activation | GELU |
| Positional encoding | Learned positional embeddings |
| Attention | Causal self-attention |

Each Transformer block consists of:
- Multi-head causal self-attention
- Residual connections
- Layer normalization
- Feed-forward network with GELU activation

The model uses learned token and positional embeddings, followed by four Transformer blocks and a final normalization layer.

## Dataset

The model was trained on a Persian text corpus containing articles stored in JSONL format.

**Dataset statistics:**

| Metric | Value |
|---|---:|
| Source shards used | 1 |
| Articles retained | 9,572 |
| Total characters | 11,999,851 |
| Training characters | 11,466,205 |
| Validation characters | 552,786 |
| Validation split | 5% |

### Preprocessing

The preprocessing pipeline includes:
- Unicode NFC normalization.
- Standardization of Arabic and Persian character variants (`ي` → `ی`, `ك` → `ک`).
- Removal of invisible formatting characters.
- Whitespace normalization.
- Document-level training/validation splitting.

The validation set is separated by document to reduce the risk of article-level data leakage.

## Tokenization

PersianGPT uses a character-level tokenizer.

Each unique character in the corpus is assigned an integer ID, creating a vocabulary of 1,455 characters.

This approach provides a simple tokenizer without requiring BPE or another subword-tokenization algorithm.

## Training

Implemented entirely in PyTorch, the training pipeline supports CUDA acceleration and automatic checkpoint management.

**Training configuration:**

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Initial learning rate | 3e-4 |
| Minimum learning rate | 3e-5 |
| Batch size | 16 |
| Maximum iterations | 30,000 |
| Learning-rate schedule | Warmup + cosine decay |
| Warmup steps | 500 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Mixed precision | FP16 |
| Evaluation interval | 500 steps |
| Checkpoint interval | 2,000 steps |

### Checkpoint Management

The training implementation includes:
- Periodic checkpoint saving.
- Best-model selection based on validation loss.
- Latest training-state preservation.
- Resuming training with model, optimizer, and gradient scaler states.
- Atomic checkpoint replacement to reduce the risk of corrupted saves.

## Text Generation

Text generation uses autoregressive sampling with temperature and top-k filtering.

Example prompt:

```text
تهران یکی از شهرهای
```

The model generates subsequent characters based on the learned character distribution and previously generated context.

Generation settings can be adjusted through temperature, top-k sampling, and maximum new tokens.

Example generations are available in `outputs/persiangpt_generated.txt`.

## Technologies

- Python
- PyTorch
- CUDA
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
Persian-character-GPT/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── tokenizer.json
│       ├── train.txt
│       └── val.txt
│
├── checkpoints/
│
├── outputs/
│   ├── persiangpt/
│   │   ├── config.json
│   │   ├── model_state_dict.pt
│   │   └── tokenizer.json
│   ├── persiangpt_generated.txt
│   └── training_log.json
│
├── PersianGPT_Training_CUDA_Resume.ipynb
├── README.md
└── .gitignore
```


## License

MIT License (if applicable).