# PersianGPT — A Small GPT Trained from Scratch

A small **character-level, decoder-only Transformer** trained on Persian text using PyTorch.

This project explores the fundamentals of GPT-style language models by implementing and training a Transformer from scratch, rather than fine-tuning an existing pretrained model.

The model learns to predict the next character in a sequence and can generate Persian text based on a given prompt.

## Features

- Character-level Persian tokenizer
- Decoder-only Transformer architecture
- Causal multi-head self-attention
- Learned token and positional embeddings
- Residual connections and pre-LayerNorm
- GELU feed-forward networks
- Mixed-precision CUDA training
- Learning-rate warmup and cosine decay
- Periodic checkpoints and training resumption
- Best-validation-checkpoint selection
- Autoregressive text generation with temperature and top-k sampling

## Model Architecture

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Parameters | 3.97 million |
| Tokenization | Character-level |
| Vocabulary size | 1,455 characters |
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 256 |
| Context length | 256 characters |
| Feed-forward dimension | 1,024 |
| Dropout | 0.1 |
| Maximum training iterations | 30,000 |

## Training Data

The notebook uses Persian Wikipedia article text supplied through JSONL dataset shards.

The preprocessing pipeline:
- Applies Unicode NFC normalization.
- Standardizes common Arabic and Persian character variants.
- Removes selected invisible formatting characters.
- Preserves Persian half-spaces and punctuation.
- Filters short and excessively long documents.
- Splits documents into training and validation sets.

The notebook randomly selects up to six JSONL shards and applies a character budget rather than loading the entire dataset.

### Dataset statistics from the recorded training run

| Metric | Value |
|---|---:|
| Training characters/tokens | 11,466,205 |
| Validation characters/tokens | 552,786 |
| Vocabulary size | 1,455 |
| Best checkpoint step | 28,500 |

Since this is a character-level tokenizer, each character corresponds to one token.

## Training

The model was trained using PyTorch and CUDA mixed precision.

Key training settings:

- Batch size: 16
- Context length: 256
- Optimizer: AdamW
- Initial learning rate: 3e-4
- Minimum learning rate: 3e-5
- Warmup: 500 iterations
- Weight decay: 0.1
- Gradient clipping: 1.0
- Validation interval: 500 iterations
- Checkpoint interval: 2,000 iterations

The notebook saves:
- `best.pt`: checkpoint with the lowest validation loss.
- `latest.pt`: most recent training checkpoint.
- `step_XXXXXX.pt`: periodic training snapshots.

Checkpoints include optimizer state and other information required to resume training.

## Results

The recorded training run completed 30,000 iterations. The best validation checkpoint was recorded at step 28,500.

The project also includes:
- `outputs/training_log.json`: recorded training and validation losses.
- `outputs/persiangpt_generated.txt`: a sample of generated Persian text.

The generated text demonstrates that the model learns some Persian writing patterns and article-like structures. However, it can produce incorrect facts, incoherent passages, and repetitive text.

## Text Generation

The model generates text autoregressively, one character at a time.

Generation supports:
- Temperature sampling
- Top-k sampling
- Custom Persian prompts
- Configurable number of new characters

Example prompt:

```python
prompt = "هوش مصنوعی در سال‌های اخیر پیشرفت‌های چشمگیری داشته است."

generated_text = generate_text(
    prompt,
    max_new_tokens=700,
    temperature=0.8,
    top_k=40
)
```

## Repository Structure

```text
persian-gpt-from-scratch/
│
├── README.md
├── requirements.txt
├── .gitignore
├── PersianGPT_Training_CUDA_Resume.ipynb
│
└── outputs/
    ├── training_log.json
    └── persiangpt_generated.txt
```

## Hugging Face Model

The trained inference bundle is published separately on Hugging Face:

**[PersianGPT on Hugging Face]([https://huggingface.co/YOUR_USERNAME/YOUR_MODEL_NAME](https://huggingface.co/Benyamin-Asadi/Persian-character-GPT))**

The model repository contains the exported model weights, configuration, and character vocabulary.

## Limitations

- Small model capacity (approximately 3.97M parameters).
- Character-level tokenization is less efficient than subword tokenization.
- Limited training data compared with modern language models.
- No instruction tuning or conversational fine-tuning.
- No reliable factual reasoning or semantic understanding.
- Generated text may contain grammatical and factual errors.

This project is primarily intended for learning and experimenting with the internal mechanics of GPT-style language models.

## Acknowledgements

- Training text is derived from Persian Wikipedia. Please retain appropriate attribution and comply with the dataset's applicable license terms, including the relevant Creative Commons requirements.

## License

The code and trained model may have different licensing considerations. Check the original dataset's license and attribution requirements before selecting a license for the repository or model weights.
