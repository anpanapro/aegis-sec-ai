# Aegis Sec AI (`aegis-sec-ai`)

Centralized, uncensored-base **Cybersecurity, AppSec & Data Science Agent Hub** designed to be fine-tuned via QLoRA on free GPU compute (Kaggle 2×T4 / Colab T4) without wasting GPU minutes, and served as a shared API for multiple projects (e.g., **CitePulse**, internal CI/CD, and future SaaS apps).

## Base Model (Uncensored / Abliterated)
- **Default Base:** `huihui-ai/Huihui-Qwen3.5-9B-abliterated` (Apache-2.0, fits 16 GB T4 in 4-bit QLoRA with room for 4096-token context).
- **Scale-Up Option (2×T4 / L4 / A100):** `huihui-ai/Huihui-Qwen3.8-27B-abliterated`.

## Project Structure
```text
aegis-sec-ai/
├── config/
│   └── training_config.yaml     # Tuned QLoRA hyperparameters (4-bit NF4, paged_adamw_8bit)
├── data/
│   ├── cyber_audit_train.jsonl  # Curated ChatML cybersecurity, AppSec & data science dataset (60 examples)
│   └── validate_dataset.py      # CPU pre-flight validator (run BEFORE starting any GPU)
├── training/
│   ├── train_qlora.py           # Zero-waste QLoRA trainer (--dry-run supported on CPU)
│   └── kaggle_aegis_train.ipynb # Ready-to-run Kaggle / Colab notebook
├── server/
│   └── app.py                   # FastAPI Agent Hub (/v1/chat/completions, /v1/agents/audit)
├── tests/
│   └── test_aegis.py            # Automated pre-flight & API tests
├── Dockerfile                   # Cloud Run / vLLM-compatible container
├── requirements.txt             # Lightweight API server dependencies
└── requirements-train.txt       # GPU training dependencies
```

## Zero-Waste GPU Workflow
1. **Validate locally (CPU, 0 GPU cost):**
   ```bash
   python3 data/validate_dataset.py
   python3 training/train_qlora.py --dry-run
   ```
2. **Train on Kaggle (2×T4, 30h/week free) or Colab:**
   - Upload `training/kaggle_aegis_train.ipynb` + `data/cyber_audit_train.jsonl` + `config/training_config.yaml`.
   - Run all cells: the notebook loads `huihui-ai/Huihui-Qwen3.5-9B-abliterated` in 4-bit, trains the LoRA adapter, runs a 3-prompt security eval, and saves `./outputs/aegis-qwen3.5-9b-sec-lora`.
3. **Serve centrally & integrate across projects:**
   - Run `uvicorn server.app:app --host 0.0.0.0 --port 8090` (or deploy to Cloud Run).
   - Call `POST /v1/agents/audit` or `POST /v1/chat/completions` from **CitePulse** or any other app using `Authorization: Bearer <AEGIS_API_KEY>` (or GCP IAM OIDC).
