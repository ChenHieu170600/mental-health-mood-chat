# Mental Llama Demo

Overview
- **Project**: Lightweight demo showing a QLoRA-finetuned `Qwen3-1.7B` model used to predict a mental-health "condition" and a `severity_score` from short Vietnamese/English text, and (in the full app) provide chat functionality.
- **Purpose**: Technical demo — not medical advice. Use for research/development and evaluation only.

Project structure (important files)
- `demo.py`: Streamlit app for mood/mood-prediction only (quick mode).
- `app.py`: Full Streamlit chat app that includes chat + mood prediction.
- `README.md`: This file.

Severity scale
- The model is asked to return `severity_score` on a 0–5 integer scale (0 = none, 5 = very severe).

Requirements
- Python 3.8+ recommended

Core Python packages used by the project (recommended versions)

- `torch>=2.1.0`  # choose a build that matches your CUDA version (or CPU-only wheel)
- `transformers>=4.35.0`
- `peft>=0.4.0`
- `streamlit>=1.26.0`
- `requests>=2.31.0`
- `python-dotenv>=1.0.0`  # used by `chat.py` to load OPENROUTER_API_KEY

Install dependencies (recommended)

If you want to install everything from the repository, use the included `requirements.txt`:

```powershell
pip install -r requirements.txt
```

Notes on `torch` / GPU

- If you have a CUDA-capable GPU, install a `torch` wheel that matches your CUDA version (for example `pip install torch --index-url https://download.pytorch.org/whl/cu121`), otherwise install the CPU-only wheel.
- The model weights and adapter are large; ensure sufficient disk space and (if using GPU) GPU memory.

If you prefer to install packages manually:

```powershell
pip install torch transformers peft streamlit requests python-dotenv
```

How to run

1) Mood prediction only (quick): run the `demo.py` Streamlit file

```powershell
streamlit run demo.py
```

This launches a simple UI where you can:
- Paste or type a short text describing mood/state
- Use the provided sample cases (click a button to fill the input)
- Click `Analyze` to get a JSON prediction (`condition` + `severity_score` 0–5)

2) Full chat + mood prediction: run the `app.py` Streamlit file

```powershell
streamlit run app.py
```

This runs the full chat experience (conversation UI) with the mood-prediction step integrated.

-Note:
- The generation length is controlled in code via a `max_new_tokens` parameter inside `predict()` (default 128). If you want to change output length, edit that argument in `demo.py`/`app.py`.
- The app uses deterministic generation (no sampling) by default; you can enable stochastic generation by modifying the generation call in `predict()` (if desired).

Environment variables & OpenRouter API key

- The chat app (`app.py`) uses OpenRouter for the chat completions. You must provide an API key via an environment variable named `OPENROUTER_API_KEY`.
- Create a file named `.env` in the project root (this file is already included in `.gitignore`) with the following content:

```text
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

- How to get an OpenRouter API key: sign up at https://openrouter.ai, create an API key in your account dashboard, and paste it into the `.env` file above.

- The project uses `python-dotenv` (or `dotenv`) in `chat.py` to load `.env` automatically during runtime.

Disclaimer
- This demo is for technical evaluation only and does not provide medical, clinical, or emergency advice. If you or someone else is in crisis, please contact professional or emergency services.
