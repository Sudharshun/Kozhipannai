# Test rig – Domain model chatbot

Streamlit chat app that uses the fine-tuned model from **local paths only** (no Hugging Face at runtime). Use either a **merged model** (recommended) or adapter + local base.

## Run (from project root)

**Important:** Use the **project’s venv** to run the app. If you use the system Python (e.g. a global `streamlit`), you’ll get `ModuleNotFoundError: No module named 'peft'`.

**Option A – launcher script (recommended):**
```bash
cd Kozhipannai
./test_rig/run.sh
```

**Option B – venv Python explicitly:**
```bash
cd Kozhipannai
.venv/bin/python -m streamlit run test_rig/app.py
```

**Option C – activate venv then run:**
```bash
cd Kozhipannai
source .venv/bin/activate
python -m streamlit run test_rig/app.py
```

Do **not** run plain `streamlit run test_rig/app.py` unless that `streamlit` is installed in the same venv as `peft` and `transformers`.

Browser will open at http://localhost:8501.

## Options

- **Model path** (sidebar): Default is `output/domain_model`. Change if you saved the model elsewhere.
- **Max new tokens**: Upper limit for the model’s reply length.
- **Sample**: Enable sampling (temperature/top_p); disable for greedy decoding.
- **Clear chat**: Reset conversation (system prompt is kept).

## Using only local model (no Hugging Face)

1. **Recommended:** Merge the adapter into a full model once, then point the app at it:
   ```bash
   python scripts/merge_adapter.py --adapter output/domain_model --output output/domain_model_merged
   ```
   (If the base model isn’t on disk, the script will use Hugging Face once to download it for the merge.)  
   Then set **Model path** to `output/domain_model_merged`. The app will load only from that folder.

2. **Alternative:** Keep the adapter and use a local base. Put the base model in e.g. `output/base_model`, then in the app set **Model path** to `output/domain_model` and **Base model path** to `output/base_model`.

## Note

- **Mac:** The app loads the model on **CPU** (not MPS) to avoid the "Invalid buffer size: 14.96 GiB" Metal limit with 8B models. First load and inference are slower but reliable.
- First load can be slow while the 8B model loads. Later messages use the cached model.
