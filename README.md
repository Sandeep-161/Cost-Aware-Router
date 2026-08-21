# Cost-Aware Multi-Model Router

A Streamlit dashboard that sends every task to Claude Haiku first, checks confidence and complexity, and escalates low-confidence work to Claude Sonnet.

The live path asks Haiku to return a structured confidence score and rationale with its answer. This is a model-reported uncertainty estimate, not a calibrated probability or token log-probability: Anthropic's Claude API does not expose native confidence scores. The dashboard labels demo estimates separately so they are never confused with live Haiku assessments.

## Run locally

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

The project includes a deterministic demo mode. To use Claude, put your key in `.env`:

```text
ANTHROPIC_API_KEY=your_key_here
```

Never commit `.env` or publish the API key.

## Publish publicly with Streamlit Community Cloud

1. Create a GitHub repository and upload this project. Do not upload `.env` or `.venv`.
2. Visit `https://share.streamlit.io` and sign in with GitHub.
3. Select the repository, branch, and `app.py` as the main file.
4. Open **Advanced settings** and add the secret:

```toml
ANTHROPIC_API_KEY = "your_key_here"
```

5. Deploy. Streamlit will install `requirements.txt` and provide a public `streamlit.app` URL.

The app remains usable in demo mode if no secret is configured. A Claude API key with available Anthropic credits is required for live Haiku and Sonnet calls.