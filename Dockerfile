# EU AI Act Compliance Copilot - one image for Hugging Face Spaces and local use.
#
#   docker build -t ai-act-copilot .
#   docker run -p 8501:8501 -e GROQ_API_KEY=gsk_... ai-act-copilot            # Streamlit UI
#   docker run -p 8000:8000 -e GROQ_API_KEY=gsk_... ai-act-copilot \
#       uvicorn copilot.api.app:app --host 0.0.0.0 --port 8000                  # REST API only
#
# The search index and both models are built into the image, so a container
# starts in seconds and needs no downloads at runtime.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Hugging Face Spaces run containers as user 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /app

# CPU-only PyTorch: ~2 GB smaller than the default CUDA build, and the
# embedding and reranker models are small enough for a CPU.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies and package (editable, so config.ROOT points at /app).
COPY pyproject.toml ./
COPY src ./src
RUN pip install -e ".[ml]"

COPY app ./app
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY data/raw/ai_act_en.txt ./data/raw/ai_act_en.txt

# Parse the Act, embed it, and pre-download the reranker.
RUN python scripts/build_index.py \
 && python -c "from sentence_transformers import CrossEncoder; from copilot.config import get_settings; CrossEncoder(get_settings().rerank_model)"

RUN chown -R user:user /app
USER user

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# No COPILOT_API_URL: the UI runs the agent in-process (one container).
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
