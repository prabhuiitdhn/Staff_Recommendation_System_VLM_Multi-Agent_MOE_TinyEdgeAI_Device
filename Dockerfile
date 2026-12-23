# Travel-Reco: multi-agent MoE recommender.   NOTE: written for you to build; not built in the authoring environment (no Docker there).
#   docker build -t travel-reco .                       # mock LLM + mock vision (runs anywhere)
#   docker build --build-arg WITH_ONNX=1 -t travel-reco:onnx .   # + onnxruntime/transformers for real SmolVLM + YOLOX
#   docker run -p 8000:8000 travel-reco
#   docker run -p 8000:8000 -v D:/innovation/FDE_agenticVLM/models:/models:ro \
#       -e TRAVEL_RECO_VLM_BACKEND=smolvlm_onnx -e TRAVEL_RECO_DETECTOR_BACKEND=yolox_onnx travel-reco:onnx
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_OFFLINE=1 TRAVEL_RECO_MODELS_DIR=/models
WORKDIR /app

COPY requirements.txt requirements-api.txt requirements-onnx.txt ./
RUN pip install -r requirements.txt -r requirements-api.txt
ARG WITH_ONNX=0
RUN if [ "$WITH_ONNX" = "1" ]; then pip install -r requirements-onnx.txt; fi

COPY travel_reco ./travel_reco
COPY configs ./configs
# The dataset is synthetic and deterministic (seed 42): build it into the image so the container starts instantly.
RUN python -m travel_reco.cli generate-data && python -c "from travel_reco.orchestrator import RecoPipeline; \
from travel_reco.config import load_settings; RecoPipeline.from_settings(load_settings())"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"
CMD ["python", "-m", "travel_reco.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
