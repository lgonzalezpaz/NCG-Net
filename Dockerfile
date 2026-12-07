FROM python:3.11-slim

WORKDIR /workspace/ncg-net
COPY . /workspace/ncg-net

RUN pip install --no-cache-dir \
    numpy scipy pandas matplotlib pillow pytest scikit-learn \
    torch transformers accelerate safetensors huggingface_hub \
    pynwb ipfx dandi remfile rdata python-docx streamlit

ENV NEURONAI_PATH=/workspace/NeuronAI_v3.0_offline
CMD ["bash", "-c", "pytest -q tests/test_pipeline_smoke.py && python3 src/run_ncg_net_phase1.py"]
