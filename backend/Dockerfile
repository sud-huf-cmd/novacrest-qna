FROM python:3.13.15-slim

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir --upgrade pip

# Bypass SSL verification issues using --trusted-host parameters
RUN pip install --no-cache-dir --timeout 100 --retries 10 \
    --trusted-host download.pytorch.org \
    --trusted-host pypi.org \
    --trusted-host files.pythonhosted.org \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --timeout 100 --retries 10 \
    --trusted-host pypi.org \
    --trusted-host files.pythonhosted.org \
    -r requirements.txt

ENV HF_HOME=/app/huggingface

# Download the model at build time
RUN python -c "\
from langchain_huggingface import HuggingFaceEmbeddings; \
HuggingFaceEmbeddings( \
    model_name='BAAI/bge-base-en-v1.5', \
    model_kwargs={'device': 'cpu'}, \
    encode_kwargs={'normalize_embeddings': True} \
)"

# Force offline mode at runtime so it uses the cached model
ENV TRANSFORMERS_OFFLINE=1

ENV HF_HUB_OFFLINE=1
ENV PIP_TRUSTED_HOST="pypi.org files.pythonhosted.org download.pytorch.org pypi.python.org"

CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:7860", "app:rag_api"]
