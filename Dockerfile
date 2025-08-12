FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y \
    wget curl git build-essential gcc g++ \
    python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

RUN curl -fsSL https://ollama.com/install.sh | sh

COPY requirements.txt .
RUN pip install uv

COPY . .

EXPOSE 11434

