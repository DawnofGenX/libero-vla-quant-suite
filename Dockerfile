FROM nvidia/cuda:12.8.0-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    LIBERO_ROOT=/opt/LIBERO \
    LIBERO_CONFIG_PATH=/root/.libero

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    git \
    curl \
    ca-certificates \
    build-essential \
    cmake \
    patchelf \
    libosmesa6 \
    libosmesa6-dev \
    libgl1 \
    libegl1 \
    libgles2 \
    libglew2.2 \
    libglfw3 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Create isolated Python venv
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip wheel setuptools && \
    pip install \
    "numpy>=1.24,<2.0" \
    "pillow>=10.0" \
    "pyyaml>=6.0" \
    "scipy>=1.10" \
    "tqdm>=4.66" \
    "h5py>=3.10" \
    "imageio>=2.34" \
    "matplotlib>=3.8" \
    "gym>=0.26" \
    "easydict>=1.10" \
    "bddl==1.0.1" \
    "cloudpickle>=3.0" \
    "future>=1.0" \
    "einops>=0.7" \
    "mujoco>=3.1,<3.3" \
    "numba" \
    "termcolor" \
    "opencv-python-headless" \
    "pytest>=8.0" \
    "quant-regress==2.0.0" && \
    pip install --no-deps "robosuite==1.4.1"

# Install LIBERO (without pulling pinned old torch inside the CPU-smoke layer)
RUN git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO && \
    pip install --no-deps -e /opt/LIBERO && \
    mkdir -p /root/.libero/datasets && \
    printf "benchmark_root: /opt/LIBERO/libero/libero\nbddl_files: /opt/LIBERO/libero/libero/bddl_files\ninit_states: /opt/LIBERO/libero/libero/init_files\ndatasets: /root/.libero/datasets\nassets: /opt/LIBERO/libero/libero/assets\n" > /root/.libero/config.yaml

# Optional GPU VLA stack (build with --build-arg INSTALL_VLA_DEPS=1)
ARG INSTALL_VLA_DEPS=0
RUN if [ "$INSTALL_VLA_DEPS" = "1" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" && \
      pip install "transformers>=4.46.0" "bitsandbytes>=0.45.2" "accelerate>=1.0.0" "timm>=0.9.10" "sentencepiece>=0.2.0" "huggingface-hub>=0.25.0"; \
    fi

WORKDIR /workspace
ENV PYTHONPATH=/opt/LIBERO
RUN if [ "$INSTALL_VLA_DEPS" != "1" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0+cpu"; \
    fi
COPY pyproject.toml AGENTS.md ./
COPY src ./src
COPY tests ./tests
RUN pip install --no-deps -e .

CMD ["libero-vla-quant", "--help"]
