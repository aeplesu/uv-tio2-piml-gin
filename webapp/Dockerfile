FROM mambaorg/micromamba:1.5.10

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libcairo2 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

USER $MAMBA_USER
WORKDIR /app

# Install Python 3.11 + live GFN2-xTB + RDKit + Cairo cleanly via conda-forge
# Pin numpy<2.2 to guarantee full binary compatibility with PyTorch 2.4.1 and RDKit
RUN micromamba install -y -n base -c conda-forge \
    python=3.11 \
    "numpy>=1.26,<2.2" \
    xtb \
    rdkit \
    pycairo \
    matplotlib \
    pandas \
    scipy \
    && micromamba clean --all --yes

ARG MAMBA_DOCKERFILE_ACTIVATE=1

# Install CPU PyTorch + PyTorch Geometric + Gradio
COPY --chown=$MAMBA_USER:$MAMBA_USER requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=$MAMBA_USER:$MAMBA_USER . /app

# Ensure conda binaries (xtb, python) and writable temp paths work under HF Spaces UID
ENV PATH="/opt/conda/bin:$PATH"
ENV HOME="/tmp"
ENV MPLCONFIGDIR="/tmp/matplotlib"
ENV GRADIO_TEMP_DIR="/tmp/gradio"
ENV XDG_CACHE_HOME="/tmp/.cache"
ENV OMP_NUM_THREADS="2"
ENV MKL_NUM_THREADS="2"
ENV OMP_STACKSIZE="512M"
ENV GRADIO_SERVER_NAME="0.0.0.0"
ENV GRADIO_SERVER_PORT="7860"
ENV PORT="7860"

EXPOSE 7860

CMD ["python", "app.py"]
