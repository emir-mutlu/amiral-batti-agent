FROM python:3.12-slim-bookworm

ARG USER_UID=1000
ARG USER_GID=1000

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates curl git openssh-client procps tar \
    && rm -rf /var/lib/apt/lists/*

# Dev Containers updates ownership under the home directory when it remaps UID/GID.
RUN groupadd --gid "${USER_GID}" vscode \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash vscode \
    && python -m venv /home/vscode/.venv \
    && ln -s /home/vscode/.venv "${VIRTUAL_ENV}" \
    && chown -R vscode:vscode /home/vscode/.venv

ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /workspaces
USER vscode

ARG TORCH_VERSION=2.12.1+cpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN "${VIRTUAL_ENV}/bin/python" -m pip install --no-cache-dir \
    --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}"
