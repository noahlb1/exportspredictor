# The demo Space: the API and the Streamlit app in one container, on CPU.
# Builds the public repo at COMMIT and bakes in the artefact that commit releases.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

ARG COMMIT=bf20e9ed40e48eb61165c61d8fe801e2bc8b81ed
WORKDIR /home/user/app
RUN git init -q . \
    && git fetch -q --depth 1 https://github.com/noahlb1/exportspredictor.git "$COMMIT" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git \
    && uv sync --frozen --no-dev

ENV PATH="/home/user/app/.venv/bin:$PATH" \
    EXPORTSPREDICTOR_ARTEFACTS_DIR=/home/user/app/artefacts \
    EXPORTSPREDICTOR_API_URL=http://127.0.0.1:8000

# The released artefact (about 1.6 GB), checked against its published SHA-256.
RUN python -m exportspredictor.release fetch

COPY --chown=user start.sh /home/user/start.sh
EXPOSE 8501
CMD ["bash", "/home/user/start.sh"]
