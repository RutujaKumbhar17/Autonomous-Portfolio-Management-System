# syntax=docker/dockerfile:1
# Reproducible build: official Python image pinned by version and digest,
# no runtime dependencies, test tools installed only from a hash-locked file.
ARG PYTHON_IMAGE=python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db

FROM ${PYTHON_IMAGE} AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/srv/apms/src
WORKDIR /srv/apms
COPY src ./src

# `docker build --target verify .` : full test suite inside the pinned image
FROM app AS verify
COPY requirements-dev.txt pyproject.toml ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-dev.txt
COPY tests ./tests
RUN python -m pytest

# default target: run the end-to-end evaluation as an unprivileged user
FROM app AS runtime
RUN groupadd --gid 10001 pm && useradd --uid 10001 --gid pm --no-create-home pm \
    && mkdir -p /srv/apms/out && chown pm:pm /srv/apms/out
USER pm
ENTRYPOINT ["python", "-m", "apms"]
CMD ["run", "--out", "/srv/apms/out"]
