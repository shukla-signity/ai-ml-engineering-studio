# One image for the API and the worker (they share the code and its dependencies).
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
# LightGBM needs OpenMP at run time.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md alembic.ini ./
COPY alembic ./alembic
COPY src ./src
RUN pip install .
RUN useradd --create-home studio && mkdir -p /data && chown studio /data
USER studio
ENV STUDIO_STORAGE_DIR=/data
CMD ["uvicorn", "studio.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
