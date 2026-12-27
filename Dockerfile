FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
COPY . .
RUN uv sync --locked
CMD ["sh", "-c", "uv run --locked pytest -q && uv run --locked qml-preflight check examples/ising_30.qasm --observable Z14*Z15"]
