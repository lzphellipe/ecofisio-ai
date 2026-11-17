# ecofisio-ai: imagem única com o front compilado + a API FastAPI.
# Sem GPU: o modelo vem de um provedor hospedado (ex.: Gemini). Para servir o Qwen local,
# use uma VM GPU separada com vLLM (ver docs/deploy-azure.md) e aponte ECOFISIO_LLM_* para ela.

# ---- 1) build do front (Vite) ----
FROM node:22-bookworm-slim AS frontend
WORKDIR /app/web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build        # gera /app/web/dist (BASE relativo: mesma origem da API)

# ---- 2) backend + kernel C++ ----
FROM python:3.12-bookworm AS backend
# ferramentas para compilar o kernel (scikit-build-core + CMake) no pip install
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir ".[api]"
# front já compilado do estágio anterior
COPY --from=frontend /app/web/dist ./web/dist

# Padrões seguros; o resto (chaves, e-mail Crossref) vem como variável de ambiente no deploy.
ENV ECOFISIO_SEM_VERIFICACAO=1 \
    ECOFISIO_API_HOST=0.0.0.0 \
    ECOFISIO_API_PORT=8080 \
    ECOFISIO_INDEX=data/processed/literature
EXPOSE 8080
CMD ["ecofisio-api"]
