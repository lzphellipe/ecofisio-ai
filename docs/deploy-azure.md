# Deploy no Azure

Dois cenários. O recomendado para "econômico + sem GPU" é o **A**.

## A) App no Azure Container Apps (sem GPU, modelo hospedado)

A API + o front num endereço só, escalando a **zero** quando ocioso. O modelo vem de um provedor
hospedado (Gemini, por padrão) — nenhuma GPU envolvida.

**Pré-requisitos**
1. `az login` (e `az account set --subscription <id>` se tiver mais de uma).
2. Um **índice** em `data/processed/literature` — sem ele a API não sobe. Gere com `ecofisio-corpus`
   ou copie da VM (ele entra na imagem; `data/raw` fica de fora por `.dockerignore`).
3. Variáveis:
   ```bash
   export GEMINI_API_KEY="a-chave-nova-do-ai-studio"
   export CROSSREF_EMAIL="voce@exemplo.org"
   ```

**Subir** (constrói a imagem na nuvem — não precisa de Docker local):
```bash
bash scripts/azure_deploy.sh          # região padrão: brazilsouth
# ajustável: RG=... LOCATION=... APP=... bash scripts/azure_deploy.sh
```
No fim ele imprime a URL `https://<app>.<região>.azurecontainerapps.io`.

**Custo aproximado** (confirme na [calculadora Azure](https://azure.microsoft.com/pricing/calculator/) — varia por região/reserva):
- **Azure Container Registry** Basic: ~US$ 5/mês.
- **Container Apps** (consumo): escala a zero → **ocioso ≈ US$ 0**; há cota mensal gratuita
  (vCPU-s / GiB-s / requisições). Uso de pesquisa intermitente tende a ficar em poucos dólares.
- **Total sem GPU: ~US$ 5/mês + consumo leve.**

**Variáveis opcionais** (set via `az containerapp update --set-env-vars ...` ou `--secrets`):
`ECOFISIO_API_USERS` (login básico), `GOOGLE_OAUTH_CLIENT_ID/_SECRET` + `ECOFISIO_SESSION_SECRET`
(login Google), `GEMINI_MODEL` / `GEMINI_MODEL_PRO`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`.

## B) Servir o Qwen 4B/8B fine-tunado (opcional, com GPU)

Só se você quiser rodar o **seu** modelo treinado em vez de um provedor hospedado. É uma VM GPU
separada rodando vLLM (igual ao Brev), e a API do cenário A aponta para ela via `ECOFISIO_LLM_BASE`
/ `ECOFISIO_LLM_KEY`.

- **SKU**: `Standard_NC4as_T4_v3` (T4 16 GB) cobre 4B e 8B quantizado; `Standard_NV36ads_A10_v5`
  (A10 24 GB) para 8B fp16.
- **Custo**: a GPU é o item caro. Uma T4 fica na casa de ~US$ 0,5–1,2/h conforme região/desconto
  → **8 h/dia úteis ≈ US$ 120–280/mês; 24/7 muito mais**. Por isso: **ligar sob demanda**, não
  deixar de pé. (Regra do CLAUDE.md: estimar GPU×horas×custo e confirmar antes.)
- **Alternativa barata**: o 4B em GGUF/Ollama numa VM **CPU** pequena (`Standard_B2s`) — roda
  devagar, mas sem GPU.

Antes de provisionar GPU, estime o custo e confirme — não deixe uma VM GPU ligada à toa.
