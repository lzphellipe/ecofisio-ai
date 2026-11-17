#!/usr/bin/env bash
# Sobe o ecofisio-ai no Azure Container Apps (SEM GPU; modelo via provedor hospedado, ex.: Gemini).
# A imagem é construída na nuvem (az acr build) — não precisa de Docker local.
#
# Pré-requisitos:
#   1. az login  (e az account set --subscription <id>, se tiver mais de uma)
#   2. Um índice da literatura em data/processed/literature (senão a API não sobe).
#      Gere com ecofisio-corpus ou copie da VM antes de rodar este script.
#   3. Variáveis no ambiente:
#        export GEMINI_API_KEY="..."         # a chave nova do AI Studio
#        export CROSSREF_EMAIL="voce@exemplo.org"
#
# Uso:  bash scripts/azure_deploy.sh
# Ajustável por env: RG, LOCATION, ACR, ENVNAME, APP.
set -euo pipefail

RG="${RG:-rg-ecofisio}"
LOCATION="${LOCATION:-brazilsouth}"
ACR="${ACR:-acrecofisio$RANDOM}"        # precisa ser único globalmente
ENVNAME="${ENVNAME:-env-ecofisio}"
APP="${APP:-ecofisio}"
IMAGE="ecofisio:latest"

: "${GEMINI_API_KEY:?defina GEMINI_API_KEY no ambiente}"
: "${CROSSREF_EMAIL:?defina CROSSREF_EMAIL (contato da API Crossref)}"

if [ ! -d "data/processed/literature" ]; then
  echo "ERRO: não achei data/processed/literature — gere o corpus ou copie da VM antes." >&2
  exit 1
fi

echo ">> grupo de recursos ($RG em $LOCATION)"
az group create -n "$RG" -l "$LOCATION" -o none

echo ">> container registry + build da imagem na nuvem (pode levar alguns minutos)"
az acr create -n "$ACR" -g "$RG" --sku Basic --admin-enabled true -o none
az acr build -r "$ACR" -t "$IMAGE" .

echo ">> ambiente do Container Apps"
az extension add -n containerapp --upgrade -y 2>/dev/null || true
az containerapp env create -n "$ENVNAME" -g "$RG" -l "$LOCATION" -o none

ACR_SERVER=$(az acr show -n "$ACR" --query loginServer -o tsv)
ACR_USER=$(az acr credential show -n "$ACR" --query username -o tsv)
ACR_PASS=$(az acr credential show -n "$ACR" --query 'passwords[0].value' -o tsv)

echo ">> app (escala a ZERO quando ocioso = barato)"
az containerapp create \
  -n "$APP" -g "$RG" --environment "$ENVNAME" \
  --image "$ACR_SERVER/$IMAGE" \
  --registry-server "$ACR_SERVER" --registry-username "$ACR_USER" --registry-password "$ACR_PASS" \
  --target-port 8080 --ingress external \
  --min-replicas 0 --max-replicas 2 \
  --cpu 1.0 --memory 2.0Gi \
  --secrets gemini-key="$GEMINI_API_KEY" \
  --env-vars GEMINI_API_KEY=secretref:gemini-key \
             ECOFISIO_CROSSREF_EMAIL="$CROSSREF_EMAIL" \
             ECOFISIO_SEM_VERIFICACAO=1 \
  -o none

FQDN=$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)
echo ""
echo ">> no ar: https://$FQDN"
echo ">> logs:  az containerapp logs show -n $APP -g $RG --follow"
echo ">> apagar tudo: az group delete -n $RG --yes --no-wait"
