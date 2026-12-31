#!/usr/bin/env bash
# Construye la imagen en Cloud Build y la publica en Cloud Run (escala a cero, 1 instancia como maximo).
#   scripts/deploy_cloudrun.sh ID_PROYECTO
# Requiere gcloud autenticado, facturacion activa en el proyecto y out_e1_early/head.pth.
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=${1:?uso: scripts/deploy_cloudrun.sh ID_PROYECTO}
REGION=${REGION:-us-central1}
NAME=${NAME:-alzheimer-demo}
IMAGE=$REGION-docker.pkg.dev/$PROJECT/$NAME/web:latest

[ -f out_e1_early/head.pth ] || { echo "Falta out_e1_early/head.pth (cabeza entrenada; no esta en git)." >&2; exit 1; }

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project "$PROJECT"

gcloud artifacts repositories describe "$NAME" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$NAME" --repository-format docker --location "$REGION" --project "$PROJECT"

# Cada deploy deja sin etiqueta la imagen anterior: borrarla para no pagar su almacenamiento
policy=$(mktemp)
trap 'rm -f "$policy"' EXIT
echo '[{"name":"borrar-sin-etiqueta","action":{"type":"Delete"},"condition":{"tagState":"untagged","olderThan":"1d"}}]' > "$policy"
gcloud artifacts repositories set-cleanup-policies "$NAME" --policy "$policy" --no-dry-run \
  --location "$REGION" --project "$PROJECT"

gcloud builds submit . --tag "$IMAGE" --timeout 3600 --project "$PROJECT"

# 8 GiB: un audio de 220 s (el maximo admitido) llega a ~7 GiB. CPU facturada solo durante los pedidos.
gcloud run deploy "$NAME" --image "$IMAGE" --region "$REGION" --project "$PROJECT" \
  --cpu 4 --memory 8Gi --min-instances 0 --max-instances 1 --concurrency 8 --timeout 600 \
  --cpu-throttling --cpu-boost --allow-unauthenticated
