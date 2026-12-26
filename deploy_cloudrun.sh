#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${1:-aegis-sec-ai}"
REGION="${2:-europe-west1}"
SERVICE_NAME="aegis-sec-ai"

echo "Deploying ${SERVICE_NAME} to project=${PROJECT_ID} region=${REGION} (private / IAM-protected)..."

CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --no-allow-unauthenticated \
  --port=8080 \
  --cpu=2 \
  --memory=2Gi \
  --min-instances=0 \
  --max-instances=3 \
  --quiet
