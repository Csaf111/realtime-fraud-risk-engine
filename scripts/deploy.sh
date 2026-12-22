#!/usr/bin/env bash
# Trigger a deployment from CD, or state plainly that none happened.
#
# A green CD run used to be ambiguous: with no DEPLOY_WEBHOOK_URL the deploy step exited 0
# and the smoke test was skipped, so "published an image" looked like "deployed and healthy".
# This script makes the outcome explicit and fails closed on unsafe configuration.
#
# Inputs (environment):
#   DEPLOY_ENVIRONMENT   staging | production (for messages and the webhook payload)
#   IMAGE_REF            image@digest to deploy
#   GITHUB_SHA           commit being deployed
#   DEPLOY_WEBHOOK_URL   secret; empty = no deploy target configured. Must be https://
#   APP_URL              base URL of the deployed service for the health check; http(s)://
#   DEPLOY_REQUIRED      "true" = this environment must deploy (missing target fails the run);
#                        "false" or empty = a missing target is reported as publish-only
#
# Outputs: `outcome=deployed|publish-only` to $GITHUB_OUTPUT (when set) and a step summary
# line to $GITHUB_STEP_SUMMARY (when set).
#
# Exit status: 0 = deployed (smoke test must follow) or publish-only by configuration;
# 1 = deployment required but not configured, webhook failed; 2 = invalid configuration.
#
# The webhook URL is a secret (deploy hooks embed their token in it). It is never printed,
# never passed on curl's command line (it goes in on stdin as a curl config), and curl's own
# error text, which can name the host, is discarded.
set -euo pipefail

env_name="${DEPLOY_ENVIRONMENT:-unknown}"
image="${IMAGE_REF:-}"
sha="${GITHUB_SHA:-}"
webhook="${DEPLOY_WEBHOOK_URL:-}"
app_url="${APP_URL:-}"
required="${DEPLOY_REQUIRED:-}"

emit() {  # emit KEY VALUE -> $GITHUB_OUTPUT
  if [ -n "${GITHUB_OUTPUT:-}" ]; then printf '%s=%s\n' "$1" "$2" >>"${GITHUB_OUTPUT}"; fi
}

summary() {  # summary TEXT -> $GITHUB_STEP_SUMMARY
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then printf '%s\n' "$1" >>"${GITHUB_STEP_SUMMARY}"; fi
}

config_error() {
  echo "::error title=Invalid deploy configuration::$1"
  summary "### Deploy (${env_name}): invalid configuration"$'\n\n'"$1"
  exit 2
}

case "${required}" in
  true | false | "") ;;
  *) config_error "DEPLOY_REQUIRED must be 'true' or 'false' (got '${required}')." ;;
esac

[ -n "${image}" ] || config_error "IMAGE_REF is empty: nothing to deploy."

if [ -z "${webhook}" ]; then
  if [ "${required}" = "true" ]; then
    msg="DEPLOY_REQUIRED=true on the ${env_name} environment but the DEPLOY_WEBHOOK_URL secret is not set. The image was published; nothing was deployed."
    echo "::error title=No deploy target::${msg}"
    summary "### Deploy (${env_name}): FAILED, no deploy target"$'\n\n'"${msg}"
    exit 1
  fi
  emit outcome publish-only
  msg="Image ${image} was published. No deployment was performed and no running service was health-checked: the ${env_name} environment has no DEPLOY_WEBHOOK_URL secret."
  echo "::warning title=Publish only, not deployed::${msg}"
  summary "### Deploy (${env_name}): publish only, NOT deployed"$'\n\n'"${msg}"$'\n\n'"Set DEPLOY_WEBHOOK_URL and APP_URL to deploy, and DEPLOY_REQUIRED=true to make a missing target fail the run (docs/cicd.md)."
  exit 0
fi

# A target is configured: refuse anything we could not verify afterwards, before deploying.
case "${webhook}" in
  https://?*) ;;
  *) config_error "DEPLOY_WEBHOOK_URL must be an https:// URL (it carries a deploy token)." ;;
esac
case "${app_url}" in
  http://?* | https://?*) ;;
  "") config_error "DEPLOY_WEBHOOK_URL is set but APP_URL is not: a deployment cannot be marked healthy without a health-check URL. Nothing was deployed." ;;
  *) config_error "APP_URL must be an http:// or https:// URL." ;;
esac

payload=$(printf '{"image":"%s","environment":"%s","sha":"%s"}' "${image}" "${env_name}" "${sha}")
# url/header/data in a config file on stdin: nothing secret appears in the process list.
# Escape backslashes and double quotes for curl's quoted config syntax.
cfg_quote() { local s=${1//\\/\\\\}; printf '"%s"' "${s//\"/\\\"}"; }
set +e
{
  printf 'url = %s\n' "$(cfg_quote "${webhook}")"
  printf 'request = "POST"\n'
  printf 'header = "content-type: application/json"\n'
  printf 'data = %s\n' "$(cfg_quote "${payload}")"
} | curl --config - --fail --silent --show-error --max-time 60 --retry 2 \
  --output /dev/null 2>/dev/null
status=$?
set -e
if [ "${status}" -ne 0 ]; then
  msg="The deploy webhook for ${env_name} failed (curl exit ${status}). Its URL and error text are withheld because they can contain the deploy token."
  echo "::error title=Deploy webhook failed::${msg}"
  summary "### Deploy (${env_name}): FAILED"$'\n\n'"${msg}"
  exit 1
fi

emit outcome deployed
echo "Deployment of ${image} to ${env_name} triggered; the post-deploy smoke test must pass next."
summary "### Deploy (${env_name}): triggered"$'\n\n'"Deployed \`${image}\`. Healthy only if the post-deploy smoke test below passes."
