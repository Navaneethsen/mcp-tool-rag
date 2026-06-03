#!/usr/bin/env bash
# run-with-toolrag.sh — launch GitHub Copilot CLI with every configured MCP
# server replaced by the toolrag gateway.
#
# It auto-discovers your real MCP servers (`toolrag discover`), disables each one
# so the model never sees their raw schemas, and registers only `toolrag` — which
# connects to those same servers itself and exposes 3 meta-tools instead.
#
# Usage:
#   ./run-with-toolrag.sh [extra copilot args...]
#
# Examples:
#   ./run-with-toolrag.sh
#   ./run-with-toolrag.sh -p "find the rule named get_rule"
#
# Env:
#   TOOLRAG_GATEWAY_BIN   override the gateway binary (default: `which toolrag-gateway`)
#   COPILOT_BIN           override the copilot binary (default: copilot)
#   DRY_RUN=1             print the assembled command instead of running it
set -euo pipefail

copilot_bin="${COPILOT_BIN:-copilot}"

# --- locate the gateway binary --------------------------------------------
gateway_bin="${TOOLRAG_GATEWAY_BIN:-$(command -v toolrag-gateway || true)}"
if [[ -z "${gateway_bin}" ]]; then
  echo "error: toolrag-gateway not found on PATH." >&2
  echo "       Install it first:  uv tool install ./toolrag-0.1.0-py3-none-any.whl" >&2
  echo "       Or set TOOLRAG_GATEWAY_BIN=/abs/path/to/toolrag-gateway" >&2
  exit 1
fi

toolrag_bin="$(command -v toolrag || true)"
if [[ -z "${toolrag_bin}" ]]; then
  echo "error: toolrag CLI not found on PATH (needed to discover servers)." >&2
  exit 1
fi

# --- discover real servers (col 1 of `toolrag discover`), excluding toolrag --
# Portable (bash 3.2 on macOS has no `mapfile`).
servers=()
while IFS= read -r name; do
  [[ -z "${name}" ]] && continue
  servers+=("${name}")
done < <("${toolrag_bin}" discover 2>/dev/null | awk '{print $1}' | grep -vx 'toolrag' || true)

if [[ ${#servers[@]} -eq 0 ]]; then
  echo "warning: no MCP servers discovered. Check your MCP config or run:" >&2
  echo "         toolrag discover" >&2
fi

# --- assemble the copilot invocation --------------------------------------
disable_args=()
for s in ${servers[@]+"${servers[@]}"}; do
  disable_args+=(--disable-mcp-server "${s}")
done

# JSON-escape the gateway path (handles spaces) and build the config.
esc_path=$(printf '%s' "${gateway_bin}" | sed 's/\\/\\\\/g; s/"/\\"/g')
mcp_config="{\"mcpServers\":{\"toolrag\":{\"type\":\"stdio\",\"command\":\"${esc_path}\"}}}"

if [[ ${#servers[@]} -gt 0 ]]; then
  echo "toolrag: fronting ${#servers[@]} server(s): ${servers[*]}" >&2
fi
echo "toolrag: gateway = ${gateway_bin}" >&2

cmd=("${copilot_bin}" ${disable_args[@]+"${disable_args[@]}"} \
     --additional-mcp-config "${mcp_config}" "$@")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi

exec "${cmd[@]}"
