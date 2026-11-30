#!/usr/bin/env bash
set -euo pipefail

# Ensure non-interactive shells source ~/.bashrc exports cleanly.
if [ -f "$HOME/.bashrc" ]; then
  sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
fi

# Ensure Rust toolchain is installed.
if ! command -v cargo >/dev/null 2>&1; then
  if [ -d "$HOME/.cargo/bin" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
fi

if [ -d "$HOME/.cargo/bin" ] && [ -f "$HOME/.bashrc" ]; then
  PATH_LINE='export PATH="$HOME/.cargo/bin:$PATH"'
  grep -qxF "$PATH_LINE" "$HOME/.bashrc" || echo "$PATH_LINE" >> "$HOME/.bashrc"
fi

# Ensure rustfmt and clippy components are installed when rustup is available.
if command -v rustup >/dev/null 2>&1; then
  INSTALLED_COMPONENTS="$(rustup component list --installed)"
  for component in rustfmt clippy; do
    if ! echo "$INSTALLED_COMPONENTS" | grep -q "^${component}"; then
      rustup component add "$component"
    fi
  done
fi

# Auto-install project dependencies whenever manifests are present.
if [ -f "Cargo.toml" ]; then
  cargo fetch
fi

if [ -f "package.json" ]; then
  if [ -f "pnpm-lock.yaml" ] && command -v pnpm >/dev/null 2>&1; then
    pnpm install --frozen-lockfile
  elif [ -f "yarn.lock" ] && command -v yarn >/dev/null 2>&1; then
    yarn install --frozen-lockfile
  elif [ -f "package-lock.json" ]; then
    npm ci --no-audit --no-fund
  else
    npm install --no-audit --no-fund
  fi
fi

if [ -f "pyproject.toml" ]; then
  if [ -f "uv.lock" ] && command -v uv >/dev/null 2>&1; then
    uv sync --frozen
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m pip install --no-input -e .
  fi
elif [ -f "requirements.txt" ] && command -v python3 >/dev/null 2>&1; then
  python3 -m pip install --no-input -r requirements.txt
fi

if [ -f "go.mod" ] && command -v go >/dev/null 2>&1; then
  go mod download
fi

# Install/update antigravity-multi-agent-bots (stdlib-only; skip local model server).
BOTS_DIR="$HOME/seven0070/antigravity-multi-agent-bots"
mkdir -p "$(dirname "$BOTS_DIR")"
if [ -d "$BOTS_DIR/.git" ]; then
  git -C "$BOTS_DIR" pull --ff-only --quiet || true
else
  git clone --quiet https://github.com/seven0070/antigravity-multi-agent-bots.git "$BOTS_DIR"
fi

echo "Environment ready: $(rustc --version) | $(cargo --version) | bots: $BOTS_DIR"
