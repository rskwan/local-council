#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

INSTALL_CLI=0
INSTALL_AGY=0
INSTALL_CLAUDE=0
EXPLICIT=0
FORCE=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Symlinks local-council into ~/.local/bin and agent skill directories so edits
in this repository stay live everywhere.

Options:
  --all           Install CLI binaries + Antigravity skill + Claude Code skill
  --cli           Install ~/.local/bin/council and ~/.local/bin/council-ui
  --antigravity   Install ~/.gemini/config/skills/council
  --claude        Install ~/.claude/skills/council
  --force         Replace existing non-symlink files/dirs (backs up to *.bak)
  -h, --help      Show this help message

With no component flags, installs the CLI binaries plus whichever of
~/.gemini or ~/.claude already exist on this machine.
EOF
}

for arg in "$@"; do
  case "$arg" in
    --all)
      INSTALL_CLI=1; INSTALL_AGY=1; INSTALL_CLAUDE=1; EXPLICIT=1 ;;
    --cli)
      INSTALL_CLI=1; EXPLICIT=1 ;;
    --antigravity)
      INSTALL_AGY=1; EXPLICIT=1 ;;
    --claude)
      INSTALL_CLAUDE=1; EXPLICIT=1 ;;
    --force)
      FORCE=1 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown option: $arg" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [[ "$EXPLICIT" -eq 0 ]]; then
  INSTALL_CLI=1
  [[ -d "$HOME/.gemini" ]] && INSTALL_AGY=1
  [[ -d "$HOME/.claude" ]] && INSTALL_CLAUDE=1
fi

link_path() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "$dst")"
  if [[ -L "$dst" ]]; then
    ln -sfn "$src" "$dst"
    echo "  linked $dst -> $src"
  elif [[ -e "$dst" ]]; then
    if [[ "$FORCE" -eq 1 ]]; then
      local bak="${dst}.bak.$(date +%Y%m%d%H%M%S)"
      mv "$dst" "$bak"
      ln -s "$src" "$dst"
      echo "  backed up existing $dst to $bak"
      echo "  linked $dst -> $src"
    else
      echo "  skipped $dst (exists and is not a symlink; re-run with --force to replace)" >&2
      return 1
    fi
  else
    ln -s "$src" "$dst"
    echo "  linked $dst -> $src"
  fi
}

chmod +x "$REPO_DIR/scripts/council.py" "$REPO_DIR/scripts/council_ui.py" \
         "$REPO_DIR/scripts/check_private.py" "$REPO_DIR/scripts/save_run.py"

if [[ "$INSTALL_CLI" -eq 1 ]]; then
  echo "Installing CLI binaries into ~/.local/bin..."
  link_path "$REPO_DIR/scripts/council.py" "$HOME/.local/bin/council"
  link_path "$REPO_DIR/scripts/council_ui.py" "$HOME/.local/bin/council-ui"
fi

if [[ "$INSTALL_AGY" -eq 1 ]]; then
  echo "Installing Antigravity skill into ~/.gemini/config/skills/council..."
  mkdir -p "$HOME/.gemini/config/skills/council"
  link_path "$REPO_DIR/skills/antigravity/SKILL.md" "$HOME/.gemini/config/skills/council/SKILL.md"
  link_path "$REPO_DIR/scripts" "$HOME/.gemini/config/skills/council/scripts"
fi

if [[ "$INSTALL_CLAUDE" -eq 1 ]]; then
  echo "Installing Claude Code skill into ~/.claude/skills/council..."
  mkdir -p "$HOME/.claude/skills/council"
  link_path "$REPO_DIR/skills/claude/SKILL.md" "$HOME/.claude/skills/council/SKILL.md"
  link_path "$REPO_DIR/scripts" "$HOME/.claude/skills/council/scripts"
fi

echo ""
echo "Done. Run 'council --check' to verify your setup."
