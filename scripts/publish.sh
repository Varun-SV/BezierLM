#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v gh >/dev/null || { echo 'Install GitHub CLI: https://cli.github.com/'; exit 1; }
gh auth status
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  git add . && git commit -m 'Initialize BézierLM research framework'
fi
if git remote get-url origin >/dev/null 2>&1; then
  echo 'Origin already exists; verify destination manually before pushing.' >&2; exit 1
fi
owner=$(gh api user --jq .login)
echo "Publishing public repository $owner/BezierLM"
gh repo create "$owner/BezierLM" --public --description 'Vector-native text-to-SVG research framework' --source=. --remote=origin --push
# Pages branch deployment; repository creation succeeds even if Pages configuration fails.
if ! gh api --method POST "repos/$owner/BezierLM/pages" -f 'source[branch]=main' -f 'source[path]=/docs'; then
  echo 'Enable Pages manually: Settings > Pages > Deploy from a branch > main > /docs.' >&2
fi
gh repo view "$owner/BezierLM" --web
