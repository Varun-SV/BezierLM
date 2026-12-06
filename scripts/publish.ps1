$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'Install GitHub CLI: https://cli.github.com/' }
gh auth status
if ($LASTEXITCODE -ne 0) { throw 'Run gh auth login first.' }
git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0) { throw 'Origin already exists; verify destination before pushing.' }
$owner = gh api user --jq .login
if ($LASTEXITCODE -ne 0) { throw 'Cannot identify authenticated owner.' }
gh repo create "$owner/BezierLM" --public --description 'Vector-native text-to-SVG research framework' --source=. --remote=origin --push
if ($LASTEXITCODE -ne 0) { throw 'Repository publication failed.' }
gh api --method POST "repos/$owner/BezierLM/pages" -f 'source[branch]=main' -f 'source[path]=/docs'
if ($LASTEXITCODE -ne 0) { Write-Warning 'Enable Pages manually: Settings > Pages > main > /docs.' }
gh repo view "$owner/BezierLM" --web
