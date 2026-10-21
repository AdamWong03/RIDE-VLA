#!/usr/bin/env bash
set -euo pipefail

# Publishes the repository in the *current* working directory only after an
# explicit interactive GitHub CLI login. Default visibility is private.
repo_name="${1:-RIDE-VLA}"
command -v gh >/dev/null || { echo 'GitHub CLI (gh) is required.' >&2; exit 1; }
command -v git >/dev/null || { echo 'git is required.' >&2; exit 1; }
gh auth status >/dev/null || { echo 'Run: gh auth login --web' >&2; exit 1; }
if [[ ! -d .git ]]; then git init -b main; fi
if [[ -n "$(git remote)" ]]; then
  echo 'Git remotes already exist. Review them manually to avoid publishing to the wrong repository.' >&2
  exit 1
fi
git add .
git diff --cached --check
printf '\nAbout to commit/push these files to a PRIVATE GitHub repo:\n'
git diff --cached --name-only
printf '\nDo not continue if any file contains credentials, private paths or dataset artifacts.\n'
read -r -p 'Type PUBLISH to commit and push: ' answer
[[ "$answer" == PUBLISH ]] || { echo 'Cancelled.'; exit 1; }
git commit -m 'Initial ECSD research prototype'
gh repo create "$repo_name" --private --source=. --remote=origin --push
