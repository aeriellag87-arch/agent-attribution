#!/usr/bin/env bash
# Build the gh-pages branch from docs/ plus the compiled paper. The site lives at the branch root.
#
# This commits to the local gh-pages branch only. It never pushes. A GitHub Pages site is public
# even from a private repo, and the hackathon rules forbid publishing before the infohazard review.
# After the review: git push origin gh-pages, then Settings -> Pages -> Deploy from a branch ->
# gh-pages / (root).
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
[ -f research/paper/paper.pdf ] || { echo "research/paper/paper.pdf missing: compile the paper first" >&2; exit 1; }
src=$(git rev-parse --short HEAD)
tmp=$(mktemp -d)
trap 'git -C "$root" worktree remove --force "$tmp" >/dev/null 2>&1 || true; rm -rf "$tmp"' EXIT

if git show-ref --verify --quiet refs/heads/gh-pages; then
  git worktree add -q "$tmp" gh-pages
else
  git worktree add -q --detach "$tmp"
  git -C "$tmp" checkout -q --orphan gh-pages
fi

cd "$tmp"
git rm -rqf --ignore-unmatch . >/dev/null
find . -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -R "$root/docs/." .
cp "$root/research/paper/paper.pdf" paper.pdf
touch .nojekyll            # serve files as-is (no Jekyll processing)
git add -A
if git diff --cached --quiet; then
  echo "gh-pages already up to date"
else
  git commit -q -m "Build site from ${src}"
  echo "gh-pages updated from ${src}:"
  git ls-files | sed 's/^/  /'
fi
echo "Not pushed. After the infohazard review: git push origin gh-pages"
