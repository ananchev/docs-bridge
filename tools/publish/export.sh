#!/usr/bin/env bash
# export.sh -- one curated commit on the code.siemens.com mirror branch (README.md).
#
#     tools/publish/export.sh <source-ref> "<mirror commit message>"
#
# Builds the tree of the paths in tools/publish/siemens.paths (read from <source-ref>)
# with git plumbing -- no checkout, nothing in the working tree changes -- then refuses
# on a listed path that is missing, a reference into a path the export leaves out
# (refs.py) or a gitleaks finding. Shows the change against the mirror branch's last
# commit and, after a typed "yes", commits it there with the message given: the
# mirror's history is only these commits. The source commit goes into a local git
# note (refs/notes/mirror-source), never into the mirror. Pushing is a separate, manual
# step (printed at the end).
set -euo pipefail

MIRROR_BRANCH="mirror/siemens"
NOTES_REF="mirror-source"
LIST="tools/publish/siemens.paths"

[ $# -eq 2 ] || { echo "usage: $0 <source-ref> \"<mirror commit message>\"" >&2; exit 2; }
SOURCE_REF="$1"; MESSAGE="$2"
[ -n "$MESSAGE" ] || { echo "!! the mirror commit message is empty" >&2; exit 2; }

die() { printf '!! %s\n' "$*" >&2; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$(git -C "$HERE" rev-parse --show-toplevel)"
command -v gitleaks >/dev/null || die "gitleaks not installed (brew install gitleaks); the export does not run without the secret scan"
# The mirror's author, set once in this clone (README.md); never this repo's user.email.
AUTHOR_NAME="$(git config publish.siemens.name)" || die "set git config publish.siemens.name (README.md)"
AUTHOR_EMAIL="$(git config publish.siemens.email)" || die "set git config publish.siemens.email (README.md)"

SOURCE="$(git rev-parse --verify "$SOURCE_REF^{commit}")" || die "no commit $SOURCE_REF"
git cat-file -e "$SOURCE:$LIST" 2>/dev/null || die "$LIST is not in $SOURCE_REF"

# --- the list, read from the source commit; every entry must exist there -------------
ENTRIES=()                                     # bash 3.2 (macOS): no mapfile
while IFS= read -r p; do ENTRIES+=("$p"); done \
  < <(git show "$SOURCE:$LIST" | sed -e 's/#.*//' -e 's/[[:space:]]*$//' | grep -v '^$')
[ ${#ENTRIES[@]} -gt 0 ] || die "$LIST lists nothing"
missing=0
for p in "${ENTRIES[@]}"; do
  git cat-file -e "$SOURCE:$p" 2>/dev/null || { echo "!! listed but not in $SOURCE_REF: $p" >&2; missing=1; }
done
[ "$missing" = 0 ] || die "fix $LIST"

# --- the tree, through a throwaway index ------------------------------------------------
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export GIT_INDEX_FILE="$TMP/index"
git read-tree --empty
git ls-tree -r -z --full-tree "$SOURCE" -- "${ENTRIES[@]}" | git update-index -z --index-info
TREE="$(git write-tree)"
unset GIT_INDEX_FILE
echo "== tree $TREE: $(git ls-tree -r --name-only "$TREE" | wc -l | tr -d ' ') files from $SOURCE_REF (${SOURCE:0:12})"

# --- checks -----------------------------------------------------------------------------
echo "== references into private paths"
python3 -I "$HERE/refs.py" "$SOURCE" "$TREE" || die "edit those references in the source, commit, export again"

echo "== secret scan"
mkdir "$TMP/tree"
git archive "$TREE" | tar -x -C "$TMP/tree"
gitleaks dir --no-banner --redact "$TMP/tree" || die "gitleaks found something (above)"

# --- the change against the mirror's last commit -----------------------------------------
PARENT="$(git rev-parse --verify -q "refs/heads/$MIRROR_BRANCH" || true)"
if [ -n "$PARENT" ]; then
  [ "$(git rev-parse "$PARENT^{tree}")" != "$TREE" ] || { echo "== identical to $MIRROR_BRANCH, nothing to export"; exit 0; }
  echo "== change against $MIRROR_BRANCH (${PARENT:0:12})"
  git diff --stat "$PARENT" "$TREE"
else
  echo "== first export: $MIRROR_BRANCH does not exist yet; files:"
  git ls-tree -r --name-only "$TREE"
fi
echo "   full diff: git diff ${PARENT:-$(git hash-object -t tree /dev/null)} $TREE"

echo "   author: $AUTHOR_NAME <$AUTHOR_EMAIL>"
printf '\nCommit this to %s as "%s"? Type yes: ' "$MIRROR_BRANCH" "$MESSAGE"
read -r answer
[ "$answer" = yes ] || die "not committed"

COMMIT="$(GIT_AUTHOR_NAME="$AUTHOR_NAME" GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL" \
          GIT_COMMITTER_NAME="$AUTHOR_NAME" GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL" \
          git commit-tree "$TREE" ${PARENT:+-p "$PARENT"} -m "$MESSAGE")"
git update-ref "refs/heads/$MIRROR_BRANCH" "$COMMIT" ${PARENT:+"$PARENT"}
git notes --ref="$NOTES_REF" add -m "source $SOURCE ($SOURCE_REF)" "$COMMIT"
echo "== $MIRROR_BRANCH = ${COMMIT:0:12} (source ${SOURCE:0:12}, note in refs/notes/$NOTES_REF)"
echo "   push when ready: git push siemens $MIRROR_BRANCH:main"
