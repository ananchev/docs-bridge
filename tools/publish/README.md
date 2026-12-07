# tools/publish

A curated, one-way mirror of this repo on code.siemens.com: the files listed in
`siemens.paths`, one commit per export with a message written for the mirror. None of
this repo's history, commit messages or unlisted files go across.

| File | What |
|---|---|
| `siemens.paths` | The allowlist: one tracked file or directory per line; anything not listed stays private |
| `export.sh` | Builds the listed tree from a commit, checks it, commits it to the local branch `mirror/siemens` after a typed `yes` |
| `refs.py` | The reference check `export.sh` runs: a path written in an exported file that exists here but not in the export |

## How it works

Git plumbing, no checkout: the listed paths of `<source-ref>` go into a throwaway
index, `git write-tree` makes the tree, `git commit-tree` makes the mirror commit with
the previous mirror commit as its only parent. So `mirror/siemens` is a separate line
of history in this repo, sharing no commits with the others, and the mirror's `main`
is that branch. The list is read from the commit being exported, so a list change
and the code it covers land together.

`export.sh` refuses when:
- a listed path is not in the source commit;
- an exported file names a path that exists here but is not exported (a broken link
  in the mirror, and a pointer to what is left out) -- edit the reference here,
  commit, export again;
- gitleaks finds a secret (gitleaks is required; `brew install gitleaks`).

It exits 0 without committing when the tree equals the mirror's last commit.

Which source commit a mirror commit came from is a git note on `refs/notes/mirror-source`
(`git notes --ref=mirror-source show mirror/siemens`). Notes are not pushed unless asked,
so the mirror never sees a source commit id.

## Use

```bash
# once per clone: the mirror's remote, and the identity its commits carry
git remote add siemens git@code.siemens.com:bnl-services/standardization/bnl-docs-bridge.git
git config publish.siemens.name  "<name>"
git config publish.siemens.email "<siemens address>"

# each export, from a clean, pushed commit of ec2-gpu
tools/publish/export.sh ec2-gpu "<what this release brings, for the mirror's readers>"
git diff <printed ids>                     # the full change, if the stat is not enough
git push siemens mirror/siemens:main
```

The mirror commit's author and committer are `publish.siemens.name` / `.email` (local
git config, printed before the confirmation; the export refuses without them), not
this repo's `user.email`.

One-way: nothing is merged back from the mirror. A change proposed there is made here
and arrives with the next export. A lost local `mirror/siemens` comes back with
`git fetch siemens main:mirror/siemens` (the source notes do not).
