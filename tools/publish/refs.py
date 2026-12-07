"""Find references in an exported tree that point at private paths.

    python3 -I refs.py <source-commit> <export-tree>

A reference is a repo path written in a file (a link, a comment, a COPY): a token
starting with one of the source's top-level directories. It is reported when it names
something that exists in the source commit but not in the export -- a pointer into
the private part, which would be a broken link in the mirror and tells readers what
is left out. References to paths that exist in neither are not this check's business.
Exit 0 when there are none, 1 with the list otherwise.
"""

from __future__ import annotations

import re
import subprocess
import sys


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True,
                          text=True).stdout


def paths(treeish: str) -> list[str]:
    return git("ls-tree", "-r", "--name-only", "--full-tree", treeish).splitlines()


def exists(token: str, files: list[str], dirs: set[str]) -> bool:
    """A file, a directory, or a prefix of a file name (`questions-` for a family)."""
    token = token.rstrip("/")
    return token in dirs or any(f == token or f.startswith(token) for f in files)


def main() -> int:
    source, tree = sys.argv[1], sys.argv[2]
    src_files, out_files = paths(source), paths(tree)
    dirs = lambda fs: {"/".join(f.split("/")[:i]) for f in fs
                       for i in range(1, f.count("/") + 1)}
    src_dirs, out_dirs = dirs(src_files), dirs(out_files)
    tops = sorted({f.split("/")[0] for f in src_files if "/" in f})
    pattern = re.compile(r"(?<![\w./-])(?:%s)/[\w./-]*" % "|".join(map(re.escape, tops)))

    found = []
    for name in out_files:
        blob = subprocess.run(["git", "cat-file", "blob", f"{tree}:{name}"],
                              check=True, capture_output=True).stdout
        if b"\0" in blob[:8000]:
            continue                                   # binary
        for n, line in enumerate(blob.decode("utf-8", "replace").splitlines(), 1):
            for m in pattern.finditer(line):
                token = m.group(0).rstrip(".,:;")
                if (exists(token, src_files, src_dirs)
                        and not exists(token, out_files, out_dirs)):
                    found.append(f"{name}:{n}: {token}")
    for f in found:
        print(f)
    if found:
        print(f"\n{len(found)} reference(s) into paths the export leaves out",
              file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
