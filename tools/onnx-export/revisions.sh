# The pinned HF commits, sourced by build-gpu-models.sh and build-cpu-models.sh: one
# home, so the GPU and CPU tags cannot drift apart. Both models' last change is
# mid-2024; Gate 1's GPU runs and the Mac mini's frozen INT8 models used these same
# commits (via `main`).
# shellcheck shell=bash disable=SC2034
BGE_M3_REV=5617a9f61b028005a4858fdac845db406aefb181
RERANKER_REV=953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
