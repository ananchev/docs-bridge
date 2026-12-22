# tools

Operator / developer helpers, grouped by subject. Each subdir has its own README
with per-script descriptions and sample invocations.

| Subdir | What's in it |
|---|---|
| [`ingest/`](ingest/) | Get source docs from the Nextcloud archive into the corpus (Doxygen / Javadoc / SOA libs + WSDL → Markdown conversion, tag-driven copy, prune/reconcile, run the worker). |
| [`bundle/`](bundle/) | Build a collection from a local folder of PDFs on a fresh host (own Qdrant, no Nextcloud), and export it as a bundle for other hosts. |
| [`eval/`](eval/) | Retrieval & embedding quality gates and diagnostics (embed parity across a runtime upgrade, reranker A/B, end-to-end retrieval A/B on labelled questions, `top_n` recall, channel diagnosis, search latency). |
| [`canary/`](canary/) | Post-deploy canary: ingest a generated PDF of invented facts into a throwaway subject, ask about them through the real `Searcher`, pass only if all hit and the controls abstain, drop the collection. |
| [`onnx-export/`](onnx-export/) | Offline build steps: export the BAAI models to ONNX (fp32/fp16/INT8), check them on the CUDA provider, build the GPU models image. |
| [`publish/`](publish/) | The curated one-way mirror on code.siemens.com: the allowlist of exported paths, and the export that builds, checks and commits one mirror release. |

None of these are part of the `docs_bridge` runtime package — they're invoked
standalone or streamed into the running container.
