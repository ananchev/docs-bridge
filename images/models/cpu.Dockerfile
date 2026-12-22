# docs-bridge-models:<cpu tag> -- the CPU line's models, dynamic INT8, from a pinned
# HF commit. Built ONLY by tools/onnx-export/build-cpu-models.sh, whose build context
# is the assembled export (never the repo): exactly the files below, already checked
# against fp32 on the CPU provider. The GPU line is gpu.Dockerfile; the older
# frozen CPU tag is the Dockerfile here.
#
#   /opt/bge-m3-onnx/          model.int8.onnx, sparse_linear.npz, tokenizer.json,
#                              meta.json
#   /opt/bge-reranker-onnx/    model.int8.onnx, tokenizer.json, meta.json
#   /opt/docs-bridge-models.json   what is in this image: tag, commit, revisions,
#                              sha256 per shipped file, the checks' results
#
# meta.json also records the sha256 of the fp32 files INT8 was made from. Those are
# not shipped; the record says which fp32 export the INT8 bytes came from.
FROM scratch
COPY bge-m3-onnx/ /opt/bge-m3-onnx/
COPY bge-reranker-onnx/ /opt/bge-reranker-onnx/
COPY docs-bridge-models.json /opt/docs-bridge-models.json
