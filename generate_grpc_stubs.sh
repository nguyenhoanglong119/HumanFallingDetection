#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

python3 -m grpc_tools.protoc \
  -I"$ROOT_DIR/protos" \
  --python_out="$ROOT_DIR/pose" \
  --grpc_python_out="$ROOT_DIR/pose" \
  "$ROOT_DIR/protos/pose.proto"

python3 -m grpc_tools.protoc \
  -I"$ROOT_DIR/protos" \
  --python_out="$ROOT_DIR" \
  --grpc_python_out="$ROOT_DIR" \
  "$ROOT_DIR/protos/stgcn.proto"

echo "Generated gRPC stubs for pose and ST-GCN services."
