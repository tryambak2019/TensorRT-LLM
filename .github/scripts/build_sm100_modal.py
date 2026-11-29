#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and validate the pinned SM100/AMD64 image in a CPU-only Modal VM."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import modal

SOURCE_SHA_RE = re.compile(r"[0-9a-f]{40}")
SOURCE_REF_RE = re.compile(r"refs/pull/[1-9][0-9]*/head")
IMAGE_RE = re.compile(r"ghcr\.io/[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._/-]*:[a-zA-Z0-9._-]+")


def required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Required environment variable {name} is unset")
    return value


def main() -> int:
    source_sha = required_environment("SOURCE_SHA")
    source_ref = required_environment("SOURCE_REF")
    image_name = required_environment("IMAGE_NAME")
    github_actor = required_environment("GITHUB_ACTOR")
    github_token = required_environment("GITHUB_TOKEN")
    workflow_sha = required_environment("WORKFLOW_SHA")
    log_path = Path(required_environment("MODAL_BUILD_LOG"))

    if not SOURCE_SHA_RE.fullmatch(source_sha):
        raise SystemExit("SOURCE_SHA must be a full lowercase commit SHA")
    if not SOURCE_REF_RE.fullmatch(source_ref):
        raise SystemExit("SOURCE_REF must be a GitHub pull-request head ref")
    if not IMAGE_RE.fullmatch(image_name):
        raise SystemExit("IMAGE_NAME is not an expected GHCR image reference")

    app = modal.App.lookup("tensorrtllm-wide-ep-sm100-builds", create_if_missing=True)
    image = modal.Image.from_registry("docker:27.5.1-dind").run_commands(
        "apk add --no-cache bash coreutils git git-lfs python3"
    )
    secret = modal.Secret.from_dict(
        {
            "GITHUB_ACTOR": github_actor,
            "GITHUB_TOKEN": github_token,
        }
    )

    build_script = r"""
set -euo pipefail

export DOCKER_HOST=unix:///var/run/docker.sock
export DOCKER_TLS_CERTDIR=
unset DOCKER_TLS_VERIFY DOCKER_CERT_PATH
dockerd --host=unix:///var/run/docker.sock --storage-driver=overlay2 >/tmp/dockerd.log 2>&1 &
dockerd_pid=$!
cleanup() {
  docker logout ghcr.io >/dev/null 2>&1 || true
  kill "$dockerd_pid" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for attempt in $(seq 1 120); do
  if docker info >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$dockerd_pid" >/dev/null 2>&1; then
    cat /tmp/dockerd.log >&2
    exit 1
  fi
  if [[ "$attempt" == 120 ]]; then
    cat /tmp/dockerd.log >&2
    exit 1
  fi
  sleep 1
done

printf '%s' "$GITHUB_TOKEN" | docker login ghcr.io --username "$GITHUB_ACTOR" --password-stdin

mkdir -p /workspace/TensorRT-LLM
cd /workspace/TensorRT-LLM
git init
git remote add origin https://github.com/NVIDIA/TensorRT-LLM.git
git fetch --depth=1 origin "$SOURCE_REF"
git checkout --detach FETCH_HEAD
git lfs install --local
git submodule sync --recursive
git submodule update --init --recursive
git lfs pull

actual=$(git rev-parse HEAD)
if [[ "$actual" != "$SOURCE_SHA" ]]; then
  echo "Checked out $actual instead of requested source $SOURCE_SHA" >&2
  exit 1
fi

version=$(python3 - <<'PY'
from pathlib import Path

scope = {}
exec(Path("tensorrt_llm/version.py").read_text(), scope)
print(scope["__version__"])
PY
)
base_digest=$(docker buildx imagetools inspect \
  "${BASE_IMAGE}:${BASE_TAG}" \
  --format '{{json .Manifest.Digest}}' | tr -d '"')
test -n "$base_digest"
echo "Resolved ${BASE_IMAGE}:${BASE_TAG} to $base_digest"

docker buildx create --name wide-ep-sm100 --driver docker-container --use
docker buildx inspect --bootstrap
docker buildx build \
  --progress plain \
  --platform linux/amd64 \
  --file docker/Dockerfile.multi \
  --target release \
  --pull \
  --push \
  --tag "$IMAGE_NAME" \
  --build-arg "BUILD_WHEEL_ARGS=--clean --cuda_architectures ${CUDA_ARCHITECTURES} --job_count ${BUILD_JOB_COUNT}" \
  --build-arg "GIT_COMMIT=${SOURCE_SHA}" \
  --build-arg "TRT_LLM_VER=${version}" \
  --label "org.opencontainers.image.revision=${SOURCE_SHA}" \
  --label "org.opencontainers.image.source=${SOURCE_URL}" \
  --label "org.opencontainers.image.version=${version}" \
  --label "com.nvidia.trtllm.cuda-architectures=${CUDA_ARCHITECTURES}" \
  --label "com.nvidia.trtllm.build-job-count=${BUILD_JOB_COUNT}" \
  --label "com.nvidia.trtllm.base-image=${BASE_IMAGE}:${BASE_TAG}" \
  --label "com.nvidia.trtllm.base-image-digest=${base_digest}" \
  --label "com.nvidia.trtllm.workflow-sha=${WORKFLOW_SHA}" \
  --secret id=github_clone_token,env=GITHUB_TOKEN \
  .

image_digest=$(docker buildx imagetools inspect "$IMAGE_NAME" --format '{{json .Manifest.Digest}}' | tr -d '"')
test -n "$image_digest"
echo "MODAL_IMAGE_DIGEST=${IMAGE_NAME}@${image_digest}"
echo "MODAL_BASE_DIGEST=${BASE_IMAGE}:${BASE_TAG}@${base_digest}"

docker pull "$IMAGE_NAME"
docker run --rm \
  --entrypoint bash \
  --volume /workspace/TensorRT-LLM/tests:/workspace/tests:ro \
  --volume /workspace/TensorRT-LLM/pyproject.toml:/workspace/pyproject.toml:ro \
  --workdir /workspace \
  "$IMAGE_NAME" \
  -lc 'set -euo pipefail
    python3 -m pip install \
      "pytest>=8.4,<9.1" \
      pytest-asyncio \
      pytest-env \
      pytest-mock \
      pytest-timeout==2.4.0 \
      pyyaml
    python3 -m pytest -q \
      tests/unittest/llmapi/test_wide_ep_fault_tolerance_args.py \
      tests/unittest/_torch/distributed/test_membership.py \
      tests/unittest/_torch/pyexecutor/test_rank_failure_recovery.py \
      tests/unittest/llmapi/test_node_supervisor.py \
      tests/unittest/serve/test_fault_tolerance_health.py'
"""

    sandbox = modal.Sandbox.create(
        "/bin/bash",
        "-lc",
        build_script,
        app=app,
        image=image,
        secrets=[secret],
        env={
            "BASE_IMAGE": "nvcr.io/nvidia/pytorch",
            "BASE_TAG": "26.09-py3",
            "BUILD_JOB_COUNT": "8",
            "CUDA_ARCHITECTURES": "100",
            "IMAGE_NAME": image_name,
            "SOURCE_SHA": source_sha,
            "SOURCE_REF": source_ref,
            "SOURCE_URL": required_environment("SOURCE_URL"),
            "WORKFLOW_SHA": workflow_sha,
        },
        cpu=8.0,
        memory=65536,
        runtime="vm",
        gpu=None,
        timeout=21000,
        pty=True,
        tags={
            "architecture": "sm100-amd64",
            "source-sha": source_sha,
            "workflow-sha": workflow_sha,
        },
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            for chunk in sandbox.stdout:
                sys.stdout.write(chunk)
                sys.stdout.flush()
                log_file.write(chunk)
                log_file.flush()
        sandbox.wait()
        return_code = sandbox.poll()
    finally:
        if sandbox.poll() is None:
            sandbox.terminate(wait=True)

    if return_code is None:
        raise SystemExit("Modal Sandbox has no exit status after wait completed")
    if return_code != 0:
        raise SystemExit(f"Modal Sandbox exited with status {return_code}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
