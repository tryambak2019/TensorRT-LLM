#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile a pinned SM90 wheel on Modal CPU with persistent ccache."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

import modal

APP_NAME = "tensortllm-wide-ep-staged-builds"
BUILD_PROTOCOL_VERSION = "1"
CACHE_MOUNT = Path("/cache")
CUDA_ARCHITECTURES = "90"
MAX_COMPILE_SECONDS = 16_200
SOURCE_REF_RE = re.compile(r"refs/pull/[1-9][0-9]*/head")
SOURCE_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Required environment variable {name} is unset")
    return value


DEVEL_IMAGE = _required_environment("DEVEL_IMAGE")
GITHUB_ACTOR = _required_environment("GITHUB_ACTOR")
GITHUB_TOKEN = _required_environment("GITHUB_TOKEN")

registry_secret = modal.Secret.from_dict(
    {
        "REGISTRY_USERNAME": GITHUB_ACTOR,
        "REGISTRY_PASSWORD": GITHUB_TOKEN,
    }
)
github_secret = modal.Secret.from_dict({"GITHUB_CLONE_TOKEN": GITHUB_TOKEN})
build_volume = modal.Volume.from_name(
    "tensorrtllm-wide-ep-build-cache-v2",
    create_if_missing=True,
    version=2,
)
build_image = modal.Image.from_registry(DEVEL_IMAGE, secret=registry_secret)
app = modal.App(APP_NAME)


def _validate_inputs(source_sha: str, source_ref: str, build_key: str) -> None:
    if not SOURCE_SHA_RE.fullmatch(source_sha):
        raise ValueError("source_sha must be a full lowercase commit SHA")
    if not SOURCE_REF_RE.fullmatch(source_ref):
        raise ValueError("source_ref must be a GitHub pull-request head ref")
    if not re.fullmatch(r"sm90-amd64-[0-9a-f]{64}", build_key):
        raise ValueError("build_key must be a deterministic SM90 AMD64 SHA-256 key")


@app.function(
    image=build_image,
    secrets=[github_secret],
    volumes={CACHE_MOUNT: build_volume},
    cpu=(2.0, 4.0),
    memory=(16_384, 32_768),
    timeout=MAX_COMPILE_SECONDS,
    retries=0,
    max_containers=1,
    scaledown_window=60,
    gpu=None,
)
def compile_wheel(source_sha: str, source_ref: str, build_key: str) -> str:
    """Build one content-addressed wheel artifact and return its Volume path."""
    _validate_inputs(source_sha, source_ref, build_key)

    artifact_dir = CACHE_MOUNT / "artifacts" / build_key
    complete_marker = artifact_dir / "COMPLETE"
    if complete_marker.is_file():
        wheels = sorted(artifact_dir.glob("tensorrt_llm*.whl"))
        if len(wheels) == 1:
            return str(artifact_dir)
        raise RuntimeError(f"Completed artifact has {len(wheels)} TensorRT-LLM wheels")

    environment = os.environ.copy()
    environment.update(
        {
            "BUILD_KEY": build_key,
            "BUILD_PROTOCOL_VERSION": BUILD_PROTOCOL_VERSION,
            "CCACHE_DIR": str(CACHE_MOUNT / "ccache" / build_key),
            "CUDA_ARCHITECTURES": CUDA_ARCHITECTURES,
            "SOURCE_REF": source_ref,
            "SOURCE_SHA": source_sha,
        }
    )

    script = r"""
set -euo pipefail

source_dir=/tmp/TensorRT-LLM
build_root=/tmp/trtllm-build
artifact_dir="/cache/artifacts/${BUILD_KEY}"
artifact_tmp="/cache/artifacts/.${BUILD_KEY}.tmp"

rm -rf "$source_dir" "$build_root" "$artifact_tmp"
mkdir -p "$source_dir" "$build_root" "$CCACHE_DIR" "$artifact_tmp"

cd "$source_dir"
git init
git remote add origin https://github.com/NVIDIA/TensorRT-LLM.git
if [[ -n "${GITHUB_CLONE_TOKEN:-}" ]]; then
  export GIT_CONFIG_COUNT=1
  export GIT_CONFIG_KEY_0="url.https://x-access-token:${GITHUB_CLONE_TOKEN}@github.com/.insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/
fi
git fetch --depth=1 origin "$SOURCE_REF"
git checkout --detach FETCH_HEAD

actual=$(git rev-parse HEAD)
if [[ "$actual" != "$SOURCE_SHA" ]]; then
  echo "Checked out $actual instead of requested source $SOURCE_SHA" >&2
  exit 1
fi

git lfs install --local
git submodule sync --recursive
git submodule update --init --recursive
git lfs pull

version=$(python3 - <<'PY'
from pathlib import Path

scope = {}
exec(Path("tensorrt_llm/version.py").read_text(), scope)
print(scope["__version__"])
PY
)
python3 scripts/bump_version.py "$version"

export CCACHE_BASEDIR="$source_dir"
export CCACHE_NOHASHDIR=true
export TRTLLM_BUILD_ROOT="$build_root"
export TRTLLM_BUILD_SOURCE_COMMIT="$SOURCE_SHA"

ccache --set-config max_size=100G
ccache --set-config compression=true
ccache --set-config compiler_check=content
ccache --zero-stats || true
python3 scripts/build_wheel.py \
  --build_root "$build_root" \
  --out-of-tree \
  --clean \
  --use_ccache \
  --cuda_architectures "$CUDA_ARCHITECTURES" \
  --job_count 3
ccache --show-stats || true

mapfile -t wheels < <(find "$build_root" -type f -name 'tensorrt_llm*.whl' -print)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "Expected exactly one TensorRT-LLM wheel, found ${#wheels[@]}" >&2
  printf '%s\n' "${wheels[@]}" >&2
  exit 1
fi

cp "${wheels[0]}" "$artifact_tmp/"
wheel_name=$(basename "${wheels[0]}")
wheel_sha256=$(sha256sum "$artifact_tmp/$wheel_name" | awk '{print $1}')
{
  echo "build_key=$BUILD_KEY"
  echo "build_protocol_version=$BUILD_PROTOCOL_VERSION"
  echo "source_sha=$SOURCE_SHA"
  echo "source_ref=$SOURCE_REF"
  echo "devel_image=$DEVEL_IMAGE"
  echo "platform=linux/amd64"
  echo "cuda_architectures=$CUDA_ARCHITECTURES"
  echo "compiler_jobs=3"
  echo "tensorrt_llm_version=$version"
  echo "wheel_name=$wheel_name"
  echo "wheel_sha256=$wheel_sha256"
} > "$artifact_tmp/provenance.env"
touch "$artifact_tmp/COMPLETE"

rm -rf "$artifact_dir"
mv "$artifact_tmp" "$artifact_dir"
sync /cache
"""

    environment["DEVEL_IMAGE"] = DEVEL_IMAGE
    subprocess.run(["bash", "-lc", script], env=environment, check=True)
    if not complete_marker.is_file():
        raise RuntimeError("Compiler exited successfully without a COMPLETE marker")
    return str(artifact_dir)


@app.local_entrypoint()
def main(source_sha: str, source_ref: str, build_key: str) -> None:
    """Run or resume the bounded SM90 compilation."""
    _validate_inputs(source_sha, source_ref, build_key)
    artifact_path = compile_wheel.remote(source_sha, source_ref, build_key)
    print(f"MODAL_WHEEL_ARTIFACT={shlex.quote(artifact_path)}")
