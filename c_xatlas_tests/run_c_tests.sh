#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WS_ROOT}"

INC_DIR="${WS_ROOT}/crates/brigalow-ffi/include"
TARGET_TRIPLE="${CARGO_BUILD_TARGET:-}"
TARGET_TAG="${TARGET_TRIPLE:-host}"
TMP_BIN="$(mktemp -d)"
trap 'rm -rf "${TMP_BIN}"' EXIT

CC_BIN="${CC:-cc}"
CXX_BIN="${CXX:-c++}"
RUNNER_CMD="${TARGET_RUNNER:-}"
XATLAS_UPSTREAM_ST_CPP="${XATLAS_UPSTREAM_ST_CPP:-${WS_ROOT}/cpp_xatlas_oracle/xatlas_st.cpp}"

link_libs_for() {
  local key="$1"
  case "${key}" in
    *android*) echo "-lm -ldl" ;;
    *apple-darwin*|*apple-ios*|Darwin*) echo "-lpthread -lm" ;;
    *windows-gnu*|MINGW*|MSYS*|CYGWIN*) echo "-lpthread -lm -lws2_32 -luserenv -lntdll -lbcrypt -lsynchronization" ;;
    *) echo "-lm -lpthread -ldl" ;;
  esac
}

run_single_target() {
  local label="$1"
  local triple="$2"
  local cc_cmd="$3"
  local cxx_cmd="$4"
  local cflags="$5"
  local cxxflags="$6"
  local runner="$7"
  local tdir="${CARGO_TARGET_DIR:-${WS_ROOT}/target}"
  local lib_path

  echo "=== [${label}] Building brigalow-ffi (${triple:-host}) ==="
  if [[ -n "${triple}" ]]; then
    cargo build --release -p brigalow-ffi --target "${triple}" --manifest-path "${WS_ROOT}/Cargo.toml"
    lib_path="${tdir}/${triple}/release/libbrigalow_ffi.a"
    if [[ ! -f "${lib_path}" && -f "${tdir}/${triple}/release/brigalow_ffi.lib" ]]; then
      lib_path="${tdir}/${triple}/release/brigalow_ffi.lib"
    fi
  else
    cargo build --release -p brigalow-ffi --manifest-path "${WS_ROOT}/Cargo.toml"
    lib_path="${tdir}/release/libbrigalow_ffi.a"
    if [[ ! -f "${lib_path}" && -f "${tdir}/release/brigalow_ffi.lib" ]]; then
      lib_path="${tdir}/release/brigalow_ffi.lib"
    fi
  fi

  local llibs
  llibs="$(link_libs_for "${triple:-$(uname -s)}")"

  echo "=== [${label}] Pure C11 xatlas_c.h ABI Test ==="
  ${cc_cmd} -std=c11 -O2 -Wall -Wextra -Werror ${cflags} -I"${INC_DIR}" \
    "${SCRIPT_DIR}/test_pure_c99_abi.c" "${lib_path}" ${llibs} -o "${TMP_BIN}/c99_${label}"
  if [[ "${COMPILE_ONLY:-0}" != "1" ]]; then
    ${runner} "${TMP_BIN}/c99_${label}"
  fi

  if [[ -f "${XATLAS_UPSTREAM_ST_CPP}" && "${SKIP_CPP_PARITY:-0}" != "1" ]]; then
    local up_inc
    up_inc="$(dirname "${XATLAS_UPSTREAM_ST_CPP}")"
    echo "=== [${label}] Upstream C++ jpcy/xatlas Differential Parity ==="
    ${cxx_cmd} -std=c++11 -O2 -ffp-contract=off -DXA_MULTITHREADED=0 -DXATLAS_C_API=0 -DNDEBUG ${cxxflags} \
      -I"${up_inc}" "${SCRIPT_DIR}/test_upstream_xatlas_parity.cpp" "${XATLAS_UPSTREAM_ST_CPP}" "${lib_path}" \
      ${llibs} -o "${TMP_BIN}/diff_${label}"
    if [[ "${COMPILE_ONLY:-0}" != "1" ]]; then
      ${runner} "${TMP_BIN}/diff_${label}"
    fi
  fi
}

if [[ -n "${TARGET_TRIPLE}" ]]; then
  run_single_target "${TARGET_TAG}" "${TARGET_TRIPLE}" "${CC_BIN}" "${CXX_BIN}" "${EXTRA_CFLAGS:-}" "${EXTRA_CXXFLAGS:-}" "${RUNNER_CMD}"
else
  HOST_OS="$(uname -s)"
  HOST_ARCH="$(uname -m)"
  run_single_target "native" "" "${CC_BIN}" "${CXX_BIN}" "${EXTRA_CFLAGS:-}" "${EXTRA_CXXFLAGS:-}" "${RUNNER_CMD}"

  # Linux x86_64 extended multi-ISA + sanitizer matrix when cross tools are present
  if [[ "${HOST_OS}" == "Linux" && "${HOST_ARCH}" == "x86_64" && -z "${EXTRA_CFLAGS:-}" ]]; then
    if rustup target list --installed 2>/dev/null | grep -q "^x86_64-unknown-linux-gnu$" || [[ -d "$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu" ]]; then
      RUSTFLAGS="-C target-cpu=x86-64" run_single_target "sse2" "x86_64-unknown-linux-gnu" "gcc" "g++" "-march=x86-64" "-march=x86-64" ""
    fi
    if command -v clang >/dev/null 2>&1 && command -v clang++ >/dev/null 2>&1; then
      ASAN_OPTIONS=detect_leaks=0 run_single_target "asan" "" "clang" "clang++" "-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" "-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" ""
    fi
    if command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 && command -v qemu-aarch64 >/dev/null 2>&1 && [[ -d "$(rustc --print sysroot)/lib/rustlib/aarch64-unknown-linux-gnu" ]]; then
      CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
        run_single_target "arm64" "aarch64-unknown-linux-gnu" "aarch64-linux-gnu-gcc" "aarch64-linux-gnu-g++" "" "" "qemu-aarch64 -L /usr/aarch64-linux-gnu"
    fi
  fi
fi

echo "=== ALL C11 & UPSTREAM C++ XATLAS CHECKS PASSED ==="
