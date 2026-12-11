#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# MiniCPM5-1B Native-S8 PagedAttention (4K-16K+) + B32 Prefill + 1-Layer EAGLE-NPU board launcher.
set -eu

APP_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=${PICO_MINICPM5_ROOT:-$(dirname "$APP_DIR")}

if [ -z "${TERMINFO:-}" ] && [ -d "$ROOT/venv/share/terminfo" ]; then
  TERMINFO=$ROOT/venv/share/terminfo
  export TERMINFO
fi

if [ ! -e /dev/svp_npu ] && [ -x "$APP_DIR/prepare_npu.sh" ] && [ -d /opt/ko/svp_npu ]; then
  "$APP_DIR/prepare_npu.sh"
fi

if [ -n "${PICO_RUNTIME_LIB:-}" ]; then
  LIB=$PICO_RUNTIME_LIB
elif [ -e "$APP_DIR/lib/libsvp_acl.so" ]; then
  LIB=$APP_DIR/lib
elif [ -e /opt/pico-minicpm5/app/lib/libsvp_acl.so ]; then
  LIB=/opt/pico-minicpm5/app/lib
else
  LIB=$APP_DIR/lib
fi

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN=$PYTHON
elif [ -x "$ROOT/venv/bin/python" ]; then
  PYTHON_BIN=$ROOT/venv/bin/python
else
  PYTHON_BIN=python3
fi

if [ -z "${PICO_PAGED_MODELS:-}" ]; then
  if [ -d "$ROOT/models/paged" ]; then
    PICO_PAGED_MODELS="$ROOT/models/paged"
  elif [ -f "$ROOT/models/decode_paged16k_s8.om" ]; then
    PICO_PAGED_MODELS="$ROOT/models"
  else
    PICO_PAGED_MODELS="/opt/pico-minicpm5-paged/models"
  fi
fi

if [ -z "${PICO_FAST_SPEC_LIB:-}" ] && [ -f "$APP_DIR/bin/libfast_spec.so" ]; then
  PICO_FAST_SPEC_LIB="$APP_DIR/bin/libfast_spec.so"
  export PICO_FAST_SPEC_LIB
fi

export PICO_MINICPM5_ROOT="$ROOT"
export PICO_PAGED_MODELS
export PICO_RUNTIME_LIB="$LIB"
export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$APP_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" -m paged.minicpm5_s8_engine "$@"
