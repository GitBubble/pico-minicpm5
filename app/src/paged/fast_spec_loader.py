#!/usr/bin/env python3
"""Optional Cortex-A55 C Accelerator (`libfast_spec.so`) ctypes loader with 100% Python fallback."""
from __future__ import annotations

import ctypes
import os
from typing import Optional

_LIB: Optional[ctypes.CDLL] = None
_LOADED: bool = False


def get_fast_spec() -> Optional[ctypes.CDLL]:
    """Load `libfast_spec.so` from env override, `app/bin/`, module dir, or `/opt/pico-minicpm5-paged/app/`."""
    global _LIB, _LOADED
    if _LOADED:
        return _LIB
    _LOADED = True
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    env_lib = os.environ.get("PICO_FAST_SPEC_LIB")
    if env_lib:
        candidates.append(env_lib)
    candidates.extend([
        os.path.normpath(os.path.join(here, "..", "..", "bin", "libfast_spec.so")),
        os.path.join(here, "libfast_spec.so"),
        os.path.normpath(os.path.join(here, "..", "..", "lib", "libfast_spec.so")),
        "/opt/pico-minicpm5-paged/app/libfast_spec.so",
    ])
    for path in candidates:
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                c_vp = ctypes.c_void_p
                c_i32 = ctypes.c_int32
                c_u32 = ctypes.c_uint32
                c_f32p = ctypes.POINTER(ctypes.c_float)
                c_i32p = ctypes.POINTER(ctypes.c_int32)
                c_u32p = ctypes.POINTER(ctypes.c_uint32)
                c_i16p = ctypes.POINTER(ctypes.c_int16)
                c_u8p = ctypes.POINTER(ctypes.c_uint8)

                lib.fast_copy_u64.argtypes = [c_vp, c_vp, c_u32]
                lib.fast_copy_u64.restype = None

                lib.fast_b8_argmax.argtypes = [c_vp, c_i32, c_i32p]
                lib.fast_b8_argmax.restype = None

                lib.fast_b8_find_win_blocks.argtypes = [c_vp, c_i32, c_i32p, c_i32p]
                lib.fast_b8_find_win_blocks.restype = None

                lib.fast_b8_scan_win_blocks.argtypes = [c_vp, c_i32, c_i32p, c_i32p, c_i32p]
                lib.fast_b8_scan_win_blocks.restype = None

                lib.fast_30k_topk.argtypes = [
                    c_vp, c_u32p, c_i32, c_i32, c_i32, c_i32,
                    c_i32p, c_i32p, c_i32p, c_i16p, c_u8p, c_i32p,
                ]
                lib.fast_30k_topk.restype = None

                lib.fast_write_rope_multi.argtypes = [c_vp, c_u32p, c_i32, c_f32p, c_f32p]
                lib.fast_write_rope_multi.restype = None

                lib.fast_fill_mask_row.argtypes = [c_vp, c_i32, c_i32p, c_i32]
                lib.fast_fill_mask_row.restype = None

                lib.fast_unpack_f16_to_c4.argtypes = [c_vp, c_vp]
                lib.fast_unpack_f16_to_c4.restype = None

                lib.fast_scatter_kv_1l.argtypes = [c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_u32, c_u32]
                lib.fast_scatter_kv_1l.restype = None

                lib.fast_scatter_kv_24l_tree.argtypes = [c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_i32p, c_i32]
                lib.fast_scatter_kv_24l_tree.restype = None

                if hasattr(lib, "fast_scatter_kv_24l_chunk"):
                    lib.fast_scatter_kv_24l_chunk.argtypes = [
                        c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_u32, c_u32,
                    ]
                    lib.fast_scatter_kv_24l_chunk.restype = None

                if hasattr(lib, "fast_copy_kv_24l"):
                    lib.fast_copy_kv_24l.argtypes = [c_vp, c_vp, c_u32, c_u32, c_u32]
                    lib.fast_copy_kv_24l.restype = None

                if hasattr(lib, "fast_copy_kv_1l"):
                    lib.fast_copy_kv_1l.argtypes = [c_vp, c_vp, c_u32, c_u32, c_u32]
                    lib.fast_copy_kv_1l.restype = None

                _LIB = lib
                return _LIB
            except OSError:
                continue
    return None
