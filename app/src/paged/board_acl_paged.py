#!/usr/bin/env python3
"""Direct SVP_ACL ctypes runtime for SS928V100 (EulerPi-A) with Paged MMZ KV Pool support.

Runs on the board's stdlib-only Python 3.10 (no numpy, no gcc required).
Supports:
  - Standard OM loading & execution
  - Arbitrary-size contiguous MMZ KV pool allocation (svp_acl_rt_malloc)
  - Dynamic input buffer rebinding (svp_acl_update_data_buffer) for paged pools
  - Zero-copy MMZ memoryview reads/writes for page_ctrl headers and KV rows
"""
from __future__ import annotations

import ctypes
import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

def _default_lib_dir() -> str:
    env_dir = os.environ.get("PICO_RUNTIME_LIB")
    if env_dir:
        return env_dir
    here = os.path.dirname(os.path.abspath(__file__))
    app_lib = os.path.normpath(os.path.join(here, "..", "..", "lib"))
    if os.path.isfile(os.path.join(app_lib, "libsvp_acl.so")):
        return app_lib
    return "/opt/pico-minicpm5/app/lib"


LIB_DIR = _default_lib_dir()
SVP_ACL_MEM_MALLOC_NORMAL_ONLY = 2


class SvpAclError(RuntimeError):
    pass


def _load_svp_acl(lib_dir: str = LIB_DIR) -> ctypes.CDLL:
    for name in ("libsecurec.so", "libprotobuf-c.so.1", "libsvp_aicpu.so", "libsvp_acl.so"):
        ctypes.CDLL(os.path.join(lib_dir, name), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(os.path.join(lib_dir, "libsvp_acl.so"), mode=ctypes.RTLD_GLOBAL)

    c_vp = ctypes.c_void_p
    c_sz = ctypes.c_size_t
    c_u32 = ctypes.c_uint32
    c_i32 = ctypes.c_int32

    lib.svp_acl_init.argtypes = [ctypes.c_char_p]
    lib.svp_acl_init.restype = c_i32
    lib.svp_acl_finalize.argtypes = []
    lib.svp_acl_finalize.restype = c_i32
    lib.svp_acl_rt_set_device.argtypes = [c_i32]
    lib.svp_acl_rt_set_device.restype = c_i32
    lib.svp_acl_rt_reset_device.argtypes = [c_i32]
    lib.svp_acl_rt_reset_device.restype = c_i32

    lib.svp_acl_rt_malloc.argtypes = [ctypes.POINTER(c_vp), c_sz, c_u32]
    lib.svp_acl_rt_malloc.restype = c_i32
    lib.svp_acl_rt_malloc_cached.argtypes = [ctypes.POINTER(c_vp), c_sz, c_u32]
    lib.svp_acl_rt_malloc_cached.restype = c_i32
    lib.svp_acl_rt_free.argtypes = [c_vp]
    lib.svp_acl_rt_free.restype = c_i32
    lib.svp_acl_rt_mem_flush.argtypes = [c_vp, c_sz]
    lib.svp_acl_rt_mem_flush.restype = c_i32
    lib.svp_acl_rt_mem_invalidate.argtypes = [c_vp, c_sz]
    lib.svp_acl_rt_mem_invalidate.restype = c_i32

    lib.svp_acl_mdl_load_from_mem.argtypes = [c_vp, c_sz, ctypes.POINTER(c_u32)]
    lib.svp_acl_mdl_load_from_mem.restype = c_i32
    lib.svp_acl_mdl_unload.argtypes = [c_u32]
    lib.svp_acl_mdl_unload.restype = c_i32

    lib.svp_acl_mdl_create_desc.argtypes = []
    lib.svp_acl_mdl_create_desc.restype = c_vp
    lib.svp_acl_mdl_destroy_desc.argtypes = [c_vp]
    lib.svp_acl_mdl_destroy_desc.restype = c_i32
    lib.svp_acl_mdl_get_desc.argtypes = [c_vp, c_u32]
    lib.svp_acl_mdl_get_desc.restype = c_i32

    lib.svp_acl_mdl_get_num_inputs.argtypes = [c_vp]
    lib.svp_acl_mdl_get_num_inputs.restype = c_sz
    lib.svp_acl_mdl_get_num_outputs.argtypes = [c_vp]
    lib.svp_acl_mdl_get_num_outputs.restype = c_sz
    lib.svp_acl_mdl_get_input_size_by_index.argtypes = [c_vp, c_sz]
    lib.svp_acl_mdl_get_input_size_by_index.restype = c_sz
    lib.svp_acl_mdl_get_output_size_by_index.argtypes = [c_vp, c_sz]
    lib.svp_acl_mdl_get_output_size_by_index.restype = c_sz
    lib.svp_acl_mdl_get_input_default_stride.argtypes = [c_vp, c_sz]
    lib.svp_acl_mdl_get_input_default_stride.restype = c_sz
    lib.svp_acl_mdl_get_output_default_stride.argtypes = [c_vp, c_sz]
    lib.svp_acl_mdl_get_output_default_stride.restype = c_sz

    lib.svp_acl_mdl_create_dataset.argtypes = []
    lib.svp_acl_mdl_create_dataset.restype = c_vp
    lib.svp_acl_mdl_destroy_dataset.argtypes = [c_vp]
    lib.svp_acl_mdl_destroy_dataset.restype = c_i32
    lib.svp_acl_mdl_add_dataset_buffer.argtypes = [c_vp, c_vp]
    lib.svp_acl_mdl_add_dataset_buffer.restype = c_i32
    lib.svp_acl_mdl_get_dataset_buffer.argtypes = [c_vp, c_sz]
    lib.svp_acl_mdl_get_dataset_buffer.restype = c_vp

    lib.svp_acl_create_data_buffer.argtypes = [c_vp, c_sz, c_sz]
    lib.svp_acl_create_data_buffer.restype = c_vp
    lib.svp_acl_destroy_data_buffer.argtypes = [c_vp]
    lib.svp_acl_destroy_data_buffer.restype = c_i32
    lib.svp_acl_update_data_buffer.argtypes = [c_vp, c_vp, c_sz, c_sz]
    lib.svp_acl_update_data_buffer.restype = c_i32

    lib.svp_acl_mdl_execute.argtypes = [c_u32, c_vp, c_vp]
    lib.svp_acl_mdl_execute.restype = c_i32
    return lib


def _check(ret: int, op: str):
    if ret != 0:
        raise SvpAclError(f"{op} failed: ret={ret} (0x{ret & 0xffffffff:08x})")


class MmzBuffer:
    """Contiguous MMZ buffer with direct Python memoryview access."""

    def __init__(self, lib: ctypes.CDLL, size: int, cached: bool = False, zero: bool = True):
        self.lib = lib
        self.size = int(size)
        self.cached = cached
        p = ctypes.c_void_p()
        if cached:
            _check(lib.svp_acl_rt_malloc_cached(ctypes.byref(p), self.size, SVP_ACL_MEM_MALLOC_NORMAL_ONLY),
                   f"malloc_cached({self.size})")
        else:
            _check(lib.svp_acl_rt_malloc(ctypes.byref(p), self.size, SVP_ACL_MEM_MALLOC_NORMAL_ONLY),
                   f"malloc({self.size})")
        self.ptr = p
        self.addr = int(p.value)
        self._arr = (ctypes.c_ubyte * self.size).from_address(self.addr)
        self.mv = memoryview(self._arr).cast("B")
        if zero:
            ctypes.memset(self.ptr, 0, self.size)
            if self.cached:
                self.flush()

    def write(self, offset: int, data: bytes | bytearray | memoryview):
        n = len(data)
        self.mv[offset : offset + n] = data

    def read(self, offset: int = 0, length: Optional[int] = None) -> bytes:
        if length is None:
            length = self.size - offset
        return bytes(self.mv[offset : offset + length])

    def flush(self, offset: int = 0, length: Optional[int] = None):
        if not self.cached:
            return
        if length is None:
            length = self.size - offset
        _check(self.lib.svp_acl_rt_mem_flush(ctypes.c_void_p(self.addr + offset), length), "mem_flush")

    def invalidate(self, offset: int = 0, length: Optional[int] = None):
        if not self.cached:
            return
        if length is None:
            length = self.size - offset
        _check(self.lib.svp_acl_rt_mem_invalidate(ctypes.c_void_p(self.addr + offset), length), "mem_invalidate")

    def free(self):
        if self.ptr and self.ptr.value:
            self.mv.release()
            self.lib.svp_acl_rt_free(self.ptr)
            self.ptr = ctypes.c_void_p(0)
            self.addr = 0


class SvpAclRuntime:
    def __init__(self, device_id: int = 0, lib_dir: str = LIB_DIR):
        self.lib = _load_svp_acl(lib_dir)
        self.device_id = device_id
        _check(self.lib.svp_acl_init(None), "svp_acl_init")
        _check(self.lib.svp_acl_rt_set_device(device_id), "svp_acl_rt_set_device")
        self._active = True

    def close(self):
        if self._active:
            self.lib.svp_acl_rt_reset_device(self.device_id)
            self.lib.svp_acl_finalize()
            self._active = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def alloc(self, size: int, cached: bool = False, zero: bool = True) -> MmzBuffer:
        return MmzBuffer(self.lib, size, cached=cached, zero=zero)

    def load_model(self, om_path: str, cached: bool = False) -> "LoadedModel":
        return LoadedModel(self.lib, om_path, cached=cached)


class LoadedModel:
    def __init__(self, lib: ctypes.CDLL, om_path: str, cached: bool = False):
        self.lib = lib
        self.cached = cached
        om_size = os.path.getsize(om_path)
        self.om_buf = MmzBuffer(lib, om_size, cached=cached, zero=False)
        chunk = 8 * 1024 * 1024
        with open(om_path, "rb") as f:
            off = 0
            while off < om_size:
                end = min(off + chunk, om_size)
                n = f.readinto(self.om_buf.mv[off:end])
                if not n:
                    raise IOError(f"Short read on {om_path} at {off}/{om_size}")
                off += n
        self.om_buf.flush()

        mid = ctypes.c_uint32()
        _check(lib.svp_acl_mdl_load_from_mem(self.om_buf.ptr, om_size, ctypes.byref(mid)),
               f"load_from_mem({om_path})")
        self.model_id = mid.value

        self.desc = lib.svp_acl_mdl_create_desc()
        _check(lib.svp_acl_mdl_get_desc(self.desc, self.model_id), "get_desc")

        self.num_inputs = lib.svp_acl_mdl_get_num_inputs(self.desc)
        self.num_outputs = lib.svp_acl_mdl_get_num_outputs(self.desc)
        self.in_sizes = [lib.svp_acl_mdl_get_input_size_by_index(self.desc, i) for i in range(self.num_inputs)]
        self.in_strides = [lib.svp_acl_mdl_get_input_default_stride(self.desc, i) for i in range(self.num_inputs)]
        self.out_sizes = [lib.svp_acl_mdl_get_output_size_by_index(self.desc, i) for i in range(self.num_outputs)]
        self.out_strides = [lib.svp_acl_mdl_get_output_default_stride(self.desc, i) for i in range(self.num_outputs)]

        self.in_ds = lib.svp_acl_mdl_create_dataset()
        self.out_ds = lib.svp_acl_mdl_create_dataset()
        self.in_bufs: List[MmzBuffer] = []
        self.in_dbufs: List[ctypes.c_void_p] = []
        self.out_bufs: List[MmzBuffer] = []
        self.out_dbufs: List[ctypes.c_void_p] = []

        for i in range(self.num_inputs):
            b = MmzBuffer(lib, self.in_sizes[i], cached=cached)
            db = lib.svp_acl_create_data_buffer(b.ptr, self.in_sizes[i], self.in_strides[i])
            _check(lib.svp_acl_mdl_add_dataset_buffer(self.in_ds, db), f"add_in_buf[{i}]")
            self.in_bufs.append(b)
            self.in_dbufs.append(db)

        for i in range(self.num_outputs):
            b = MmzBuffer(lib, self.out_sizes[i], cached=cached)
            db = lib.svp_acl_create_data_buffer(b.ptr, self.out_sizes[i], self.out_strides[i])
            _check(lib.svp_acl_mdl_add_dataset_buffer(self.out_ds, db), f"add_out_buf[{i}]")
            self.out_bufs.append(b)
            self.out_dbufs.append(db)

        self._external_overrides: Dict[int, MmzBuffer] = {}
        self._external_out_overrides: Dict[int, MmzBuffer] = {}

    def rebind_input(self, index: int, buf: MmzBuffer, keep_declared_size: bool = True):
        """Rebind input dataset slot `index` to an external MMZ buffer (e.g., large KV pool).

        We pass the model's declared input size & stride so SVP_ACL descriptor checks pass,
        while the underlying contiguous physical MMZ region spans `buf.size` bytes!
        """
        sz = self.in_sizes[index] if keep_declared_size else buf.size
        _check(
            self.lib.svp_acl_update_data_buffer(self.in_dbufs[index], buf.ptr, sz, self.in_strides[index]),
            f"update_data_buffer(in[{index}])",
        )
        self._external_overrides[index] = buf

    def rebind_output(self, index: int, buf: MmzBuffer, keep_declared_size: bool = True):
        """Rebind output dataset slot `index` to an external MMZ buffer (e.g., B=16 outputs)."""
        sz = self.out_sizes[index] if keep_declared_size else buf.size
        _check(
            self.lib.svp_acl_update_data_buffer(self.out_dbufs[index], buf.ptr, sz, self.out_strides[index]),
            f"update_data_buffer(out[{index}])",
        )
        self._external_out_overrides[index] = buf

    def write_input(self, index: int, data: bytes | bytearray | memoryview, offset: int = 0):
        buf = self._external_overrides.get(index, self.in_bufs[index])
        buf.write(offset, data)
        buf.flush(offset, len(data))

    def execute(self, flush_inputs: bool = False) -> float:
        if flush_inputs and self.cached:
            for i, b in enumerate(self.in_bufs):
                if i not in self._external_overrides:
                    b.flush()
        t0 = time.perf_counter()
        _check(self.lib.svp_acl_mdl_execute(self.model_id, self.in_ds, self.out_ds), "svp_acl_mdl_execute")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if self.cached:
            for i, b in enumerate(self.out_bufs):
                self._external_out_overrides.get(i, b).invalidate()
        return dt_ms

    def read_output(self, index: int) -> bytes:
        return self._external_out_overrides.get(index, self.out_bufs[index]).read()

    def unload(self):
        for db in self.in_dbufs:
            self.lib.svp_acl_destroy_data_buffer(db)
        for db in self.out_dbufs:
            self.lib.svp_acl_destroy_data_buffer(db)
        self.lib.svp_acl_mdl_destroy_dataset(self.in_ds)
        self.lib.svp_acl_mdl_destroy_dataset(self.out_ds)
        for b in self.in_bufs:
            b.free()
        for b in self.out_bufs:
            b.free()
        self.lib.svp_acl_mdl_destroy_desc(self.desc)
        self.lib.svp_acl_mdl_unload(self.model_id)
        self.om_buf.free()
