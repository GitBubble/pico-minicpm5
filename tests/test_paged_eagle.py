from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
APP_SRC = PROJECT / "app" / "src"
EXPERIMENTAL = PROJECT / "experimental"

for _path in (APP_SRC, EXPERIMENTAL):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_LOCAL_LEAK = re.compile(r"/(?:Users|Volumes|home|root)/|(?<![A-Za-z0-9_.])(?:\d{1,3}\.){3}\d{1,3}")


class _FakeMmzBuffer:
    def __init__(self, size: int, zero: bool = False):
        self.size = size
        self._buf = bytearray(size)
        self.mv = memoryview(self._buf)
        self.addr = 0
        self.freed = False

    def write(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        raw = memoryview(data)
        self._buf[offset : offset + len(raw)] = raw

    def read(self, offset: int, length: int) -> bytes:
        return bytes(self._buf[offset : offset + length])

    def free(self) -> None:
        self.freed = True


class _FakeModel:
    def __init__(self) -> None:
        self.inputs: dict[int, _FakeMmzBuffer] = {}
        self.outputs: dict[int, _FakeMmzBuffer] = {}
        self.unloaded = False

    def rebind_input(self, idx: int, buf: _FakeMmzBuffer) -> None:
        self.inputs[idx] = buf

    def rebind_output(self, idx: int, buf: _FakeMmzBuffer) -> None:
        self.outputs[idx] = buf

    def execute(self) -> None:
        pass

    def unload(self) -> None:
        self.unloaded = True


class _FakeSvpRuntime:
    def alloc(self, size: int, zero: bool = False, cached: bool = False) -> _FakeMmzBuffer:
        return _FakeMmzBuffer(size, zero=zero)

    def load_model(self, path: str) -> _FakeModel:
        return _FakeModel()


def test_paged_kv_pool_s8_prefix_cache_eviction_and_zero_leak() -> None:
    from paged.paged_kv_manager import (
        K_POOL_HDR_BYTES,
        PAGE_SLOTS,
        PagedKVPoolS8,
        PagedSession,
        _ZERO_HASH,
        compute_page_hash,
        quantize_f32_kv_to_s8,
    )

    rt = _FakeSvpRuntime()
    pool = PagedKVPoolS8(rt, max_pages=4)
    assert pool.stats()["free_pages"] == 4

    # Allocate & scatter single token + chunk + tree path
    pid0 = pool.alloc_page()
    k_s8 = bytes([17]) * 6144
    v_s8 = bytes([29]) * 6144
    pool.scatter_token_kv_s8(pid0, 0, k_s8, v_s8)
    assert pool.pages[pid0].token_count == 1
    assert pool.k_pool.mv[K_POOL_HDR_BYTES : K_POOL_HDR_BYTES + 128].tobytes() == bytes([17]) * 128

    k_chunk = memoryview(bytearray([33] * (48 * 8 * 128)))
    v_chunk = memoryview(bytearray([44] * (48 * 8 * 128)))
    pool.scatter_chunk_kv_s8(pid0, 1, k_chunk, v_chunk, stride_toks=8, accept_toks=3)
    assert pool.pages[pid0].token_count == 4

    pool.scatter_tree_path_kv_s8(pid0, 4, k_chunk, v_chunk, stride_toks=8, path_slots=[0, 2])
    assert pool.pages[pid0].token_count == 6

    # Seal page & verify chained SHA-256 prefix-cache hit
    toks_p0 = list(range(100, 100 + PAGE_SLOTS))
    h0 = compute_page_hash(_ZERO_HASH, toks_p0)
    h0_repeat = compute_page_hash(_ZERO_HASH, toks_p0)
    assert h0 == h0_repeat and len(h0) == 32

    canonical, sealed_hash, dedup = pool.seal_page(pid0, _ZERO_HASH, toks_p0)
    assert canonical == pid0 and sealed_hash == h0 and dedup is False
    matched_pids, matched_hashes, matched_toks = pool.match_prefix_pages(toks_p0 + [999, 1000])
    assert matched_pids == [pid0]
    assert matched_hashes == [h0]
    assert matched_toks == PAGE_SLOTS

    # Quantization helper round-trip range check
    f32_raw = struct.pack("<6144f", *([0.0, 1.0, -1.0] + [0.0] * 6141))
    q_bytes = quantize_f32_kv_to_s8(f32_raw, [10.0] * 24)
    assert len(q_bytes) == 6144
    assert struct.unpack_from("<3b", q_bytes, 0) == (0, 10, -10)

    # Sliding-window eviction preserves sink page and reclaims middle pages
    pid1 = pool.alloc_page()
    pid2 = pool.alloc_page()
    sess = PagedSession(
        session_id="s1",
        page_table=[pid0, pid1, pid2],
        tail_len=10,
        next_pos=2 * PAGE_SLOTS + 10,
    )
    evicted = pool.evict_session_sliding_window(sess, max_active_pages=2, sink_pages=1)
    assert evicted == 1
    assert sess.page_table == [pid0, pid2]

    # Release matched + session pages -> 100% zero leak
    for p in matched_pids:
        pool.release_page(p)
    pool.release_session(sess)
    # Note: sealed pid0 stays cached with refcount=0 so it is immediately reclaimable
    assert pool.pages[pid0].refcount == 0
    assert pool.stats()["active_pages_in_use"] == 0
    assert pool.stats()["cached_prefix_idle_pages"] == 1
    pool.free()


def test_eagle_paged_kv_pool_s8_scatter_and_activate() -> None:
    from paged.paged_kv_manager import EaglePagedKVPoolS8, K_POOL_HDR_BYTES

    rt = _FakeSvpRuntime()
    pool = EaglePagedKVPoolS8(rt, max_pages=3)
    pid = pool.alloc_page()
    k_chunk = memoryview(bytearray([51] * (2 * 8 * 128)))
    v_chunk = memoryview(bytearray([62] * (2 * 8 * 128)))
    pool.scatter_chunk_kv_s8(pid, 0, k_chunk, v_chunk, stride_toks=8, accept_toks=2)
    assert pool.pages[pid].token_count == 2
    assert pool.k_pool.mv[K_POOL_HDR_BYTES : K_POOL_HDR_BYTES + 256].tobytes() == bytes([51]) * 256

    pool.activate_page_table([pid])
    active_pages, stride_1l, first_pid = struct.unpack_from("<3I", pool.k_pool.mv, 0)
    assert active_pages == 1
    assert stride_1l > 0
    assert first_pid == pid
    pool.release_page(pid)
    assert pool.stats()["active_pages_in_use"] == 0
    pool.free()


def test_prompt_lookup_drafter_multigram() -> None:
    from paged.speculative_decoder import PromptLookupDrafter

    d = PromptLookupDrafter(gram_sizes=(5, 4, 3, 2), max_draft=4, min_draft=2)
    d.extend([10, 20, 30, 40, 50, 60, 70, 80, 99, 20, 30, 40])
    # Exact 3-gram suffix [20, 30, 40] -> drafts [50, 60, 70, 80]
    assert d.draft(max_k=4) == [50, 60, 70, 80]
    # Unseen suffix -> empty draft (zero wasted verification)
    d.extend([991, 992, 993])
    assert d.draft(max_k=4) == []
    d.reset()
    assert d.draft(max_k=4) == []


def test_head_draft_30k_q8_blockmax_and_lut_mapping(tmp_path: Path) -> None:
    from paged.speculative_decoder import HEAD_S16_LOGIT_SCALE, HeadDraft30kExecutor

    v_draft = 30720
    lut = [i * 3 + 7 for i in range(v_draft)]
    vocab_bin = tmp_path / "draft_vocab_ids_30720.bin"
    vocab_bin.write_bytes(struct.pack(f"<{v_draft}I", *lut))

    rt = _FakeSvpRuntime()
    ex = HeadDraft30kExecutor(rt, head_draft_om="unused.om", vocab_ids_bin=str(vocab_bin), batch_b=4)
    # Force pure-Python path on host
    ex._c_lib = None

    # Populate row 0: put clear top-2 peaks in block 5 (idx 5120+13) and block 12 (idx 12288+77)
    out = ex.out0._buf
    n_blocks = v_draft // 1024
    # Fill all block-max headers with low Q8 value (-2000)
    for b in range(n_blocks):
        struct.pack_into("<h", out, b * 32, -2000)
    # Fill all logits in row 0 with -500
    row0_off = ex.bmax_hdr_bytes
    struct.pack_into(f"<{v_draft}h", out, row0_off, *([-500] * v_draft))

    idx_top1 = 5 * 1024 + 13
    idx_top2 = 12 * 1024 + 77
    s16_top1 = 220
    s16_top2 = 195
    struct.pack_into("<h", out, row0_off + idx_top1 * 2, s16_top1)
    struct.pack_into("<h", out, row0_off + idx_top2 * 2, s16_top2)
    q8_top1 = int(round((s16_top1 * HEAD_S16_LOGIT_SCALE - 14.297) * 256.0))
    q8_top2 = int(round((s16_top2 * HEAD_S16_LOGIT_SCALE - 14.297) * 256.0))
    struct.pack_into("<h", out, 5 * 32, q8_top1)
    struct.pack_into("<h", out, 12 * 32, q8_top2)

    res = ex._extract_topk_probs(k=1, top_ns=[2])
    top_ids, top_probs = res[0]
    assert top_ids == [lut[idx_top1], lut[idx_top2]]
    assert 0.0 < top_probs[1] < top_probs[0] < 1.0
    ex.close()


def test_pico_isa_rules_om_container_and_w4_plut_packer() -> None:
    from zero_atc_compiler import om_container, pico_a16w4_plut_packer as w4p, pico_isa as P

    # 1. Parity & branch bit63 hardware laws
    mov = P.w_mov_imm(3, 0x12345678)
    assert bin(mov).count("1") % 2 == 0
    assert (P.w_jmp(0x80) >> 63) == 0
    assert (P.w_jc(0x80) >> 63) == 1
    assert (P.w_jnc(0x80) >> 63) == 1

    # 2. AsmBuilder label fixup + 64-bit MMZ carry add + branch relocation
    asm = P.AsmBuilder(base_word=10)
    asm.label("entry")
    asm.emit_add64_spr15_19(0x100, 0x104, x_off=5, x_lo=6, x_hi=7, x_base=8, tag="t0")
    asm.jmp("entry")
    asm.pad_even()
    words = asm.finish()
    assert len(words) % 2 == 0
    # Relocate slice +100 words and verify jmp target shifted by +100*8 bytes
    reloc = P.relocate_slice(words, old_start=10, new_start=110)
    jmp_words = [w for w in reloc if (w & 0x7F) == 0x24]
    assert len(jmp_words) == 1
    assert ((jmp_words[0] >> 31) & 0xFFFFFFFF) == 110 * P.WORD

    # 3. Minimal OM container header packing
    om = om_container.build_om(b"\x00" * 32, b"\x21\x00\x00\x00\x00\x00\x00\x00" * 2, b"\x00" * 16, 4096)
    magic, _crc, model_size, param_size, param_offset, tmp_buf, rsv1, _rsv2 = struct.unpack_from("<8I", om, 0)
    assert magic == om_container.PICO_MAGIC_LE
    assert model_size == len(om) == rsv1
    assert param_offset == om_container.HEADER_SIZE
    assert param_size == 48
    assert tmp_buf == 4096

    # 4. A16W4-PLUT tile32 pack / decode round-trip
    plut = np.array([-127, -74, -49, -33, -22, -14, -8, -2, 3, 9, 15, 23, 34, 48, 70, 111], dtype=np.int8)
    k, n = 64, 16
    codes = (np.arange(k * n, dtype=np.uint8) % 16).reshape(k, n)
    req_bits = w4p.fp16_values_to_bits(np.full(n, 0.25, dtype=np.float64))
    sentinel_tail = np.tile(np.frombuffer(struct.pack("<2I", 0, 0x7FFFFFFF), dtype=np.uint8), (n, 1))
    packed = w4p.pack_u4i_row(
        codes=codes,
        plut=plut,
        input_zero_point=0,
        original_requant_bits=req_bits,
        b_scale=np.full(n, 0.5, dtype=np.float64),
        original_scale=np.ones(n, dtype=np.float64),
        record_tail=sentinel_tail,
        chunk_widths=(n,),
    )
    assert len(packed.payload) == n * (16 + k // 2)
    decoded = w4p.decode_u4i_row(packed.payload, k=k, chunk_widths=(n,))
    assert np.array_equal(decoded.values, codes)


def test_shipped_fast_spec_binary_and_launcher_and_c_syntax() -> None:
    from pico_minicpm5.release.source import source_files

    so_path = PROJECT / "app" / "bin" / "libfast_spec.so"
    data = so_path.read_bytes()
    assert data[:4] == b"\x7fELF"
    assert struct.unpack_from("<H", data, 18)[0] == 183  # EM_AARCH64
    digest = hashlib.sha256(data).hexdigest()
    bin_sums = (PROJECT / "app" / "bin" / "SHA256SUMS").read_text(encoding="utf-8")
    assert f"{digest}  libfast_spec.so" in bin_sums

    # Must be excluded from source release tarball (app/bin/ is owned by runtime archive)
    names = {path.relative_to(PROJECT).as_posix() for path in source_files(PROJECT)}
    assert "app/bin/libfast_spec.so" not in names
    assert "app/native/fast_spec.c" in names
    assert "app/paged_chat.sh" in names

    # POSIX shell syntax check on board launcher
    subprocess.run(["sh", "-n", str(PROJECT / "app" / "paged_chat.sh")], check=True)

    # C11 freestanding AArch64 syntax check when clang is present (fast_spec.c uses ARM __fp16)
    clang = shutil.which("clang")
    if clang:
        subprocess.run(
            [
                clang, "--target=aarch64-linux-gnu", "-std=c11", "-O2",
                "-ffreestanding", "-fno-builtin", "-Wall", "-Wextra", "-Werror",
                "-fsyntax-only",
                str(PROJECT / "app" / "native" / "fast_spec.c"),
            ],
            check=True,
        )


def test_paged_eagle_manifest_checksums_and_evidence_hygiene() -> None:
    rel_dir = PROJECT / "release" / "paged-eagle"
    manifest = json.loads((rel_dir / "paged-eagle-manifest.v1.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "pico.minicpm5.paged-eagle-manifest.v1"

    sums_lines = [
        line.strip().split()
        for line in (rel_dir / "SHA256SUMS.paged-eagle").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sums_map = {name: digest for digest, name in sums_lines}
    assert len(sums_map) == len(manifest["assets"])
    for asset in manifest["assets"]:
        assert sums_map[asset["name"]] == asset["sha256"]
        assert asset["bytes"] > 0

    # Zero private path or LAN IP leaks in any published JSON/doc under release/paged-eagle
    for p in rel_dir.iterdir():
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            assert _LOCAL_LEAK.search(text) is None, f"local path/IP leak in {p.name}"

    # Verify ALL published JSONs parse cleanly (zero ANSI/BOM garbage)
    for jp in sorted(rel_dir.glob("*.json")):
        parsed = json.loads(jp.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and parsed, f"empty or non-dict JSON: {jp.name}"


def test_eagle1l_ttt_equivalence_when_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    from eagle_train.eagle_model import Eagle1LayerDrafter

    torch.manual_seed(0)
    model = Eagle1LayerDrafter().eval()
    assert sum(p.numel() for p in model.parameters()) == 33_036_288

    S, K = 8, 4
    h_seq = torch.randn(1, S, 1536) * 0.5
    e_seq = torch.randn(1, S, 1536) * 0.05
    with torch.no_grad():
        ttt_outs = model.forward_ttt(h_seq, e_seq, k_steps=K)
        # Verify anchor p=2 sequential KV rollout matches ttt_outs[k][:, p+k, :]
        p = 2
        k_cache = v_cache = None
        h_in = h_seq[:, : p + 1, :]
        e_in = e_seq[:, : p + 1, :]
        pos0 = torch.arange(p + 1, dtype=torch.long)
        h_step, k_new, v_new = model.forward_kv(h_in, e_in, pos0)
        k_cache, v_cache = k_new, v_new
        assert (h_step[:, -1, :] - ttt_outs[0][:, p, :]).abs().max().item() < 1e-4
        h_cur = h_step[:, -1:, :]
        for k in range(1, K):
            pos_k = torch.tensor([p + k], dtype=torch.long)
            h_cur, k_k, v_k = model.forward_kv(
                h_cur, e_seq[:, p + k : p + k + 1, :], pos_k, k_cache=k_cache, v_cache=v_cache
            )
            k_cache = torch.cat([k_cache, k_k], dim=2)
            v_cache = torch.cat([v_cache, v_k], dim=2)
            diff = (h_cur[:, 0, :] - ttt_outs[k][:, p + k, :]).abs().max().item()
            assert diff < 1e-4, f"TTT vs sequential mismatch at k={k}: {diff}"
