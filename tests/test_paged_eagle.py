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

    def execute(self) -> float:
        return 0.0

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


def test_eagle_and_target_copy_page_kv_exact_and_bounds() -> None:
    from paged.paged_kv_manager import (
        CH_STRIDE_BYTES_S8,
        EaglePagedKVPoolS8,
        K_POOL_HDR_BYTES,
        PAGE_SLOTS,
        PAGE_STRIDE_1L_S8,
        PAGE_STRIDE_24_S8,
        PagedKVPoolS8,
    )

    rt = _FakeSvpRuntime()
    # 1) 24-layer S8 pool copy_page_kv
    pool24 = PagedKVPoolS8(rt, max_pages=3)
    p0 = pool24.alloc_page()
    p1 = pool24.alloc_page()
    pool24.scatter_chunk_kv_s8(
        p0, 0,
        memoryview(bytearray([0x3A] * (48 * 8 * 128))),
        memoryview(bytearray([0x5C] * (48 * 8 * 128))),
        stride_toks=8, accept_toks=6,
    )
    assert pool24.pages[p0].token_count == 6
    with pytest.raises(ValueError):
        pool24.copy_page_kv(p0, p1, valid_slots=7)
    pool24.copy_page_kv(p0, p1, valid_slots=6)
    assert pool24.pages[p1].token_count == 6
    for ch in (0, 23, 47):
        off = ch * CH_STRIDE_BYTES_S8
        k_s = K_POOL_HDR_BYTES + p0 * PAGE_STRIDE_24_S8 + off
        k_d = K_POOL_HDR_BYTES + p1 * PAGE_STRIDE_24_S8 + off
        assert pool24.k_pool.mv[k_d : k_d + 6 * 128].tobytes() == pool24.k_pool.mv[k_s : k_s + 6 * 128].tobytes()
        assert pool24.k_pool.mv[k_d : k_d + 128].tobytes() == bytes([0x3A]) * 128

    # 2) 1-layer EAGLE S8 pool copy_page_kv (previously inherited broken 24L FP16 base method!)
    epool = EaglePagedKVPoolS8(rt, max_pages=3)
    ep0 = epool.alloc_page()
    ep1 = epool.alloc_page()
    epool.scatter_chunk_kv_s8(
        ep0, 0,
        memoryview(bytearray([0x2B] * (2 * 8 * 128))),
        memoryview(bytearray([0x6D] * (2 * 8 * 128))),
        stride_toks=8, accept_toks=5,
    )
    assert epool.pages[ep0].token_count == 5
    with pytest.raises(ValueError):
        epool.copy_page_kv(ep0, ep1, valid_slots=6)
    epool.copy_page_kv(ep0, ep1, valid_slots=5)
    assert epool.pages[ep1].token_count == 5
    for kh in (0, 1):
        off = kh * CH_STRIDE_BYTES_S8
        k_d = K_POOL_HDR_BYTES + ep1 * PAGE_STRIDE_1L_S8 + off
        v_d = ep1 * PAGE_STRIDE_1L_S8 + off
        assert epool.k_pool.mv[k_d : k_d + 5 * 128].tobytes() == bytes([0x2B]) * (5 * 128)
        assert epool.v_pool.mv[v_d : v_d + 5 * 128].tobytes() == bytes([0x6D]) * (5 * 128)


def test_verify_b8_boundary_replay_and_static_prefix_zero_leak() -> None:
    from paged.minicpm5_s8_engine import MiniCPM5S8ComboEngine, _HIDDEN_BYTES, _MASK_BYTES, _ROPE_BYTES, _S8_TOK_KV_BYTES
    from paged.paged_kv_manager import PAGE_SLOTS, PagedKVPoolS8, PagedSession

    # Construct a lightweight mock engine with decode_s8=None (no .om files needed!)
    rt = _FakeSvpRuntime()
    eng = object.__new__(MiniCPM5S8ComboEngine)
    eng.rt = rt
    eng.pool = PagedKVPoolS8(rt, max_pages=8)
    eng.decode_s8 = None
    eng.verify_b8 = _FakeModel()
    eng.prefill_b32 = _FakeModel()
    eng.eagle_drafter = None
    eng.max_active_pages = 8
    eng.sink_pages = 1
    eng.spec_min_draft = 2
    eng._c_lib = None
    eng._b8_rope_pos = [-1] * 8
    eng._b8_in0 = rt.alloc(8 * _HIDDEN_BYTES, zero=True)
    eng._b8_in1 = rt.alloc(8 * _MASK_BYTES, zero=True)
    eng._b8_in2 = rt.alloc(8 * _ROPE_BYTES, zero=True)
    eng._b8_o0 = rt.alloc(8 * _S8_TOK_KV_BYTES, zero=True)
    eng._b8_o1 = rt.alloc(8 * _S8_TOK_KV_BYTES, zero=True)
    eng._b8_o2 = rt.alloc(8 * _HIDDEN_BYTES, zero=True)
    eng.sessions = {}
    eng._drafters = {}
    eng._static_prefixes = {}

    class _DummyEmbed:
        def get_c4(self, tok_id: int) -> bytes:
            return struct.pack("<I", tok_id) + b"\x00" * (_HIDDEN_BYTES - 4)

    class _DummyRope:
        def write_into(self, mv, off: int, pos: int) -> None:
            struct.pack_into("<I", mv, off, pos)

    eng.embed = _DummyEmbed()
    eng.rope = _DummyRope()

    # Record tail_len passed to verify_b8 during boundary replay at tail_len=1019!
    tail_lens_seen: list[int] = []
    orig_set_tail = eng.pool.set_tail_len
    def _spy_tail(t: int):
        tail_lens_seen.append(t)
        return orig_set_tail(t)
    eng.pool.set_tail_len = _spy_tail  # type: ignore[method-assign]

    sess = eng.create_session("btest")
    pid = eng.pool.alloc_page()
    sess.page_table = [pid]
    sess.tail_len = 1019
    sess.next_pos = 1019
    sess.resident_tokens = list(range(1019))
    eng.pool.pages[pid].token_count = 1019
    # Mark slot 4 of o2 so we verify offset=3 + m=2 -> last_slot = 4!
    eng._b8_o2.mv[4 * _HIDDEN_BYTES : 4 * _HIDDEN_BYTES + 4] = b"ABCD"

    h_c4, _dt, offset = eng._step_verify_b8_causal(sess, [5001, 5002])
    assert tail_lens_seen == [1016]
    assert offset == 3
    assert sess.tail_len == 1021
    assert sess.next_pos == 1021
    assert h_c4[:4] == b"ABCD"
    # Verify replay slots 0..2 got resident_tokens[1016..1018] and new slots 3..4 got [5001, 5002]!
    got_toks = [struct.unpack_from("<I", eng._b8_in0.mv, i * _HIDDEN_BYTES)[0] for i in range(5)]
    assert got_toks == [1016, 1017, 1018, 5001, 5002]
    # Step remaining 2 tokens to exact 1023!
    _h2, _dt2, off2 = eng._step_verify_b8_causal(sess, [5003, 5004])
    assert off2 == 5 and sess.tail_len == PAGE_SLOTS
    eng.close_session("btest")
    assert eng.pool.stats()["free_pages"] == 8

    # Test register_static_prefix + create_session_from_prefix + zero-copy reset_session_to_prefix!
    eng._prefill_turn_delta = lambda s, tids: (  # type: ignore[method-assign]
        s.page_table.append(eng.pool.alloc_page()) if not s.page_table else None,
        setattr(s, "tail_len", len(tids)),
        setattr(s, "next_pos", len(tids)),
        s.resident_tokens.extend(tids),
        setattr(s, "last_hidden_c4", b"\x11" * _HIDDEN_BYTES),
        setattr(eng.pool.pages[s.page_table[-1]], "token_count", len(tids)),
        {"prefill_wall_ms": 1.0},
    )[-1]
    reg = eng.register_static_prefix("sys", prefix_token_ids=[1, 2, 3, 4, 5])
    assert reg["prefix_tokens"] == 5 and eng.pool.stats()["free_pages"] == 7
    s1, _ = eng.create_session_from_prefix("worker", "sys")
    p_worker = s1.page_table[0]
    assert s1.tail_len == 5 and eng.pool.stats()["free_pages"] == 6
    # Simulate turn appending 3 tokens without sealing Page 0
    s1.tail_len = 8
    s1.next_pos = 8
    s1.resident_tokens.extend([90, 91, 92])
    eng.pool.pages[p_worker].token_count = 8
    # In-place zero-copy reset must keep exact same physical page & zero page leak!
    s2, _ = eng.reset_session_to_prefix("worker", "sys")
    assert s2 is s1 and s2.page_table == [p_worker] and s2.tail_len == 5 and s2.resident_tokens == [1, 2, 3, 4, 5]
    eng.close_session("worker")
    eng.unregister_static_prefix("sys")
    assert eng.pool.stats()["free_pages"] == 8


def test_prompt_lookup_drafter_truncate_and_min_gram() -> None:
    from paged.speculative_decoder import PromptLookupDrafter

    d = PromptLookupDrafter(gram_sizes=(5, 4, 3, 2), max_draft=6, min_draft=2)
    prefix = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    d.extend(prefix)
    # Append turn tokens containing a 2-gram match [2, 3] and unique suffix [77, 88, 99]
    d.extend([77, 88, 99, 2, 3])
    # Default min_gram=None matches 2-gram [2, 3] -> [4, 5, 6, 7, 8, 9]
    assert d.draft(max_k=6) == [4, 5, 6, 7, 8, 9]
    # min_gram=3 suppresses noisy 2-gram match!
    assert d.draft(max_k=6, min_gram=3) == []
    # Exact 3-gram match [2, 3, 4] succeeds with min_gram=3!
    d.extend([4])
    assert d.draft(max_k=4, min_gram=3) == [5, 6, 7, 8]

    # Truncate back to prefix length removes turn suffix cleanly in O(delta)
    d.truncate(len(prefix))
    assert d.tokens == prefix
    d.extend([77, 88])
    assert d.draft(max_k=4) == []
    # Prefix index remains intact after truncate!
    d.extend([3, 4, 5])
    assert d.draft(max_k=4, min_gram=3) == [6, 7, 8, 9]


def test_verify_b8_tile15_anchoring_and_eagle_adaptive_depth_d7(tmp_path: Path) -> None:
    from paged.minicpm5_s8_engine import (
        MiniCPM5S8ComboEngine,
        _HIDDEN_BYTES,
        _MASK_BYTES,
        _ROPE_BYTES,
        _S8_TOK_KV_BYTES,
        _VERIFY_TILE15_BASE,
    )
    from paged.paged_kv_manager import PagedKVPoolS8
    from paged.speculative_decoder import EagleTreeDrafter

    # 1) Verify Tile-15 (s_base=1016) anchoring on tree verify, PLD verify, and single-token causal step
    rt = _FakeSvpRuntime()
    eng = object.__new__(MiniCPM5S8ComboEngine)
    eng.rt = rt
    eng.pool = PagedKVPoolS8(rt, max_pages=4)
    eng.decode_s8 = None
    eng.verify_b8 = _FakeModel()
    eng.eagle_drafter = None
    eng.max_active_pages = 4
    eng.sink_pages = 1
    eng.spec_min_draft = 2
    eng.verify_tile15_anchor = True
    eng._c_lib = None
    eng._b8_mask_row = bytearray(struct.pack("<f", -64.0) * 1024)
    eng._b8_rope_pos = [-1] * 8
    eng._b8_in0 = rt.alloc(8 * _HIDDEN_BYTES, zero=True)
    eng._b8_in1 = rt.alloc(8 * _MASK_BYTES, zero=True)
    eng._b8_in2 = rt.alloc(8 * _ROPE_BYTES, zero=True)
    eng._b8_o0 = rt.alloc(8 * _S8_TOK_KV_BYTES, zero=True)
    eng._b8_o1 = rt.alloc(8 * _S8_TOK_KV_BYTES, zero=True)
    eng._b8_o2 = rt.alloc(8 * _HIDDEN_BYTES, zero=True)
    eng.sessions = {}
    eng._drafters = {}
    eng._static_prefixes = {}

    class _DummyEmbed:
        def get_c4(self, tok_id: int) -> bytes:
            return struct.pack("<I", tok_id) + b"\x00" * (_HIDDEN_BYTES - 4)

        def write_c4_to_addr(self, tok_id: int, dst_addr: int, dst_mv: memoryview, off: int) -> None:
            dst_mv[off : off + _HIDDEN_BYTES] = self.get_c4(tok_id)

    class _DummyRope:
        def write_into(self, mv, off: int, pos: int) -> None:
            struct.pack_into("<I", mv, off, pos)

        def write_into_slots_addr(self, dst_addr: int, dst_mv: memoryview, offs, pos: int) -> None:
            for o in offs:
                struct.pack_into("<I", dst_mv, o, pos)

    class _DummyHead:
        def argmax_from_mmz_buf(self, buf, m: int):
            return [100 + i for i in range(m)], 1.0

    eng.embed = _DummyEmbed()
    eng.rope = _DummyRope()
    eng.head_b8 = _DummyHead()

    seen_tails: list[int] = []
    orig_set_tail = eng.pool.set_tail_len
    eng.pool.set_tail_len = lambda t: (seen_tails.append(t), orig_set_tail(t))[-1]  # type: ignore[method-assign]

    sess = eng.create_session("t15")
    pid = eng.pool.alloc_page()
    sess.page_table = [pid]
    sess.tail_len = 25
    sess.next_pos = 25
    sess.resident_tokens = list(range(25))
    eng.pool.pages[pid].token_count = 25

    # Tree verify anchors at 1016 and places root+child mask bits at 1016, 1017 (disjoint from 0..24!)
    eng._run_verify_b8_tree_step(sess, root_tok=42, tree=[(0, 43), (1, 44)])
    assert seen_tails[-1] == _VERIFY_TILE15_BASE
    row2 = struct.unpack_from("<1024f", eng._b8_in1.mv, 2 * _MASK_BYTES)
    assert all(row2[i] == 0.0 for i in range(25))
    assert row2[25] == -64.0 and row2[1015] == -64.0
    assert row2[1016] == 0.0 and row2[1017] == 0.0 and row2[1018] == 0.0 and row2[1019] == -64.0

    # PLD chain verify also anchors at 1016
    eng._run_verify_b8_step(sess, [42, 43, 44])
    assert seen_tails[-1] == _VERIFY_TILE15_BASE
    row1 = struct.unpack_from("<1024f", eng._b8_in1.mv, 1 * _MASK_BYTES)
    assert row1[24] == 0.0 and row1[25] == -64.0 and row1[1016] == 0.0 and row1[1017] == 0.0 and row1[1018] == -64.0

    # Single-token causal step (m=1) anchors at 1016 for bit-exact decode_s1 parity
    eng._step_verify_b8_causal(sess, [55])
    assert seen_tails[-1] == _VERIFY_TILE15_BASE
    row0 = struct.unpack_from("<1024f", eng._b8_in1.mv, 0)
    assert row0[24] == 0.0 and row0[25] == -64.0 and row0[1016] == 0.0 and row0[1017] == -64.0
    eng.close_session("t15")

    # 2) Verify EagleTreeDrafter optimal-stopping adaptive depth up to d=7
    vocab_bin = tmp_path / "vocab.bin"
    vocab_bin.write_bytes(struct.pack("<5120I", *range(5120)))
    drafter = EagleTreeDrafter(
        rt,
        eagle_om="unused.om",
        head_draft_om="unused.om",
        vocab_ids_bin=str(vocab_bin),
        rope_writer=_DummyRope(),
        max_pool_pages=2,
        max_active_pages=2,
        max_depth=7,
        frontier_width=2,
        branch_k=2,
        single_branch_p=0.88,
        min_frontier_p=0.15,
        depth_min_ps=(0.45, 0.36, 0.44, 0.48, 0.52, 0.56),
    )
    drafter._c_lib = None
    drafter.create_session("es")

    # Low-confidence step (p1=0.35 < 0.45) must stop immediately at d=1 (1 EAGLE call!)
    drafter.head_draft.topk_from_single_hidden = lambda h, top_n=4: ([10, 11, 12, 13][:top_n], [0.35, 0.20, 0.10, 0.05][:top_n])  # type: ignore[method-assign]
    t_low = drafter.step_and_draft_tree("es", [(b"\x00" * _HIDDEN_BYTES, 9)], _DummyEmbed(), max_nodes=7)
    assert drafter.last_depth_reached == 1 and drafter.last_eagle_calls == 1
    assert len(t_low) == 4 and all(par == 0 for par, _ in t_low)

    # High-confidence chain (p_step=0.95 -> p_cum=0.95..0.70 >= 0.56) zooms to d=7!
    step_tok = [200]
    def _mock_topk_mmz(buf, k: int, top_n: int = 2):
        res = []
        for _ in range(k):
            step_tok[0] += 1
            res.append(([step_tok[0], step_tok[0] + 1000][:top_n], [0.95, 0.02][:top_n]))
        return res
    drafter.head_draft.topk_from_single_hidden = lambda h, top_n=4: ([200, 201, 202, 203][:top_n], [0.95, 0.02, 0.01, 0.01][:top_n])  # type: ignore[method-assign]
    drafter.head_draft.topk_from_mmz_buf = _mock_topk_mmz  # type: ignore[method-assign]
    t_hi = drafter.step_and_draft_tree("es", [(b"\x00" * _HIDDEN_BYTES, 10)], _DummyEmbed(), max_nodes=7)
    assert drafter.last_depth_reached == 7 and drafter.last_eagle_calls == 7
    assert len(t_hi) == 7
    depths = [0]
    for par, _ in t_hi:
        assert 0 <= par < len(depths)
        depths.append(depths[par] + 1)
    assert max(depths) == 7
    drafter.close()


def test_context_adaptive_eagle_tiers_and_exact_capacity_eviction(tmp_path: Path) -> None:
    from paged.minicpm5_s8_engine import MiniCPM5S8ComboEngine
    from paged.paged_kv_manager import PAGE_SLOTS, PagedKVPoolS8
    from paged.speculative_decoder import EagleTreeDrafter

    class _DummyRope:
        def write_into(self, mv, off: int, pos: int) -> None:
            pass

        def write_into_slots_addr(self, dst_addr: int, dst_mv: memoryview, offs, pos: int) -> None:
            pass

    rt = _FakeSvpRuntime()
    vocab_bin = tmp_path / "vocab.bin"
    vocab_bin.write_bytes(struct.pack("<5120I", *range(5120)))

    # 1) Tight pool (max_pool_pages == max_active_pages == 3) must evict BEFORE alloc (zero OOM!)
    drafter = EagleTreeDrafter(
        rt,
        eagle_om="unused.om",
        head_draft_om="unused.om",
        vocab_ids_bin=str(vocab_bin),
        rope_writer=_DummyRope(),
        max_pool_pages=3,
        max_active_pages=3,
        sink_pages=1,
        max_depth=6,
        frontier_width=2,
        single_branch_p=0.88,
        min_frontier_p=0.15,
        depth_min_ps=(0.65, 0.52, 0.58, 0.62, 0.66),
        context_adaptive=True,
    )
    # Verify context-adaptive tiers (1K vs 2-5K vs 6-16K)
    d1, w1, sp1, mfp1, p1 = drafter.resolve_context_params(1)
    assert (d1, w1, sp1, mfp1, p1) == (6, 2, 0.88, 0.15, (0.65, 0.52, 0.58, 0.62, 0.66))
    d4, w4, sp4, mfp4, p4 = drafter.resolve_context_params(4)
    assert (d4, w4, sp4, mfp4) == (6, 3, 0.86, 0.12)
    assert p4 is not None and abs(p4[0] - 0.65 * 0.86) < 1e-3
    d10, w10, sp10, mfp10, p10 = drafter.resolve_context_params(10)
    assert (d10, w10, sp10, mfp10) == (7, 4, 0.84, 0.10)
    assert p10 is not None and abs(p10[0] - 0.65 * 0.72) < 1e-3
    d16, w16, _, _, _ = drafter.resolve_context_params(16)
    assert (d16, w16) == (7, 4)
    drafter.context_adaptive = False
    assert drafter.resolve_context_params(10) == (6, 2, 0.88, 0.15, (0.65, 0.52, 0.58, 0.62, 0.66))

    # Simulate filling 5 full pages in a 3-page tight EAGLE pool (must pin Page 0 and never OOM!)
    st = drafter.create_session("tight_e")
    drafter._ensure_page(st)
    sink_pid = st.page_table[0]
    for pg_i in range(5):
        st.resident_tokens.extend(range(pg_i * PAGE_SLOTS, (pg_i + 1) * PAGE_SLOTS))
        st.tail_len = PAGE_SLOTS
        drafter._maybe_seal_and_evict(st)
        assert len(st.page_table) <= 3
        assert st.page_table[0] == sink_pid
    drafter.close()

    # 2) Same tight-pool eviction test on 24L MiniCPM5S8ComboEngine._maybe_seal_and_evict!
    eng = object.__new__(MiniCPM5S8ComboEngine)
    eng.pool = PagedKVPoolS8(rt, max_pages=3)
    eng.max_active_pages = 3
    eng.sink_pages = 1
    eng.eagle_drafter = None
    eng.spec_min_draft = 2
    eng.sessions = {}
    eng._drafters = {}
    sess = eng.create_session("tight_t")
    sess.page_table = [eng.pool.alloc_page()]
    t_sink = sess.page_table[0]
    evicted_total = 0
    for pg_i in range(5):
        sess.resident_tokens.extend(range(pg_i * PAGE_SLOTS, (pg_i + 1) * PAGE_SLOTS))
        sess.tail_len = PAGE_SLOTS
        evicted_total += eng._maybe_seal_and_evict(sess)
        assert len(sess.page_table) <= 3
        assert sess.page_table[0] == t_sink
    assert evicted_total == 3
    eng.close_session("tight_t")
    assert eng.pool.stats()["active_pages_in_use"] == 0
