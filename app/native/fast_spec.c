/* Freestanding ARMv8-A Cortex-A55 C Accelerator for SS928V100 Speculative Decoding (`libfast_spec.so`).
 *
 * Compiled with ZERO libc / sysroot dependencies:
 *   clang --target=aarch64-linux-gnu -O3 -mcpu=cortex-a55 -ffreestanding -fno-builtin \
 *         -fPIC -shared -nostdlib -fuse-ld=/opt/homebrew/opt/lld/bin/ld.lld \
 *         runtime/fast_spec.c -o runtime/libfast_spec.so
 *
 * Eliminates ~14-16 ms/step of pure Python CPU overhead on Cortex-A55 across:
 *   1. `fast_b8_argmax`       : 2-level S16 argmax on 130,560-vocab `head_flat_b8.om` (4.2 ms -> ~0.3 ms!)
 *   2. `fast_30k_topk`        : Exact Top-K + full-vocab LUT on `head_draft_30k_w4.om` (3.7 ms -> ~0.2 ms!)
 *   3. `fast_write_rope_multi`: Sparse 256-float RoPE scatter for EAGLE & verify_b8 (2.5 ms -> ~0.04 ms!)
 *   4. `fast_fill_mask`       : Stack-staged burst-write FP32 attention/tree masks (1.2 ms -> ~0.04 ms!)
 *   5. `fast_copy_u64`        : 64-bit aligned burst copy for MMZ <-> RAM hidden/KV buffers
 *   6. `fast_scatter_kv_1l`   : 1-layer EAGLE Native-S8 KV scatter into `EaglePagedKVPoolS8`
 *   7. `fast_scatter_kv_24l_tree`: 24-layer winning tree path S8 KV scatter into `PagedKVPoolS8`
 */

typedef unsigned char      uint8_t;
typedef signed short       int16_t;
typedef unsigned short     uint16_t;
typedef signed int         int32_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long      size_t;

__attribute__((visibility("hidden")))
void *memset(void *dst, int c, size_t n) {
    volatile uint8_t *p = (volatile uint8_t *)dst;
    uint8_t b = (uint8_t)c;
    for (size_t i = 0; i < n; ++i) p[i] = b;
    return dst;
}

__attribute__((visibility("hidden")))
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}

static inline void copy_u64_aligned(uint8_t *dst, const uint8_t *src, uint32_t n_bytes) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    uint32_t n8 = n_bytes >> 3;
    uint32_t i = 0;
    for (; i + 4 <= n8; i += 4) {
        uint64_t a0 = s[i + 0];
        uint64_t a1 = s[i + 1];
        uint64_t a2 = s[i + 2];
        uint64_t a3 = s[i + 3];
        d[i + 0] = a0;
        d[i + 1] = a1;
        d[i + 2] = a2;
        d[i + 3] = a3;
    }
    for (; i < n8; ++i) {
        d[i] = s[i];
    }
}

void fast_copy_u64(uint8_t *dst, const uint8_t *src, uint32_t n_bytes) {
    copy_u64_aligned(dst, src, n_bytes);
}

/* 1. Exact 2-level S16 argmax on 130,560-vocab `head_flat_b8.om` out[0] (`k` in 1..8).
 *    Layout: [0..32768) = 8 x 128 x 32 B Q8 signed int16 block maxes (`<h30x` at +0)
 *            [32768..end) = [16, 130560] S16 logits (row stride = 261,120 B; blk 127 has 512 elems).
 */
void fast_b8_argmax(const uint8_t *out0, int32_t k, int32_t *out_ids) {
    int16_t blk_buf[1024] __attribute__((aligned(16)));
    int16_t bmax[128];

    for (int32_t tok = 0; tok < k; ++tok) {
        const uint8_t *hdr = out0 + (uint32_t)tok * 4096u;
        int32_t gmax = -32769;
        for (int32_t b = 0; b < 128; ++b) {
            int16_t v = *(const int16_t *)(hdr + (uint32_t)b * 32u);
            bmax[b] = v;
            if ((int32_t)v > gmax) gmax = (int32_t)v;
        }

        const uint8_t *row = out0 + 32768u + (uint32_t)tok * 261120u;
        int32_t best_s16 = -32769;
        int32_t best_idx = 0;
        for (int32_t b = 0; b < 128; ++b) {
            if ((int32_t)bmax[b] != gmax) continue;
            uint32_t n_el = (b == 127) ? 512u : 1024u;
            copy_u64_aligned((uint8_t *)blk_buf, row + (uint32_t)b * 2048u, n_el * 2u);
            int32_t loc_max = -32769;
            uint32_t loc_i = 0;
            for (uint32_t j = 0; j < n_el; ++j) {
                int32_t val = (int32_t)blk_buf[j];
                if (val > loc_max) {
                    loc_max = val;
                    loc_i = j;
                }
            }
            if (loc_max > best_s16) {
                best_s16 = loc_max;
                best_idx = b * 1024 + (int32_t)loc_i;
            }
        }
        out_ids[tok] = best_idx;
    }
}

/* 1b. Two-phase cached-MMZ exact argmax:
 *     Phase A: Given invalidated 32 KB header, find all blocks with `bmax == gmax` per token (usually 1!).
 *     Phase B: After host invalidates ONLY those 2 KB blocks, scan them at L1/L2 cache speed (~0.05 ms!).
 */
void fast_b8_find_win_blocks(const uint8_t *out0, int32_t k, int32_t *blk_list, int32_t *blk_cnts) {
    for (int32_t tok = 0; tok < k; ++tok) {
        const uint8_t *hdr = out0 + (uint32_t)tok * 4096u;
        int16_t bmax[128];
        int32_t gmax = -32769;
        for (int32_t b = 0; b < 128; ++b) {
            int16_t v = *(const int16_t *)(hdr + (uint32_t)b * 32u);
            bmax[b] = v;
            if ((int32_t)v > gmax) gmax = (int32_t)v;
        }
        int32_t cnt = 0;
        int32_t *dst = blk_list + tok * 128;
        for (int32_t b = 0; b < 128; ++b) {
            if ((int32_t)bmax[b] == gmax) {
                dst[cnt++] = b;
            }
        }
        blk_cnts[tok] = cnt;
    }
}

void fast_b8_scan_win_blocks(const uint8_t *out0, int32_t k, const int32_t *blk_list, const int32_t *blk_cnts, int32_t *out_ids) {
    for (int32_t tok = 0; tok < k; ++tok) {
        const uint8_t *row = out0 + 32768u + (uint32_t)tok * 261120u;
        const int32_t *blks = blk_list + tok * 128;
        int32_t cnt = blk_cnts[tok];
        int32_t best_s16 = -32769;
        int32_t best_idx = 0;
        for (int32_t i = 0; i < cnt; ++i) {
            int32_t b = blks[i];
            uint32_t n_el = (b == 127) ? 512u : 1024u;
            const int16_t *p = (const int16_t *)(row + (uint32_t)b * 2048u);
            int32_t loc_max = -32769;
            uint32_t loc_j = 0;
            for (uint32_t j = 0; j < n_el; ++j) {
                int32_t val = (int32_t)p[j];
                if (val > loc_max) {
                    loc_max = val;
                    loc_j = j;
                }
            }
            if (loc_max > best_s16) {
                best_s16 = loc_max;
                best_idx = b * 1024 + (int32_t)loc_j;
            }
        }
        out_ids[tok] = best_idx;
    }
}

/* 2. Exact Top-K + full-vocab LUT on `head_draft_30k_w4.om` (`k` in 1..4, `top_ns[tok]` in 1..8).
 *    Outputs for each `tok` (stride `max_tn = 8`):
 *      - `out_ids[tok*8 + r]`  : full-vocab token ID (`lut[draft_id]`)
 *      - `out_s16[tok*8 + r]`  : exact raw S16 logit
 *      - `out_bmaxs[tok*128 + b]`: all `n_blocks` Q8 block maxes (for entropy-aware tail Z)
 *      - `out_scanned[tok*128 + b]`: 1 if block `b` was scanned, else 0
 *      - `out_counts[tok]`     : number of candidates written (<= max(tn, 2))
 */
void fast_30k_topk(
    const uint8_t  *out0,
    const uint32_t *lut,
    int32_t         v_draft,
    int32_t         hdr_row_bytes,
    int32_t         bmax_hdr_bytes,
    int32_t         k,
    const int32_t  *top_ns,
    int32_t        *out_ids,
    int32_t        *out_s16,
    int16_t        *out_bmaxs,
    uint8_t        *out_scanned,
    int32_t        *out_counts
) {
    int16_t blk_buf[1024] __attribute__((aligned(16)));
    int32_t n_blocks = v_draft >> 10;  /* exact multiple of 1024 */
    uint32_t row_stride = (uint32_t)v_draft * 2u;

    for (int32_t tok = 0; tok < k; ++tok) {
        int32_t tn = top_ns[tok];
        int32_t want = (tn > 2) ? tn : 2;
        if (want > 8) want = 8;

        const uint8_t *hdr = out0 + (uint32_t)tok * (uint32_t)hdr_row_bytes;
        int16_t *bm_out = out_bmaxs + tok * 128;
        uint8_t *sc_out = out_scanned + tok * 128;
        int32_t bm_work[128];

        for (int32_t b = 0; b < n_blocks; ++b) {
            int16_t v = *(const int16_t *)(hdr + (uint32_t)b * 32u);
            bm_out[b] = v;
            bm_work[b] = (int32_t)v;
            sc_out[b] = 0;
        }

        int32_t n_scan = want;
        if (n_scan > n_blocks) n_scan = n_blocks;
        int32_t top_blks[8];
        for (int32_t r = 0; r < n_scan; ++r) {
            int32_t best = -32769, bi = 0;
            for (int32_t b = 0; b < n_blocks; ++b) {
                if (bm_work[b] > best) {
                    best = bm_work[b];
                    bi = b;
                }
            }
            top_blks[r] = bi;
            bm_work[bi] = -32769;
        }

        /* Maintain sorted descending top-`want` buffer (insertion sort, <=8 elems = instant!). */
        int32_t cand_s16[8];
        int32_t cand_id[8];
        int32_t n_cand = 0;

        const uint8_t *row = out0 + (uint32_t)bmax_hdr_bytes + (uint32_t)tok * row_stride;
        for (int32_t rank = 0; rank < n_scan; ++rank) {
            int32_t blk = top_blks[rank];
            if (rank > 0 && n_cand >= want) {
                /* Exact upper bound on S16 logit inside `blk`: bmax_q8 * 0.03662 + 6 */
                int32_t bm_val = (int32_t)bm_out[blk];
                int32_t bound = (bm_val * 375) / 10240 + 6;
                if (cand_s16[want - 1] > bound) break;
            }
            sc_out[blk] = 1;
            copy_u64_aligned((uint8_t *)blk_buf, row + (uint32_t)blk * 2048u, 2048u);

            int32_t base_id = blk << 10;
            int32_t cur_floor = (n_cand >= want) ? cand_s16[want - 1] : -32769;
            for (int32_t j = 0; j < 1024; ++j) {
                int32_t v = (int32_t)blk_buf[j];
                if (v <= cur_floor) continue;
                /* Insert (v, base_id + j) into sorted cand_s16/cand_id */
                int32_t pos = n_cand;
                if (pos < want) {
                    n_cand++;
                } else {
                    pos = want - 1;
                }
                while (pos > 0 && v > cand_s16[pos - 1]) {
                    cand_s16[pos] = cand_s16[pos - 1];
                    cand_id[pos]  = cand_id[pos - 1];
                    pos--;
                }
                cand_s16[pos] = v;
                cand_id[pos]  = base_id + j;
                if (n_cand >= want) cur_floor = cand_s16[want - 1];
            }
        }

        int32_t *id_dst  = out_ids + tok * 8;
        int32_t *s16_dst = out_s16 + tok * 8;
        for (int32_t r = 0; r < n_cand; ++r) {
            id_dst[r]  = (int32_t)lut[cand_id[r]];
            s16_dst[r] = cand_s16[r];
        }
        out_counts[tok] = n_cand;
    }
}

/* 3. Fast sparse 256-float RoPE matrix write across 1..8 slots sharing identical `pos`. */
void fast_write_rope_multi(
    uint8_t        *in2,
    const uint32_t *slot_offs,
    int32_t         n_slots,
    const float    *cos64,
    const float    *sin64
) {
    for (int32_t s = 0; s < n_slots; ++s) {
        float *m = (float *)(in2 + slot_offs[s]);
        for (int32_t i = 0; i < 64; ++i) {
            float c = cos64[i];
            float sn = sin64[i];
            m[i * 128 + i]              = c;
            m[(i + 64) * 128 + (i + 64)] = c;
            m[(i + 64) * 128 + i]       = -sn;
            m[i * 128 + (i + 64)]       = sn;
        }
    }
}

/* 4. Fast stack-staged burst write of one [1024] FP32 attention/tree mask row into MMZ. */
void fast_fill_mask_row(
    uint8_t        *dst_slot,
    int32_t         prefix_zeros,
    const int32_t  *extra_zeros,
    int32_t         n_extra
) {
    float row[1024] __attribute__((aligned(16)));
    int32_t p = prefix_zeros;
    if (p < 0) p = 0;
    if (p > 1024) p = 1024;
    for (int32_t i = 0; i < p; ++i) row[i] = 0.0f;
    for (int32_t i = p; i < 1024; ++i) row[i] = -64.0f;
    for (int32_t j = 0; j < n_extra; ++j) {
        int32_t idx = extra_zeros[j];
        if ((uint32_t)idx < 1024u) row[idx] = 0.0f;
    }
    copy_u64_aligned(dst_slot, (const uint8_t *)row, 4096u);
}

/* 5. Fast hardware FP16->FP32 C4 unpack (1536 fp16 -> 24,576 B `[1536, 4]` fp32 C4). */
void fast_unpack_f16_to_c4(const __fp16 *src_f16, uint8_t *dst_c4) {
    float tmp[1536 * 4] __attribute__((aligned(16)));
    for (int32_t i = 0; i < 1536; ++i) {
        int32_t b = i << 2;
        tmp[b + 0] = (float)src_f16[i];
        tmp[b + 1] = 0.0f;
        tmp[b + 2] = 0.0f;
        tmp[b + 3] = 0.0f;
    }
    copy_u64_aligned(dst_c4, (const uint8_t *)tmp, 24576u);
}

/* 6. Fast 1-layer EAGLE S8 KV scatter ([2, stride_toks, 128] S8 -> EaglePagedKVPoolS8). */
void fast_scatter_kv_1l(
    uint8_t       *k_pool,
    uint8_t       *v_pool,
    const uint8_t *k_src,
    const uint8_t *v_src,
    uint32_t       pid,
    uint32_t       start_slot,
    uint32_t       stride_toks,
    uint32_t       accept_toks
) {
    const uint32_t K_HDR = 8192u;
    const uint32_t PAGE_STRIDE_1L = 262144u;
    const uint32_t CH_STRIDE = 1023u * 128u;
    uint32_t copy_bytes = accept_toks * 128u;
    uint32_t src_stride = stride_toks * 128u;
    uint32_t k_base = K_HDR + pid * PAGE_STRIDE_1L + start_slot * 128u;
    uint32_t v_base = pid * PAGE_STRIDE_1L + start_slot * 128u;

    for (uint32_t kh = 0; kh < 2u; ++kh) {
        copy_u64_aligned(k_pool + k_base + kh * CH_STRIDE, k_src + kh * src_stride, copy_bytes);
        copy_u64_aligned(v_pool + v_base + kh * CH_STRIDE, v_src + kh * src_stride, copy_bytes);
    }
}

/* 7. Fast 24-layer winning tree path S8 KV scatter ([48, 8, 128] S8 -> PagedKVPoolS8). */
void fast_scatter_kv_24l_tree(
    uint8_t        *k_pool,
    uint8_t        *v_pool,
    const uint8_t  *k_src,
    const uint8_t  *v_src,
    uint32_t        pid,
    uint32_t        start_slot,
    const int32_t  *path_slots,
    int32_t         n_copy
) {
    const uint32_t K_HDR = 8192u;
    const uint32_t PAGE_STRIDE_24 = 6287360u;
    const uint32_t CH_STRIDE = 1023u * 128u;
    uint8_t kc[1024] __attribute__((aligned(16)));
    uint8_t vc[1024] __attribute__((aligned(16)));

    uint32_t k_base = K_HDR + pid * PAGE_STRIDE_24 + start_slot * 128u;
    uint32_t v_base = pid * PAGE_STRIDE_24 + start_slot * 128u;
    for (uint32_t c = 0; c < 48u; ++c) {
        copy_u64_aligned(kc, k_src + c * 1024u, 1024u);
        copy_u64_aligned(vc, v_src + c * 1024u, 1024u);
        uint8_t *kd = k_pool + k_base + c * CH_STRIDE;
        uint8_t *vd = v_pool + v_base + c * CH_STRIDE;
        for (int32_t i = 0; i < n_copy; ++i) {
            uint32_t s_off = (uint32_t)path_slots[i] * 128u;
            uint32_t d_off = (uint32_t)i * 128u;
            copy_u64_aligned(kd + d_off, kc + s_off, 128u);
            copy_u64_aligned(vd + d_off, vc + s_off, 128u);
        }
    }
}

/* Stack-staged 4 KiB DDR4 burst copy between two uncached MMZ regions (eliminates row-buffer thrashing). */
static inline void copy_mmz_staged(uint8_t *dst, const uint8_t *src, uint32_t n_bytes) {
    uint8_t buf[4096] __attribute__((aligned(16)));
    uint32_t off = 0u;
    while (off < n_bytes) {
        uint32_t chunk = n_bytes - off;
        if (chunk > 4096u) chunk = 4096u;
        copy_u64_aligned(buf, src + off, chunk);
        copy_u64_aligned(dst + off, buf, chunk);
        off += chunk;
    }
}

/* 8. Fast 24-layer contiguous S8 KV chunk scatter ([48, stride_toks, 128] S8 -> PagedKVPoolS8). */
void fast_scatter_kv_24l_chunk(
    uint8_t       *k_pool,
    uint8_t       *v_pool,
    const uint8_t *k_src,
    const uint8_t *v_src,
    uint32_t       pid,
    uint32_t       start_slot,
    uint32_t       stride_toks,
    uint32_t       accept_toks
) {
    const uint32_t K_HDR = 8192u;
    const uint32_t PAGE_STRIDE_24 = 6287360u;
    const uint32_t CH_STRIDE = 1023u * 128u;
    uint32_t copy_bytes = accept_toks * 128u;
    uint32_t src_stride = stride_toks * 128u;
    uint32_t k_base = K_HDR + pid * PAGE_STRIDE_24 + start_slot * 128u;
    uint32_t v_base = pid * PAGE_STRIDE_24 + start_slot * 128u;
    for (uint32_t c = 0; c < 48u; ++c) {
        copy_mmz_staged(k_pool + k_base + c * CH_STRIDE, k_src + c * src_stride, copy_bytes);
        copy_mmz_staged(v_pool + v_base + c * CH_STRIDE, v_src + c * src_stride, copy_bytes);
    }
}

/* 9. Fast 24-layer S8 KV page-to-page copy for static warm prefix cloning (src_pid -> dst_pid). */
void fast_copy_kv_24l(
    uint8_t  *k_pool,
    uint8_t  *v_pool,
    uint32_t  src_pid,
    uint32_t  dst_pid,
    uint32_t  valid_slots
) {
    if (valid_slots == 0u) return;
    const uint32_t K_HDR = 8192u;
    const uint32_t PAGE_STRIDE_24 = 6287360u;
    const uint32_t CH_STRIDE = 1023u * 128u;
    uint32_t k_src = K_HDR + src_pid * PAGE_STRIDE_24;
    uint32_t k_dst = K_HDR + dst_pid * PAGE_STRIDE_24;
    uint32_t v_src = src_pid * PAGE_STRIDE_24;
    uint32_t v_dst = dst_pid * PAGE_STRIDE_24;
    if (valid_slots >= 1023u) {
        uint32_t total = 48u * CH_STRIDE;
        copy_mmz_staged(k_pool + k_dst, k_pool + k_src, total);
        copy_mmz_staged(v_pool + v_dst, v_pool + v_src, total);
        return;
    }
    uint32_t row_bytes = valid_slots * 128u;
    for (uint32_t c = 0; c < 48u; ++c) {
        uint32_t off = c * CH_STRIDE;
        copy_mmz_staged(k_pool + k_dst + off, k_pool + k_src + off, row_bytes);
        copy_mmz_staged(v_pool + v_dst + off, v_pool + v_src + off, row_bytes);
    }
}

/* 10. Fast 1-layer EAGLE S8 KV page-to-page copy for static warm prefix cloning (src_pid -> dst_pid). */
void fast_copy_kv_1l(
    uint8_t  *k_pool,
    uint8_t  *v_pool,
    uint32_t  src_pid,
    uint32_t  dst_pid,
    uint32_t  valid_slots
) {
    if (valid_slots == 0u) return;
    const uint32_t K_HDR = 8192u;
    const uint32_t PAGE_STRIDE_1L = 262144u;
    const uint32_t CH_STRIDE = 1023u * 128u;
    uint32_t k_src = K_HDR + src_pid * PAGE_STRIDE_1L;
    uint32_t k_dst = K_HDR + dst_pid * PAGE_STRIDE_1L;
    uint32_t v_src = src_pid * PAGE_STRIDE_1L;
    uint32_t v_dst = dst_pid * PAGE_STRIDE_1L;
    if (valid_slots >= 1023u) {
        uint32_t total = 2u * CH_STRIDE;
        copy_mmz_staged(k_pool + k_dst, k_pool + k_src, total);
        copy_mmz_staged(v_pool + v_dst, v_pool + v_src, total);
        return;
    }
    uint32_t row_bytes = valid_slots * 128u;
    for (uint32_t kh = 0; kh < 2u; ++kh) {
        uint32_t off = kh * CH_STRIDE;
        copy_mmz_staged(k_pool + k_dst + off, k_pool + k_src + off, row_bytes);
        copy_mmz_staged(v_pool + v_dst + off, v_pool + v_src + off, row_bytes);
    }
}
