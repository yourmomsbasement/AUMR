// Phase 4 DMC: GPU-side partial-write patch & merge kernel (`apply_patches.hlsl`).
//
// Applies one CPU partial-write patch `(dst_offset, data_offset, length)` from a small
// upload ring buffer (`g_patch_data`) directly onto a `GpuAuthoritative` buffer (`g_dst`)
// without downloading the buffer to the CPU. Handles arbitrary byte alignment and
// partial 32-bit head/tail words via atomic RMW (`InterlockedAnd` + `InterlockedOr`)
// while bulk interior 32-bit words use direct stores.

#define ROOT_SIG \
    "RootFlags(0), " \
    "RootConstants(num32BitConstants=4, b0), " \
    "SRV(t0), " \
    "UAV(u0)"

cbuffer PatchParams : register(b0) {
    uint g_dst_offset;   // byte offset in g_dst
    uint g_data_offset;  // byte offset in g_patch_data
    uint g_length;       // byte length of patch
    uint g_dst_size;     // total byte size of g_dst (bounds check)
};

ByteAddressBuffer g_patch_data : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint read_patch_byte(uint rel_byte) {
    uint src_byte = g_data_offset + rel_byte;
    uint word = g_patch_data.Load(src_byte & ~3u);
    return (word >> ((src_byte & 3u) * 8u)) & 0xFFu;
}

[RootSignature(ROOT_SIG)]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (g_length == 0u || g_dst_offset >= g_dst_size) {
        return;
    }
    uint clamped_len = min(g_length, g_dst_size - g_dst_offset);
    uint first_word = g_dst_offset >> 2u;
    uint last_word = (g_dst_offset + clamped_len - 1u) >> 2u;
    uint total_words = (last_word - first_word) + 1u;

    uint stride = 256u * 65535u;
    for (uint wi = tid.x; wi < total_words; wi += stride) {
        uint word_idx = first_word + wi;
        uint word_byte = word_idx << 2u;

        uint lo = (word_byte < g_dst_offset) ? (g_dst_offset - word_byte) : 0u;
        uint end_byte = g_dst_offset + clamped_len;
        uint hi = (word_byte + 4u > end_byte) ? (end_byte - word_byte) : 4u;

        if (lo == 0u && hi == 4u) {
            // Full 32-bit word overwrite: fast direct store (handles unaligned g_data_offset too).
            uint rel = word_byte - g_dst_offset;
            uint src_byte = g_data_offset + rel;
            uint val;
            if ((src_byte & 3u) == 0u) {
                val = g_patch_data.Load(src_byte);
            } else {
                uint b0 = read_patch_byte(rel + 0u);
                uint b1 = read_patch_byte(rel + 1u);
                uint b2 = read_patch_byte(rel + 2u);
                uint b3 = read_patch_byte(rel + 3u);
                val = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
            g_dst.Store(word_byte, val);
        } else {
            // Partial head or tail 32-bit word: preserve untouched bytes atomically.
            uint keep_mask = 0xFFFFFFFFu;
            uint insert_val = 0u;
            for (uint lane = lo; lane < hi; ++lane) {
                uint shift = lane * 8u;
                keep_mask &= ~(0xFFu << shift);
                uint b = read_patch_byte((word_byte + lane) - g_dst_offset);
                insert_val |= (b << shift);
            }
            uint dummy;
            g_dst.InterlockedAnd(word_byte, keep_mask, dummy);
            g_dst.InterlockedOr(word_byte, insert_val, dummy);
        }
    }
}
