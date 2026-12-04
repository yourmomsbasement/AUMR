// GPU Compute RDNA2 2D Texture Detiler (cs_6_0).
// Detiles SW_64KB / SW_4KB / SW_256B 2D & 2D-array subresources (including mip tails)
// from raw console tiled pages into a linear D3D12 upload/staging buffer at VRAM speed.
// Supports element_bytes in {1, 2, 4, 8, 16} (R8, R16/RG8, RGBA8/R32, BC1/BC4/RGBA16, BC2-BC7/RGBA32).

#define DETILE_RS "RootConstants(num32BitConstants=12, b0), SRV(t0), SRV(t1), UAV(u0)"

cbuffer DetileParams : register(b0) {
    uint width;
    uint height;
    uint block_w;
    uint block_h;
    uint pitch_blocks;
    uint block_log2;
    uint tail_x;
    uint tail_y;
    uint mip_base;
    uint dst_row_pitch;
    uint element_bytes;
    uint z_pat;
};

ByteAddressBuffer tiled_src : register(t0);
StructuredBuffer<uint> pattern_xy : register(t1);
RWByteAddressBuffer linear_dst : register(u0);

uint tile_offset(uint x, uint y) {
    uint tx = x + tail_x;
    uint ty = y + tail_y;
    uint bx = tx / block_w;
    uint by = ty / block_h;
    uint lx = tx % block_w;
    uint ly = ty % block_h;
    uint blocks = by * pitch_blocks + bx;
    return mip_base + (blocks << block_log2) + (pattern_xy[lx] | pattern_xy[block_w + ly] | z_pat);
}

uint load_u8(uint byte_off) {
    uint word = tiled_src.Load(byte_off & ~3u);
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uint load_u16(uint byte_off) {
    uint word = tiled_src.Load(byte_off & ~3u);
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFFFu;
}

[RootSignature(DETILE_RS)]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint y = tid.y;
    if (y >= height) {
        return;
    }

    if (element_bytes == 16u) {
        uint x = tid.x;
        if (x >= width) {
            return;
        }
        uint src_off = tile_offset(x, y);
        uint dst_off = y * dst_row_pitch + x * 16u;
        linear_dst.Store4(dst_off, tiled_src.Load4(src_off));
    } else if (element_bytes == 8u) {
        uint x = tid.x;
        if (x >= width) {
            return;
        }
        uint src_off = tile_offset(x, y);
        uint dst_off = y * dst_row_pitch + x * 8u;
        linear_dst.Store2(dst_off, tiled_src.Load2(src_off));
    } else if (element_bytes == 4u) {
        uint x = tid.x;
        if (x >= width) {
            return;
        }
        uint src_off = tile_offset(x, y);
        uint dst_off = y * dst_row_pitch + x * 4u;
        linear_dst.Store(dst_off, tiled_src.Load(src_off));
    } else if (element_bytes == 2u) {
        uint x0 = tid.x * 2u;
        if (x0 >= width) {
            return;
        }
        uint v0 = load_u16(tile_offset(x0, y));
        uint v1 = (x0 + 1u < width) ? load_u16(tile_offset(x0 + 1u, y)) : 0u;
        uint dst_off = y * dst_row_pitch + tid.x * 4u;
        linear_dst.Store(dst_off, v0 | (v1 << 16u));
    } else if (element_bytes == 1u) {
        uint x0 = tid.x * 4u;
        if (x0 >= width) {
            return;
        }
        uint b0 = load_u8(tile_offset(x0, y));
        uint b1 = (x0 + 1u < width) ? load_u8(tile_offset(x0 + 1u, y)) : 0u;
        uint b2 = (x0 + 2u < width) ? load_u8(tile_offset(x0 + 2u, y)) : 0u;
        uint b3 = (x0 + 3u < width) ? load_u8(tile_offset(x0 + 3u, y)) : 0u;
        uint dst_off = y * dst_row_pitch + tid.x * 4u;
        linear_dst.Store(dst_off, b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    }
}
