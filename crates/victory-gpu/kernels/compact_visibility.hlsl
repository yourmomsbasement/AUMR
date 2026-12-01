// Phase 7e SHR-L1 kernel: stable visibility compaction into D3D12
// DrawIndexedArguments (20 bytes) + GPU-written indirect count.
// Preserves exact CPU iteration order within each block and across blocks
// via hierarchical exclusive scan (pass 1: block_scan, pass 2: scatter).
// Leaves output tail beyond `OutCount` untouched.

#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1)"

struct ObjectRecord {
    uint index_count;
    uint first_index;
    int  base_vertex;
    uint first_instance;
};

struct DrawIndexedArgs {
    uint index_count;
    uint instance_count;
    uint first_index;
    int  base_vertex;
    uint first_instance;
};

cbuffer Params : register(b0) {
    uint ElementCount;
    uint OutputCapacity;
};

StructuredBuffer<uint>         Visibility   : register(t0);
StructuredBuffer<ObjectRecord> Objects      : register(t1);
StructuredBuffer<uint>         BlockOffsets : register(t2); // Exclusive prefix sum of block counts
RWStructuredBuffer<DrawIndexedArgs> OutCmds : register(u0);
RWByteAddressBuffer            OutCount     : register(u1);

groupshared uint s_scan[256];

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint idx = dtid.x;
    uint active = (idx < ElementCount && Visibility[idx] != 0) ? 1u : 0u;
    s_scan[gtid] = active;
    GroupMemoryBarrierWithGroupSync();

    // Hillis-Steele inclusive scan inside the 256-thread workgroup.
    [unroll]
    for (uint offset = 1; offset < 256; offset <<= 1) {
        uint v = (gtid >= offset) ? s_scan[gtid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        s_scan[gtid] += v;
        GroupMemoryBarrierWithGroupSync();
    }

    uint local_exclusive = s_scan[gtid] - active;
    uint base_out = BlockOffsets[gid.x];

    if (active != 0) {
        uint dst = base_out + local_exclusive;
        if (dst < OutputCapacity) {
            ObjectRecord rec = Objects[idx];
            DrawIndexedArgs cmd;
            cmd.index_count = rec.index_count;
            cmd.instance_count = 1u;
            cmd.first_index = rec.first_index;
            cmd.base_vertex = rec.base_vertex;
            cmd.first_instance = rec.first_instance;
            OutCmds[dst] = cmd;
        }
    }

    // Last thread of the final group publishes the exact total count (clamped to capacity).
    uint total_groups = (ElementCount + 255u) / 256u;
    if (ElementCount == 0 && gid.x == 0 && gtid == 0) {
        OutCount.Store(0, 0u);
    } else if (gid.x + 1u == total_groups && gtid == 255u) {
        uint total = min(base_out + s_scan[255], OutputCapacity);
        OutCount.Store(0, total);
    }
}
