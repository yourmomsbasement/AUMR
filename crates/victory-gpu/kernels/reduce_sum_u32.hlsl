// Phase 7e SHR-L1 kernel: exact wrapping u32 sum reduction.
// Writes a single 4-byte u32 sum into `Result[0]`.
// Caller clears `Result[0]` to 0 before dispatch with a UAV barrier.
// Grid-stride loop keeps group count <= 65,535 for arbitrary element counts.

#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint ElementCount;
    uint StrideThreads;
};

StructuredBuffer<uint> Input : register(t0);
RWByteAddressBuffer Result : register(u0);

groupshared uint s_sum[256];

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    uint local = 0;
    if (ElementCount > 0) {
        uint step = max(StrideThreads, 256u);
        for (uint i = dtid.x; i < ElementCount; i += step) {
            local += Input[i];
        }
    }
    s_sum[gtid] = local;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint offset = 128; offset > 0; offset >>= 1) {
        if (gtid < offset) {
            s_sum[gtid] += s_sum[gtid + offset];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid == 0 && s_sum[0] != 0) {
        Result.InterlockedAdd(0, s_sum[0]);
    }
}
