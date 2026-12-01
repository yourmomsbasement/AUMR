// Phase 7e SHR-L1 kernel: exact integer Boolean any() reduction.
// Writes a single 4-byte u32 (0 or 1) to `Result[0]`.
// Caller clears `Result[0]` to 0 before dispatch with a UAV barrier.
// Uses a grid-stride loop so Dispatch(x, 1, 1) never exceeds 65,535 groups.

#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint ElementCount;
    uint StrideGroups; // Total dispatched threads = min(ceil(ElementCount/256), 65535) * 256
};

StructuredBuffer<uint> Input : register(t0);
RWByteAddressBuffer Result : register(u0);

groupshared uint s_any;

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        s_any = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    if (ElementCount > 0) {
        uint found = 0;
        uint step = max(StrideGroups, 256u);
        for (uint i = dtid.x; i < ElementCount; i += step) {
            if (Input[i] != 0) {
                found = 1;
                break;
            }
        }
        if (found != 0) {
            InterlockedOr(s_any, 1u);
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && s_any != 0) {
        Result.InterlockedOr(0, 1u);
    }
}
