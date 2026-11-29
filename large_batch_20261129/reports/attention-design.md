# B64 fixed-row sliding attention

The isolated adapter in `src/large_attention.py` executes one forward grid `(1,13,B)` and one combine grid `(8,1,B)` for every batch1..64. It replaces the existing multiple B16 launches and output concatenation without changing per-row attention arithmetic. Scratch outputs remain independent per row and per invocation; it does not modify persistent KV.

The source transformation expands the sole PTX parameter array from7424 to29696 bytes (64 ×464 bytes). The complete instruction body is byte-identical to the frozen B16 PTX; parameter addressing already uses `ctaid.z` and464-byte row stride. Frozen forward/combine host parameter makers and dynamic shared-memory sizes are reused.

CUDA12.9 ptxas compiled both enlarged kernels with the exact frozen flags (`-arch=sm_80 -O3 --fmad=true -v`). Generated PTX, cubins, compiler stdout/stderr, frozen-source hashes, unchanged-body hashes and compiler version are recorded under `build/attention64/`. Existing build directories are never overwritten; compile errors and timeouts retain their logs and failed receipts. The runtime verifies build and binary identities before loading.

Import initializes no CUDA and does not import Torch. Six CPU regressions passed: B64 parameter offsets/pointers and bounds; host-pack failure; layout/metadata rejection; header-only PTX changes; corrupt binary rejection; import safety. All three Python files AST-parse.

No GPU kernel was executed by this implementation task. Enlarged-parameter driver launch compatibility, numerical equivalence (including ragged/inactive length1), capture lifetime, memory safety and performance still require the parent’s guarded real-model probe. No speedup is claimed.

Integration: prepend this `src/` to import path, replace `fixed_rows16.attention` with `large_attention.attention` before graph capture, and restore afterward. Optional `large_attention.DISPATCHES` accepts any `.append(dict)` sink; `OBSERVER` matches frozen `(q,k,v,lengths,po,pl,out,lse)`. Include all files in `build/attention64/`, the frozen PTX sources and its `build.json` in the guarded source/input manifests.
