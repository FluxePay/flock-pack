# BN254 Groth16 in Flock

`VerifierCircuit::synthesize(builder, vk)` retains the ordinary fixed-key verifier with one canonical Fr public input, encoded as four little-endian u64 words. `populate` supplies a private variable proof. Canonical field encodings, curve equations, G2 subgroup membership and canonical infinity semantics are constrained.

`BatchVerifierCircuit::synthesize(builder, vk, count)` accepts a positive fixed count and one trusted verification key. `populate(witness, proofs, scalars)` requires exactly that many independent proofs and scalars. The public statement is exactly 4*count ordered u64 words. A singleton uses the ordinary verifier. Larger batches use one multi-Miller loop over count+3 pairs and one final exponentiation.

The transcript is `u64(22) || ordinary-bn254-groth16 || 00 00 || G1(alpha) || G2(beta) || G2(gamma) || G2(delta) || G1(K0) || G1(K1) || u64(count)`, followed by ordered `G1(A) || G2(B) || G1(C) || Fr(public)` records. Every integer is little endian. Fq and Fr occupy four canonical u64 limbs. Points start with a u64 infinity flag, then x/y limbs (Fq2 components c0,c1). Infinity coordinates are zero; flags derive from the constrained points. Transcript length is 664+312*count bytes. Key, framing, count and padding are fixed cells; proof and public values share the verification wires.

Standard constrained BLAKE3 tree/XOF yields independent 16-byte slices. Each coefficient is `rho = 1 + LE128(slice)`, in [1,2^128]. There is no caller seed. The existing 16,384-bit compression template is used unchanged, with explicit 64/128-bit bridges and global copy constraints. Native hash calls supply advice only.

The equation is the product of e(rho_i*A_i,B_i), e(S*K0+T*K1,-gamma), e(sum rho_i*C_i,-delta), and e(S*alpha,-beta), equal to one. S=sum rho_i and T=sum rho_i*x_i in Fr. The internal multiply-accumulate table proves the full integer identity t+rho*x=q*r+next with canonical x,t,next, 1<=rho<=2^128 and 0<=q<=2^128. It uses 384 reconstruction bits and constrains both highest bits to zero. Group coefficient multiplication consumes 129 bits justified by the constrained hash conversion. General modulus-bearing Fr arithmetic remains supported; inverse operations are explicitly Fq.

For a fixed invalid batch, independent ideal-XOF coefficients give false acceptance probability at most 2^-128. With Q complete-transcript oracle queries, the conditional bound is epsilon_outer+(Q+1)*2^-128+epsilon_hash_model. This assumes a classical random oracle and the applicable outer knowledge/extraction guarantee for private witnesses. It is not an unconditional BLAKE3 security claim.

`backend::Geometry::for_trace` derives capacity, padded and dense domains, and copy-cell dimensions before large sparse matrices. Production measurements and acceptance status live in the weighted evidence directory. Performance is not implied by pairing counts. Frozen-source SPEC, independent QUALITY and parent proof/replay gates remain required.

SnarkPack operational admission: `circuit::EnforcedAttempt::current()` reads actual Linux controls; `proof_preflight(&geometry, &attempt)` returns private `Admission`; `Circuit::compile(admission)` binds complete geometry. Emit, compile, prove and verify recheck controls. `profile_preflight` checks only registered prover/verifier profile and grinding; it grants no execution permission. Small backend callers retain `Admission` and call `recheck(&geometry)` around constructor/prove/verify.

`Admitted(r) ⇒ ContainedAttempt(r)`. `Admitted(r) ⇏ Fits(r)`. Whole-runtime upper stays unknown. Existing `allocation_floor` stays payload minimum; cap is enforced attempt limit. Neither policy rejection nor resource abort proves a hardware minimum.

Worker needs fully visible cgroup v2, protected root-owned read-only hierarchy, nonroot UID/GID without supplementary privileges, empty capabilities, no_new_privs, ordinary pages, finite memory.max, memory.high=max, swap0, group OOM, and finite pids.max ≤128. AS/DATA soft and hard limits must be unlimited. Any missing/malformed control fails closed. Every visible ancestor max/high and task limit participates. For cap L, current worker charge c, and minimum external headroom E: `c≤L ∧ E≥(L−c)+ceil(L/5)+8GiB`. Retained allocations consume same cap across warmup+3; no fresh allowance per call. Changed PID, cgroup inode, geometry, controls or pressure counters invalidate attempt.

Existing `snarkpack_run` orchestration launches sequential systemd transient services. Root controller runs in its own finite-deadline system service; workers use dedicated unprivileged UID/GID. Required environment:

| Variable | Meaning |
| --- | --- |
| `SP_CONTROLLER_UNIT` | Actual active controller `.service`; each worker binds lifecycle to this unit |
| `SP_MEMORY_MAX_BYTES` | Positive finite total worker charge limit; live reserve checks still mandatory |
| `SP_CHILD_TIMEOUT_SECONDS` | Positive per-child deadline, at most 86400 seconds |
| `SP_WORKER_UID`, `SP_WORKER_GID` | Dedicated nonzero IDs; no supplementary groups |
| `RAYON_NUM_THREADS` | Exact pool count: local 2, campaign 32 |
| `SP_ARTIFACT_DIR` | Fresh output directory; evidence writes use create_new |
| `SP_REPLAY_EXE` | Independently source-built integration-test executable, separate target directory |
| `SP_SRS_PATH`, `SP_PIN_PATH` | Existing capacity65536 group-only setup and separate caller pin; pin outside artifacts |
| `SP_MAX_PROOF_BYTES` | Caller-selected outer decoding bound |

Controller uses systemd `MemoryMax`, `MemoryHigh=infinity`, `MemorySwapMax=0`, `OOMPolicy=kill`, `TasksMax=128`, `ProtectControlGroups=yes`, empty capability sets and `NoNewPrivileges=yes`. Child shell stays idle after test exit so parent can read final counters. Parent samples once per second; sampling and guard overhead remain in joint-wall remainder where applicable. Stop/reap/empty-group verification precedes next child. Controller death or deadline stops bound worker services. Any unreadable final events, resource pressure, timeout or partial replay prevents batch completion.

Run `sp_live_controls` under controller with 256MiB worker cap: actual protected 64MiB retained allocation plus capped 512MiB failure. Run `small_actual_backend_prove_save_reload_timing_and_hostile_bindings` with 4GiB cap and independent replay executable: registered primitive warmup+3, save/reload and public/encoding/root/copy/PCS attacks. Primitive success is orchestration evidence only. Separate RLIMIT_AS child tests are supplemental OS tests; they do not satisfy protected-cgroup or proof gates. Then existing `sp_one` owns ordinary full B2 followed by own-key mixed B4; `sp_powers` owns sequential admitted shapes. No full aggregate compile/proof belongs on the 62GiB local host.
