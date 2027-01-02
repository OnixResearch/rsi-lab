# Environment

Build and run host: chosen with `REMOTE_HOST` for `scripts/remote.sh`. The research runs on the
**DGX Sparks** now (`REMOTE_HOST=gb10-node-3` and `REMOTE_HOST=gb10-node-2`, see
[DGX Sparks](#dgx-sparks)). The script also knows **linux-host-a**, its default when `REMOTE_HOST` is
unset (offline from 2026-09-26, back online at a 2026-10-15 probe; known blocker #7), and
[bonsai](#bonsai), used briefly before the Sparks.
Develop on the local machine (linux-host-b), then sync and run on the host with `scripts/remote.sh`.
The bonsai and DGX Sparks sections give their own observation dates; everything else was observed
on 2026-09-26 unless dated otherwise or marked [inferred].

## Reaching linux-host-a

- Tailscale node `linux-host-a` (MagicDNS `linux-host-a.bison-tailor.ts.net`, 100.82.25.30 via
  `/etc/hosts`). Its NixOS hostname is `linux-host-a`. User `brittonr`, login shell fish.
- The host key is pinned by clan in `/etc/ssh/ssh_known_hosts` as `100.82.25.30,10.10.10.2,linux-host-a`.
  `~/.ssh/config` is a read-only home-manager symlink, so it has no `linux-host-a` block. The
  options are in `scripts/remote.sh` instead. Plain ssh:

  ```sh
  ssh -o HostKeyAlias=linux-host-a -o IdentitiesOnly=yes -i ~/.ssh/framework \
      -o ConnectTimeout=180 -o ServerAliveInterval=10 user@linux-host-a
  ```

- yubikey-agent answers "agent refused operation", so use `~/.ssh/framework`, which is an
  unencrypted ed25519 key, with `IdentitiesOnly`.
- **The link is unreliable.** From 12:50 to 13:05 EDT traffic went through the Tailscale DERP relay
  (nyc):
  - Round-trip time was 3–9 s with 60 % ICMP loss.
  - ssh opened the TCP connection, then failed with "timed out during banner exchange" at 30 s and at 90 s.
  - One login succeeded after 163 s. Its multiplexed master connection then died with "broken pipe".
  - According to Prometheus, the host was idle during this time (load ~2, 50 GiB free), so the
    problem was the network path, not the host.
  - From about 13:40 Tailscale found a direct UDP path (via 71.247.93.55). Round-trip time dropped
    to 52 ms, and sync plus run takes about 1 s.
- **LAN fallback through workstation-host** (not yet verified): linux-host-a's home-LAN address is
  192.168.1.239 (given by the user), on workstation-host's 192.168.1.0/24. linux-host-b reaches
  workstation-host over Tailscale; the jump uses the `workstation-host` block in `~/.ssh/config`.

  ```sh
  REMOTE_JUMP=workstation-host REMOTE_HOST=192.168.1.239 REMOTE_HOST_KEY_ALIAS=linux-host-a \
      scripts/remote.sh run 'hostname'
  ```

  - `scripts/remote.sh` maps only `REMOTE_HOST=linux-host-a` to `HostKeyAlias=linux-host-a`, so set the
    alias as above. With zero-Nix Mantle (`mantle.ncl` / `mantle.devshell.ncl`), no Nix daemon or
    substituter cache workaround is needed on any host (`ROCPROFILER_REGISTER_ENABLED=0` is exported
    directly by `mantle.devshell.ncl`).
  - Plain ssh: the ssh command at the top of this section plus `-J workstation-host`, targeting
    `user@192.168.1.239`.
  - On 2026-09-27 from 11:30 to 11:46 EDT linux-host-a did not answer at that address (Known
    blockers, item 7), so this path has not carried a session yet.
- Paths that did not work:
  - `tailscale ssh`: `RunSSH=false` on linux-host-a (tailscale 1.102.3). It falls back to OpenSSH and
    fails the host-key check.
  - `linux-host-a.local`, `linux-host-a.local`, `*.clan`: none resolve from linux-host-b. linux-host-b is on
    192.168.0.0/24 behind Starlink CGNAT; linux-host-a's LAN addresses are 10.10.10.2 on the
    Thunderbolt bridge and 192.168.1.239 on the home LAN.
  - Jumping through workstation-host, which shares that Thunderbolt link: its ssh stalled during the
    same bad period. The alternative, `REMOTE_JUMP=workstation-host REMOTE_HOST=10.10.10.2`, does
    not work right now: workstation-host's Thunderbolt bridge has no carrier (Known blockers,
    item 7).

## bonsai

The build/run host on 2026-09-27 while linux-host-a was offline, until the research moved to the
[DGX Sparks](#dgx-sparks) later that day. Observed on 2026-09-27.

- **Reaching it**: `REMOTE_HOST=bonsai scripts/remote.sh …`, with no other variable.
  - Tailscale node `bonsai`, 100.126.162.16, on a direct path via 71.247.93.55: 56 ms from
    linux-host-b. User `brittonr`, login shell fish.
  - `~/.ssh/config` has a `bonsai` block (HostName 100.126.162.16, `~/.ssh/framework`). The clan
    pin `100.126.162.16,bonsai` matches it, so no `HostKeyAlias` is needed.
  - `britton-gpd` in `~/.ssh/config` points at the same IP; the tailnet node of that name is
    stale.
  - While a large download fills bonsai's Wi-Fi, a new ssh connection can take more than 3 s
    (one with `ConnectTimeout=3` timed out). remote.sh's 180 s timeout and shared connection
    absorb this.
  - **The Wi-Fi is unreliable.** On 2026-09-27 afternoon throughput fell from about 16 MiB/s to
    1–5 MB/s, gateway RTT reached 261 ms, DNS lookups failed at 13:19, and at about 13:49 EDT
    bonsai dropped off both Tailscale and the LAN (no ARP answer at 192.168.1.36). Run long
    work as `scripts/remote.sh job`, never as a plain `run`.
  - **2026-10-06 rsi7 CHECK reachability blocker:** at 12:57:48 UTC,
    `tailscale status --json` reported Bonsai Offline, last seen
    12:50:00.1 UTC. Direct SSH to 100.126.162.16 timed out; a bounded
    `tailscale ping` had no reply. From trusted `workstation-host`, ARP
    briefly reported 192.168.1.36 reachable, but ICMP returned 0/2
    and strict pinned-key SSH via `-J workstation-host -o HostKeyAlias=bonsai
    -o StrictHostKeyChecking=yes` timed out during the banner, then
    returned `No route to host` by 13:04:33 UTC. Bounded
    `bonsai.local` resolution also timed out. This establishes **no
    working observed path**, not a CHECK job outcome or machine failure;
    no remote CHECK marker/lock/receipt or current GPU state was read.
    Retain the one-shot runner and FIT source/weights unchanged. After
    reconnection, inspect terminal marker, process lock, source-bound
    receipts and GPU before any continuation; no new Bonsai GPU job
    while unreachable.
    At 14:46:16 UTC Bonsai was again Offline with `LastSeen=14:00:24.1Z`;
    a new strict pinned-key LAN SSH still returned `No route to host`.
    The intervening tailnet contact does not prove CHECK progress.
  - **2026-10-07 reconnect and detached continuation guard:** strict
    tailnet SSH again reached `bonsai` at 17:42:19 UTC. Bonsai's
    `sshd-session` journal shows both client `100.108.13.4` sessions
    closed at 2026-10-06 13:22:24 UTC, before the original p0016
    native log/arms completed at 13:26:42 UTC and its v5 marker ended
    `FAILED phase=native-p0017 exit=141` at 13:27:12 UTC. This supports
    an SSH/SIGPIPE prephase interruption [inference], not CHECK NO_GO.
    `Linger=no` makes a transient `systemd-run --user` job an unsafe
    SSH-independent guarantee; effective `KillUserProcesses=false`.
    A CPU-only `nohup setsid` canary with stdin `/dev/null` and both
    output streams redirected to a private regular log survived its
    initiating SSH closing and wrote `DETACHED_SURVIVED` 12 seconds
    later, observed from a fresh SSH session. The versioned attempt02
    launcher uses that exact detachment pattern and rechecks host
    AC/idle GPU/memory and both process locks; it remains **unlaunched**
    pending independent exact-plan method GO.
    The first v6 attempt02 plan was rejected for stale source pins;
    versioned v7 plan
    `bba7ecbf4ac83a92915c4bdb714928f8829fa4e1bea700e70aebffce8986d281`
    received independent **NO_GO**: global shell noclobber caused the
    original memguard watchdog to fail rewriting its private low-water
    file. The v8 candidate leaves shared helper SHA-256
    `1fdb91c543603b60076080db2b48ddf2811b741f16fb75203ff0d06531a78fcc`
    unchanged, scopes noclobber to exclusive artifact creation, and
    calls memguard directly in the signal-forwarding shell. Before any
    v8 plan was authored, a CPU-only proof saw both the normal low-water
    report and expected exit 76 with a killed CPU child at an artificial
    memory threshold. Neither rejected version started a GPU job, and v8 remains
    unlaunched pending independent exact-plan method GO.
    The single v8 CPU-only plan author exited zero, froze
    [attempt02 plan](../runs/coord/rsi_route_20261007/check-resume-plan-v8.json)
    SHA-256 `a3c6cbaccf9edbaf5f2d1722185d3886208d2387ab899362021e20a18b3d2a5e`,
    and created no new GPU arm.
    Independent review then found both versioned v8 shell files were
    mode `0644`: `nohup setsid` would fail to execute the runner.
    Runner and launcher are now `0755` both locally and on Bonsai,
    with their plan-pinned content SHAs unchanged. Directly executing
    the runner with no `run` argument returned its expected early
    argument-guard exit 2 before any lock or GPU. The independent
    reviewer repeated mode/hash verification and a detached
    SSH-independent CPU canary that directly executed that guard,
    slept 12 seconds after the initiating SSH closed and was observed
    from fresh SSH with no CHECK lock, marker, console, new arm or
    heldout artifact. Reviewer-authored
    [method receipt](../runs/coord/rsi_route_20261007/check-resume-method-audit-v8.json)
    SHA-256 `7cfebfa93539fcda45992f77010808a23f1553caf00ed71bc6703df5dbf33f00`
    passed source `reviewed()` under CPU memguard: **technical
    continuation method GO only, not CHECK GO or heldout release**.
    On the user's exact v8-only authorization, point-of-risk checks
    confirmed Bonsai AC, idle GPU, free original CHECK lock, 35.1 GiB
    MemAvailable and all pinned hashes/modes; CPU preflight validated
    34 retained native arms. One `nohup setsid` attempt02 actor launched
    as PID `1925802` with stdin `/dev/null`, output isolated to
    `check-resume-v8-console.log`. The original v5 FAILED marker is
    preserved. `validate-only` and first new `native-p0017` both
    completed with exit 0 and SHA-bound logs; the latter produced both
    batch16/solo native arm SHA matches without a global source-fidelity
    or CHECK verdict. Heldout remains sealed.
    Subsequently all p0017–p0038 native phases completed and the
    original global native gate exited zero. Its
    `check-native-fidelity-v5.json` SHA-256
    `8aa4aacc4b3bfcdcb0dd3a7e8f9a881da8984f3d1b35ffb8df13143c102997c8`
    covers 78/78 native arms and zero source drift; Bonsai AC was
    online and MemAvailable 36,240,088 KiB at the gate. This only
    permits the original forced alternatives, not CHECK GO/heldout.
    All 39 forced phases plus original finalize/evaluate subsequently
    completed. Independent source audit confirmed the terminal v8
    `COMPLETE` marker SHA-256
    `d9a4b40388e5ef0ab17dbe9e422bed8b068eca1ff72ec09b107fbc1ec346c950`,
    66 phase-log SHA bindings, native/spillover source GO and the
    one-time TRAIN CHECK GO report SHA-256
    `f1d3bb48fbcc0f18d6bfbb822ec4c73700dc0059d024612061aee5d27b639170`.
    The original v5 marker remains FAILED and heldout-v1 does not admit
    v8; at this CHECK terminal, heldout remained sealed pending a
    separate versioned gate, independent method audit and explicit approval.
  - **2026-10-08 Bonsai rsi7 heldout v2 pre-payload technical failure, not a VAL outcome.**
    The immutable r4 release plan SHA-256
    `493c2f881ac3a4320d252cee13e368e86fb6a261826a0a4c777a72a82d85eb98`
    and independent method-GO receipt SHA-256
    `7bccaa205c5a730c0d6c0082c93b6dc7c49541d6c01091ce3b3e1b99a5348975`
    matched locally and on Bonsai, along with the release source
    `5c55a0bf7cd2f9bbd8aa8321dd011b6d5af137068fb150013c6089f591cf3ccc`,
    heldout source
    `27e3536b77b079663e72ec4144a2add35620bd84fbc623aa8c134e3342170ea4`
    and executable runner
    `afe108ce1c1dca8cb8a80c8ee1c5f7a3f4d7277ac03a10a61bb0eee3276ae435`.
    Original v5 FAILED and v8 CHECK terminal/report SHAs and selected bundle
    were unchanged. A separate CPU-only `authorize(pristine=True)` passed
    before launch. At the one-shot launch gate, AC was online, MemAvailable
    was 36,760,968 KiB, the pinned `/dev/kfd` fuser had no holder, both
    CHECK locks and the v1 heldout lock were free, and the v1/v2
    status/pool/plan/embed/cache/candidate/result namespaces were pristine.
    The sole `nohup setsid` actor began at 04:48:17 UTC as PID/SID
    `2131513` (PPID 1 after SSH closed), with stdin `/dev/null` and
    isolated stdout/stderr. The required launch console
    `heldout-v2-console.log` (mode 0600, 3,235 bytes, SHA-256
    `3d247b6bb44af4887f4159b81592c636e9e79f64cf33db1964395b067f7d6872`)
    itself matched the runner's `heldout-v2-*.log` pristine-embargo glob:
    the runner's repeated CPU authorization raised
    `ValueError: heldout actor phase log exists before release` before
    creating a status marker or entering freeze. By 04:50:43 UTC PID
    `2131513` had exited; its exact numeric exit code was not captured
    by the detached parent, and the runner's EXIT trap was not installed
    before authorization. No freeze/embed/evaluate phase log, heldout
    pool, plan, embed, cache, candidate or result exists; no heldout
    model/root/GPU phase began. The preserved v1/v2 lock inodes
    `15765027`/`15765028` were free with no open PID, and `/dev/kfd`
    still had no holder. This is a launch-console/source-guard contract
    failure, **not** CHECK NO_GO or heldout acceptance evidence; no retry,
    gate/runner edit or second GPU actor followed. The separate Spark
    DeepSeek containers remained running under `unless-stopped` on all
    three hosts; e442's mesh service remained active at PID `1412866`
    and `/v1/models` returned HTTP 200 with `deepseek-v4.1-flash`.
  - **2026-10-08 Bonsai rsi7 heldout v4 import-contract failure before VAL, not a validation result.**
    The distinct r6 release plan SHA-256
    `0b6662086f1c0084024080ffc94a75e8441b45e880a3c4e33d6bf5334ad08635`,
    CPU-only proof SHA-256
    `703c1ed4d6a38b90ca59b532382f324ab92284d9105f6e9da4d088cb34d74a92`
    and independent method-GO receipt SHA-256
    `7175c33e188aec74fd8e31ab62f0e9233c828efd9077875192ac502e1faf6bd2`
    matched locally and on Bonsai. Source, actor, executable Bonsai runner
    and launcher SHAs were respectively `b085839517910b0918adf38ffd5d146aec60690cee815bdd8552b9e6d3999e5a`,
    `61cfcfaeb865263b62595cd0f9083867688d51d7b3e46871c9d32f6c611c8cb8`,
    `ee96b96bf0eb7adc3e2a5d72bbc5408dcb4f880e497849bc563e0235a129546a`
    and `a01c24785d7e7a014fdf54e36fcd4adedf1d1f2aa28998296ad8dd487963e210`.
    Failed v2 console, v8 CHECK terminal/report and selected bundle remained
    pinned; a separate private-runtime CPU-only
    `authorize(pristine=True, launch_console=False)` passed. Immediately
    before the sole approved launcher call, Bonsai had AC online,
    36,787,720 KiB MemAvailable, no `/dev/kfd` holder, free v5/v8 CHECK
    and v1/v2 heldout locks, and pristine v1–v4 payload/output namespaces
    apart from the preserved v2 console/locks. The sole detached actor
    began at 05:58:56 UTC as PID/SID `2166241` (PPID 1); its exclusive
    console and new v4 lock were regular mode-0600 files. The runner's
    source-bound CPU authorization passed and created the reviewed header
    marker at 06:04:36 UTC. The subsequent freeze subprocess failed
    **during `heldout_v4.py` import**, before entering `freeze()`:
    the pinned private adapter lacks `rwkv_clm_adapter.train.coop`,
    while actor line 37 imports `train.coop.bundles`; the host checkout's
    module is outside that pinned private runtime. The prior CPU proof
    imported the release gate, not the actor's complete import closure.
    The preserved [`heldout-v4.status`](../runs/coord/rsi_route_20261007/heldout-v4.status)
    ends `status=FAILED phase=freeze exit=1` (SHA-256
    `bb10e85c4c26667c69b3345b42c613aae49411d023b22ff65241e10340027e78`);
    the [`freeze log`](../runs/coord/rsi_route_20261007/heldout-v4-freeze.log)
    SHA-256 is `cd5e5e1512ec0e409a095ae9d903535f6464ffed3f9258906621caaa43cfc7e2`,
    and the [`console`](../runs/coord/rsi_route_20261007/heldout-v4-console.log)
    SHA-256 is `2465f382006b64f37002f7d6870632c74726a0489784520a7bc2607080613871`;
    exact bytes are retained both locally and on Bonsai. No fresh heldout
    pool, plan, embed, cache, candidate, original/candidate outcome, result,
    embed/evaluate log, model or root was opened. After exit, PID was absent,
    `/dev/kfd` had no holder, all CHECK and v1/v2/v4 heldout locks were free,
    AC remained online, MemAvailable was 36,808,288 KiB, and the original
    selected bundle SHA was unchanged. The three Spark DeepSeek nodes were
    not altered; e442 `/v1/models` still returned HTTP 200 with
    `deepseek-v4.1-flash`. **No GPU retry**: a separate versioned import
    correction, full CPU-only actor import proof, independent review and
    new exact director approval are required before any further launch.
  - **2026-10-08 Bonsai rsi7 heldout v5/r7 authorized one-shot launch.**
    The corrected release gate, actor, private-runtime-compatible candidate
    helper, executable runner and launcher had local/Bonsai SHA-256 values
    `02c5e34c7d0351b7bea75647416a33ce5437367db752139ddda7c3fdbb7caf1f`,
    `bb29ffc8d6f739398dcf6e502cbe3e6380deb7ac213c0d3be0106154ab3e8538`,
    `a6c4d400be65b06856d3d52af2d269c19b3c176220a8ba4c73807dd14b96a362`,
    `3aef71135f0ed0a24b0904f392b5f39f917de80242801140aa57e7fd883dfb8c`
    and `6bc3b58e79c3a3c5911b5425645bf466df56fbfdd6e28d28820746f1a64e59d8`.
    The [r7 plan](../runs/coord/rsi_route_20261007/heldout-v5-release-plan-r7.json)
    SHA-256 was `4218e22e4ebc9bc1c3033a40c1aa20f83aa35d2d42da32bffb7ead332b09c0f4`,
    the [CPU proof](../runs/coord/rsi_route_20261007/heldout-v5-cpu-proof-r7.json)
    `03c44eb8a639aad49a2350d38325c6c10e8edf26b803c299f905a903a57097f5`,
    and independent [method GO](../runs/coord/rsi_route_20261007/heldout-v5-method-audit.json)
    `3a2908d095c56210767b135e6e303da2283d0831836e9054e6d7d1dab9b3c2a1`.
    Both hosts checked all 29 current/failed-attempt/CHECK/selected-bundle/helper pins as
    regular non-symlink files. Under the exact pinned private Bonsai runtime, a separate
    CPU-only `authorize(pristine=True, launch_console=False)` and **full v5 actor/helper
    import** returned GO with 59 private adapter modules and no heldout payload.
    Immediately before the single approved SSH launcher invocation (06:54:34 UTC),
    Bonsai had AC online, 36,660,484 KiB MemAvailable, no `/dev/kfd` holder,
    free v5/v8 CHECK and v1/v2/v4 heldout locks, and absent v1–v5 payload/output
    namespaces except frozen failed receipts. The detached v5 runner began at
    06:54:50 UTC as PID/SID `2194323` with PPID `1`; its exclusive console
    (inode `15765052`) and v5 lock (inode `15765053`) were regular mode-0600
    files. The in-run private actor import produced the source-bound header.
    The [frozen fresh64 plan](../runs/coord/rsi_route_20261007/heldout-v5-plan.json)
    SHA-256 was `501babf75cfe4c747421900f6fa164568924a7f98599636e17be63deea34578e`;
    64 ordered VAL UIDs `rsi7-heldout-000`–`063` had 64 distinct seeds from
    recipe seed `2026100702`, with zero prior-recipe seed or scenario
    collisions. The unchanged `source-plan.json` SHA-256 was
    `07eb855741152db753bdf88a1428b704b4c5e58a11f4cdc9493b089dc62a3d51`;
    frozen UID, episode-seed and scenario-list digests were respectively
    `22746b2231e30bda7f9bf1aa3c1e8d8658a70c94236b967e723a716b8bf2377d`,
    `ca673282f4a331e4209dea80cfaa64ab06ede28a1a1bb7de3d20fe834eed7870`
    and `6f6301d6673a855f27a899f4630dc5cdb98770a4b2a2132585277e9a318d070c`.
    Freeze and embedding exited 0; their
    [logs](../runs/coord/rsi_route_20261007/heldout-v5-freeze.log) and
    [embedding log](../runs/coord/rsi_route_20261007/heldout-v5-embed.log)
    have SHA-256 `3a66c16545d2b2fa77ced8583e3ebb94a75f032af230746ba2955886cbd7d351`
    and `ed6e441cf8c89c437791c6e58368bf3929999689ab1adf7e278640c5c0bdc02e`.
    The exposed pool/manifest/texts SHAs are respectively
    `3e35445d32a9c02113419d66dba539e6ad6db0d5f9856dc50bb178d2d71f2a1b`,
    `35de3d89edd31fbcf310dd0ad1d73c541fa71246136af9df311acb1b667647bb`
    and `d9c42cbe23954e96a5142feaa2bafd5db083e2d121fcd3a92c8ec2157bb9db4d`.
    The 3,040-text prehead receipt, frozen released head and 51,871,744-byte
    SQLite cache have SHAs `164c062ea8100aa7d51a1796d30d3f42c027e7af1c51eb8baff6e92cd8a18f48`,
    `c7b9da0f9ce926c436cb57ddc56558f2d1e89d4038cb22db2bef7177ecf3ae7b`
    and `60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`.
    **No paired VAL result:** the immutable
    [v5 marker](../runs/coord/rsi_route_20261007/heldout-v5.status) ends
    `status=FAILED phase=evaluate exit=1` (SHA-256
    `5d7365117fb0d8593762af95bdd29ddbad0e99f6863aa4a5c9a4e78e394360a5`);
    the [evaluate log](../runs/coord/rsi_route_20261007/heldout-v5-evaluate.log)
    SHA-256 is `45f3f27e0ecade53aaadc54adbeb73cec0f361eb4985a1dc49a6cb3161bf6faf`,
    and the [console](../runs/coord/rsi_route_20261007/heldout-v5-console.log)
    SHA-256 is `7790af22b5ef3ce1e4a58cb0401f7e27ab573771b180c0c2c0d150f71240f7e4`.
    The traceback is `heldout_v5.py:528`: after the selected-original
    multi rollout returned 64 unique episode records in memory,
    `routes_seen["helper"]` was zero. This is a **technical World-to-Service
    actor-view contract failure**, not evidence of no delegated work and not
    a candidate NO_GO: the v5 actor passed raw descriptive `World.Agent.role`
    as `view.actor`, while the pinned `context_route` and Service view parser
    require the runtime actor enum `worker` or `coordinator`. All 216 agents
    in the frozen 64 multi-agent scenarios omit an explicit `actor` field:
    Rust `ScenarioAgent.actor` therefore defaults to **Worker even when the
    descriptive role is `"coordinator"`**; Rust `DecisionPolicy::score_view`
    emits `view.actor.name()` and preserves the descriptive role separately.
    A role-string heuristic would also be incorrect. The v5 captured parity
    view used the same raw role and could not satisfy Service's actor parser.
    No original outcome file, candidate bundle/outcome, served-actions cache,
    paired report or promotion was created. All old/v5 and CHECK locks were
    free after exit, the pinned `/dev/kfd` fuser found no holder, AC remained
    online, the selected original bundle retained SHA-256
    `5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`,
    and e442 `/v1/models` still returned HTTP 200 with `deepseek-v4.1-flash`
    without changes to the Spark service. The six small failed-v5 marker,
    console, freeze log, frozen plan, embed log and evaluate log receipts are
    mirrored byte-for-byte locally and on Bonsai. No v5 relaunch, gate
    relaxation or cohort change is authorized; any distinct source-bound v6
    repair must preserve this frozen cohort and have independent review and
    a separate exact approval before GPU use.
  - **2026-10-08 Bonsai rsi7 heldout v6/r10 one-shot: technical premarker exit,
    not a VAL verdict.** The distinct actor-view repair preserved the failed-v5
    Fresh64 cohort and made a private writable copy of the sealed v5 prehead
    cache. The [r10 plan](../runs/coord/rsi_route_20261007/heldout-v6-release-plan-r10.json)
    SHA-256 was `1d469aad2ee94755428c6e8a4e73fb4489f1e7dcf174883a39919d9726772995`;
    the GPU-masked [CPU proof](../runs/coord/rsi_route_20261007/heldout-v6-cpu-proof-r10.json)
    was `4cd89100ff39c129a843663c914a2c4eb11b18a4ff48ecaadd4b7738a2213bc4`,
    and independent [method GO](../runs/coord/rsi_route_20261007/heldout-v6-method-audit.json)
    was `fc851650871ed4822ac1fd1ee7f6fc637cc389a2cf30efa2b602d6bcc9b5e6f0`.
    Immediately before the single exact-approved launcher call, 15 local/Bonsai
    shared pins and three Bonsai-only frozen payload pins matched as regular
    non-symlinks; AC was online, MemAvailable was 38,975,240 KiB, the pinned
    `/dev/kfd` fuser found no holder, the six CHECK/v1/v2/v4/v5 locks were free,
    v5 SQLite had no sidecars, and the v6 runtime namespace was absent. A
    separate CPU-only `authorize(pristine=True, launch_console=False)`, full
    actor/helper import under 59 pinned-private adapter modules, and actual
    Service-view helper, solo and default-worker/coordinator-role route probes
    all passed. The **only** launcher attempt detached runner PID/SID/PGID
    `2245749` with PPID `1`; its console and lock were regular mode-0600 files.
    That runner exited **before** a v6 status marker or evaluate log, original
    or candidate outcome, result, or private cache existed. The frozen 37-byte
    [console](../runs/coord/rsi_route_20261007/heldout-v6-console.log) contains
    only `hello from devenv` and `git version 2.55.0` (SHA-256
    `baaeadc6969b1d903a43207ecdd2a2356298af0b80d0a1928cb9f410396631d7`);
    its byte-identical local mirror is mode 0600. The empty Bonsai v6 lock has
    SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
    The frozen runner's `exec 2<"$run/.heldout-v5.lock"` rebound stderr to a
    read-only lock, hiding any traceback; it does **not** identify the underlying
    premarker gate error, which remains unknown. After exit, the frozen v5
    status/evaluate/plan/pool/embed/cache SHAs and selected-original bundle SHA
    `5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`
    remained unchanged, v5 SQLite still had no WAL/SHM sidecars, all old and v6
    locks were free, AC remained online, MemAvailable was 38,983,588 KiB, and
    the pinned `/dev/kfd` fuser again found no holder. e442 `/v1/models` still
    listed `deepseek-v4.1-flash`; we made no DeepSeek changes. **No paired VAL
    result, candidate GO/NO_GO, promotion, or second launch.** A distinct v7
    CPU-only diagnosis and FD-safe runner, independent method review, and a
    separate exact Main approval are required before any further GPU attempt.
  - **2026-10-08 Bonsai rsi7 v7/r2: newly approved sole one-shot runtime,
    terminal not yet established at launch inspection.** Main revoked the
    previous idle Ops launcher authority and appointed the source/docs owner
    sole executor; Ops confirmed no prior PID, CPU work or real namespace. A
    60-second standdown barrier and fresh Bonsai check found no old r2 PID,
    real console/lock/status or `/dev/kfd` holder. Twenty-four pinned
    regular non-symlink files matched locally and on Bonsai; another six
    sealed-v5 pool/embed/cache files matched on Bonsai, without copying those
    large frozen payloads locally. Immediately before the sole invocation,
    AC was online, MemAvailable was 38,974,224 KiB, the pinned fuser found no
    KFD holder, both CHECK and v1/v2/v4/v5/v6 locks were free, frozen v5
    SQLite had no sidecars, and the rejected r1 and fresh r2 runtime
    namespaces were absent. The independently reviewed
    [r2 plan](../runs/coord/rsi_route_20261007/heldout-v7-r2-release-plan-r2.json)
    SHA-256 `b019607de2948fac3aae78e272625bfbbdfa998620fd87062ad6e5e046ef9f8c`,
    [method](../runs/coord/rsi_route_20261007/heldout-v7-r2-method-audit.json)
    `5674faad607ab311468236933be0af70ace79b539e2a7b6695adb6e5cda787b3`
    and FD4 [CPU proof](../runs/coord/rsi_route_20261007/heldout-v7-r2-cpu-proof-r2.json)
    `75a7dbe5a60b20c35d5556923ca9d2246a2c06666ea3254fa163ae2888c9e627`
    were unchanged. A separate pinned-private, GPU-masked **actual**
    `authorize(pristine=True, launch_console=False)`, full actor/helper
    import under 59 private modules and six real Service helper/solo/default
    actor probes returned GO in a mode-0600
    [prelaunch CPU log](../runs/coord/rsi_route_20261007/heldout_v7_r2_prelaunch_cpu_authorize.log)
    SHA-256 `bfcad0911a4afb630e73980912f4117f92e5b024f5644c472da99ff833b40832`.
    After a new exact Main one-shot approval, the launcher was invoked
    **exactly once** and detached runner PID/SID/PGID `2290275` with PPID `1`.
    Its exclusive console and lock were born at 11:21:09 UTC as regular
    mode-0600 inodes `15765096` and `15765097`. The first immediate
    premarker inspection found no status yet. An inotify creation event
    subsequently exposed the exact source-bound in-run header with the
    reviewed plan/method, actor/helper/runner/launcher SHAs and frozen
    CHECK terminal/result. This proves the reviewed CPU actor import
    crossed the marker, **not** a completed VAL comparison, GO/NO_GO or
    promotion. The kernel pidfd waiter later observed runner exit; its
    mode-0600 [terminal marker](../runs/coord/rsi_route_20261007/heldout-v7-r2.status)
    SHA-256 `2c2adc977557382bf8a23edd06c80159af9e5cd536303829180839e89315e6f7`
    says `FAILED phase=evaluate exit=1`. The
    [evaluate trace](../runs/coord/rsi_route_20261007/heldout-v7-r2-evaluate.log)
    SHA-256 `de2efeaac1307fcd4e53b29ae96b3f2c5e2bfef2f737a688a1e1833a34222de2`
    records selected-original multi+solo before the frozen-v5-cache
    sidecar guard failed; no candidate, paired report, GO/NO_GO or
    promotion. The v5 base SQLite remains pinned SHA-256
    `60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`
    (51,871,744B), while its 0B WAL and 32KiB SHM have immutable
    owner/inode/hash/time metadata and byte-exact offline copies in the
    mode-0600 [r2 forensic receipt](../runs/coord/rsi_route_20261007/heldout-v7-r2-forensic-snapshot.json)
    SHA-256 `95dee8dc760f9f123d0d074df1d58da52aabc7a7444ebed689ed3a6dd200bc52`.
    After independent forensic GO and separate exact Main approval
    **solely to remove these two archived zero-frame sidecars**, a fresh
    SHA/inode/owner/WAL-index, sequential pinned-fuser and idle-KFD
    point-of-risk check passed. Only the 0B WAL and 32KiB SHM were
    unlinked; the mode-0600
    [v5 singleton restoration receipt](../runs/coord/rsi_route_20261007/heldout-v8-v5-cache-restoration.json)
    SHA-256 `3b3317fc82fbdc5a12d4bfa7416a331044a28610ad737baa0826c72d61b41379`
    pins the unchanged base inode `15894392`, mtime and SHA.
    Versioned v8's GPU-masked pinned-private
    [WAL-mode copy proof](../runs/coord/rsi_route_20261007/heldout-v8-wal-cpu-proof.json)
    SHA-256 `83e8616fea83cc2a4c84966302863ae43078e48bb4d937d58159fc46135673e9`
    passed 3,040 real SQLite key lookups using `mode=ro&immutable=1`,
    explicit success/error close, negative cases and isolated writable
    clone without touching original v5 cache. A separate
    [true frozen-base CPU smoke](../runs/coord/rsi_route_20261007/heldout_v8_real_cache_read_cpu.log)
    SHA-256 `a37eac7be08e87f0df28e56bea9c9c27394df0151ca7a6639d23051eb7d1761f`
    read the actual 3,040 frozen-v5 keys with the immutable v8 reader
    while preserving singleton/no-sidecar and base SHA/inode/mtime.
    The separate pinned-private
    [v8 source-ready CPU receipt](../runs/coord/rsi_route_20261007/heldout_v8_source_ready_cpu.log)
    SHA-256 `63efb147b7d0117b0e1d3e787386051d8006dadf8faa3a14b0af6b082a7599bf`
    returned `V8_CPU_SOURCE_READY_PREAUTHOR` with 59 private adapter
    modules and six genuine World/Task/packet/Service actor cases, before
    any v8 plan/method or real GPU console existed.
    The exclusively authored, mode-0600
    [v8 release plan](../runs/coord/rsi_route_20261007/heldout-v8-release-plan-r1.json)
    SHA-256 `29ba476e01ae6ed0a66ec1d819e9bdf5e7dd2e59720b55cf423fd259c091ecf8`
    was created under the GPU mask, bound to those source/frozen-v5/r2
    receipts and mirrored locally with the
    [CPU author transcript](../runs/coord/rsi_route_20261007/heldout_v8_author_cpu.log)
    SHA-256 `d953862c2dd322ff5296307a896eeb01afbf88a48d6397ba87c1429fded5bd2f`.
    The owner-only
    [postplan CPU proof](../runs/coord/rsi_route_20261007/heldout-v8-cpu-proof-r1.json)
    SHA-256 `fad0da8189612c7319db6526a77ba44195bce407ef2cfe9f99aa9ea0facccca8`
    and [full transcript](../runs/coord/rsi_route_20261007/heldout_v8_postplan_cpu.log)
    SHA-256 `01de0d47c2ade11ef3dc0d9b0a36f536e12abe9f9238c8cddee98d7eeb6acdea`
    passed the actual runner's pinned-private premarker import,
    exclusive scratch FD4 stdout/stderr and lock tests, six real
    Service cases and production launchtime source-bound CPU preflight.
    No real v8 console/marker/outcome exists from this test. CPU-run
    lowest MemAvailable was 29.9 GiB; actual GPU launch, if separately
    authorized, requires a **fresh** AC/idle-KFD/≥30 GiB guard.
    Independent method reviewer issued CPU-only
    `HELDOUT_V8_SOURCE_METHOD_GO`, then authored the canonical mode-0600
    [method receipt](../runs/coord/rsi_route_20261007/heldout-v8-method-audit.json)
    local+Bonsai SHA-256
    `f2f33ecd1c03ea5c705af89f33f3257a93b19f692fa3225cb438428752c70a4a`
    only after a GPU-masked production missing-method negative.
    The real production
    [`authorize(pristine=True, launch_console=False)` CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_production_authorize_cpu.log)
    local+Bonsai mode-0600 SHA-256
    `471b003966d6b12d26183620b6d8e0b4a43ed84c68d7069f534045aa94a8e89e`
    passed with only process-local test approval variables: exact
    CHECK terminal/result/original bundle and all 13 FIT hashes
    returned, frozen v5 base SHA/inode/mtime and singleton/no WAL
    unchanged, no real v8 one-shot console/status/outcomes.
    Reviewer independently proved wrong-method-SHA rejection too.
    CPU-run low MemAvailable 29.7 GiB is **not** fresh ≥30 GiB launch
    clearance.
    The subsequent read-only
    [Bonsai preapproval host guard](../runs/coord/rsi_route_20261007/heldout_v8_preapproval_host_guard_cpu.log)
    local+Bonsai owner-only SHA-256
    `3da58a9ca9134d71d5dcc1feb69e106f533d2a18c22d58c6ace3924d86e36568`
    measured AC online, 37.16 GiB MemAvailable, `/dev/kfd` and frozen
    v5 base both pinned-fuser rc1/empty, eight old locks free, exact
    reviewed source hashes and no real v8 console/lock/status/results.
    These findings expire and must be guarded again at actual launch.
    All this remains CPU-only source evidence, **not** a new one-shot
    GPU authorization.
    The Main director then gave **new exact single detached v8/r1
    GPU/VAL authorization** for plan SHA `29ba476e…` and reviewer-owned
    method SHA `f2f33ecd…`, with old ops stood down. The
    [new approved local+Bonsai source/host guard](../runs/coord/rsi_route_20261007/heldout_v8_main_approved_prelaunch_guard_cpu.log)
    (owner-only mirrored SHA-256
    `8b85d46fbe3dbc26019dcfc3643c6ffbbaa63b568c0af6fb2438a53d41b50b8a`)
    at 2026-10-08T13:18:29Z checked 21 exact regular/non-symlink
    sources/receipts and selected original bundle on both hosts
    (existing frozen v5 pool/cache/embed copied to local for this
    byte check only), Bonsai true v5 base singleton/inode/mtime/SHA,
    unused v7/r1 and real v8 namespace absent, AC=1, 37.14 GiB
    available, eight old locks free, pinned-fuser KFD/base idle and
    no DeepSeek process. This check preceded, and did **not** itself
    perform, any GPU launch.
    A later [fresh masked production/actor/FD4 replay](../runs/coord/rsi_route_20261007/heldout_v8_main_approved_fresh_production_cpu.log)
    SHA-256 `a5e6634a71dd9c6d241f24108af5275e6fb370f0981144f053836949beaaf3ed`
    passed; the [immediate prelauncher guard](../runs/coord/rsi_route_20261007/heldout_v8_main_approved_immediate_prelaunch_guard_cpu.log)
    SHA-256 `b6d87b5f163aa974bfb4ac94ad82bc9fdd6310fd01da36dc419354f0d868e02f`
    measured AC=1, 37.16 GiB MemAvailable, eight free locks and no
    KFD/base holder. **The one exact approved v8/r1 launcher call
    failed before FD4** with Bash `[[ ... ==` newline parse exit 2.
    Its [verbatim failure receipt](../runs/coord/rsi_route_20261007/heldout_v8_r1_pre_fd4_launcher_failure.log)
    SHA-256 `ac6cc4bb3c328febedb0b971f6a8a8aa1481a713ff09a929bccae7c3bbc1bf6c`
    and [read-only no-output snapshot](../runs/coord/rsi_route_20261007/heldout-v8-r1-pre-fd4-no-output-proof.json)
    SHA-256 `de842c941182c9fe9370c5de844f4c48fe499c479356327bbcd40e95e1083c63`
    are mode-0600 local+Bonsai: original v8/r1
    console/lock/status/outcomes/results/private cache/phase log absent,
    frozen v5 singleton/SHA/inode/mtime unchanged, no WAL/SHM or
    pinned-fuser holder. This was **no GPU VAL and no paired quality
    verdict**; old launcher/plan/method remain frozen. Any distinct
    v8/r2 needs new CPU method review and new Main GPU authorization.
  - **2026-10-08 Bonsai rsi7 v8/r2: fresh source and GPU-masked CPU
    preparation only.** The corrected launcher/runner isolate
    `heldout-v8-r2.status`, console, lock and every candidate/result
    runtime from the original failed r1 namespace. The
    [pinned-private source-ready CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_source_ready_cpu.log)
    (owner-only local+Bonsai SHA-256
    `0cd8f0ee7dbb091f7d3524303984f3fcd7cda358343f74fb3f4e735bc72667c0`)
    and independent reviewer's direct actual-launcher shadow probe
    passed good cache/status hashes, rejected both bad hashes before
    FD4, parsed the full launcher and left r1/r2 real runtime absent.
    A first author command failed before exclusive plan creation when
    `devenv` reset the private Python import path; its
    [owner-only diagnostic](../runs/coord/rsi_route_20261007/heldout_v8_r2_author_prewrite_private_import_failure.log)
    has SHA-256
    `180b5ceac2f134971ca52ea370a668cb32a7331223968607e0317ba0db42eb63`.
    The corrected child Python import authored the first
    [v8/r2 release plan](../runs/coord/rsi_route_20261007/heldout-v8-r2-release-plan-r2.json)
    (owner-only local+Bonsai SHA-256
    `cbf1eeb54704f32a87f6535981d427204cb202e929459b889fc41f493565a2e0`;
    [CPU author transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_author_cpu.log)
    SHA-256 `ccee1ce0f9360342d04f4f795338f4ba831bfc3ecc76279094992b668db79133`).
    The failed r1 receipts and frozen-v5 singleton remain unchanged.
    Neither the prior r1 approval nor this CPU plan authorizes a new
    r2 GPU launch or constitutes paired validation.
    The subsequently completed GPU-masked pinned-private
    [postplan CPU proof](../runs/coord/rsi_route_20261007/heldout-v8-r2-cpu-proof-r2.json)
    (owner-only local+Bonsai SHA-256
    `bf818df59b759999958211d9484889d0c08c54a5973b79dcc58cf654eea779db`;
    [complete owner-only transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_postplan_cpu.log)
    SHA-256 `cd0afab0099dfdcf70816e244018ad839c56e008ddc054b99e585cc9fa2db43a`)
    passed the actual runner's disposable exclusive FD4/lock and
    pinned-private actor imports, plus the actual launcher frozen-input
    guard positive and both wrong-hash negatives. Real r1/r2
    console/status/result namespaces remained absent, frozen-v5
    SQLite stayed singleton/no-WAL/no-SHM with inode `15894392`
    and SHA-256 `60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`.
    This is **only a CPU technical GO**, not the independent method,
    director GPU approval, heldout VAL or paired quality verdict.
    Before method authorship, actual GPU-masked pinned-private
    `authorize(pristine=True, launch_console=False)` with test-only
    process-local approval variables passed exact-plan preflight and
    rejected the missing method receipt with a source-bound
    `ValueError`. The [owner-only local+Bonsai negative transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_missing_method_authorize_negative_cpu.log)
    has SHA-256 `c5a6f0b26a5fa4e926e602ad4f13ce7558deeb3c1eae7d794f7763270a2e6400`.
    No GPU permission or real r1/r2 runtime follows from that CPU test.
    After this negative, the independent reviewer evaluated the
    pinned-private source-bound method fields and exclusively authored
    the distinct [r2 canonical method](../runs/coord/rsi_route_20261007/heldout-v8-r2-method-audit.json)
    (owner-only local+Bonsai SHA-256
    `abd4f6257dd6b161a1e758cb15a17fcbafe9dfdfcac32e0d9cd75e30a47b6416`,
    44 fields), binding plan, runner/launcher CPU proof and immutable
    failed-r1 no-GPU receipts. This is a technical method receipt,
    **not a new Main director GPU authorization**.
    The subsequent real GPU-masked pinned-private
    [`authorize(pristine=True, launch_console=False)` CPU positive transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_production_authorize_cpu.log)
    (owner-only local+Bonsai SHA-256
    `d591cf853f60ef245a8b01e9cab4a1be64ad52794b99d4a61cd6e9adb1e3be43`)
    accepted the exact new plan/method with process-local **test-only**
    director variables, returning five canonical CHECK and 13 FIT
    fields. Remote postreturn checks found all 24 real r1/r2 runtime
    names still absent; the frozen-v5 base kept inode `15894392`, SHA
    `60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`
    and no WAL/SHM. The external memory guard minimum was 33.1 GiB
    available. That CPU-only receipt did not authorize GPU use or
    establish a paired verdict; the later approval and terminal follow.
  - **2026-10-08 Bonsai rsi7 v8/r2 exact one-shot runtime and terminal.**
    A fresh [two-host 21-pin guard](../runs/coord/rsi_route_20261007/heldout_v8_r2_main_approved_prelaunch_guard_cpu.log)
    SHA-256 `0209487989e04607287808e87f4ef3bf3cc0d7c26177d607e3079de5e3c0e2c5`
    found AC online, 38,889,916 KiB MemAvailable, pinned `/dev/kfd`
    and frozen-base fuser rc1 empty, eight historical locks free,
    all 24 r1/r2 real runtime names absent, and the v5 base inode
    `15894392`, size 51,871,744, SHA-256
    `60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`
    without WAL/SHM. Main's separate exact approval bound plan
    `cbf1eeb54704f32a87f6535981d427204cb202e929459b889fc41f493565a2e0`
    and independent method
    `abd4f6257dd6b161a1e758cb15a17fcbafe9dfdfcac32e0d9cd75e30a47b6416`.
    The **sole** `nohup setsid` launcher began at 14:45:23 UTC as
    PID/SID/PGID `2355059` with PPID `1`; console inode `15765137`
    and lock inode `15765138` were exclusive mode-0600 files.
    The previous worker's [14:45:31 guard refusal](../runs/coord/rsi_route_20261007/heldout_v8_r2_main_approved_single_launcher_attempt.log)
    SHA-256 `4b8db5dca0f7e01efbde85b977dc37bc488b4bd786432c867705fc8c9a7105d8`
    stopped **before** invoking a launcher against that already
    occupied console; no duplicate actor or GPU attempt followed.
    The sole actor wrote the reviewed source-bound header, completed
    evaluate with exit 0 and then
    [`COMPLETE phase=FROZEN_V5_FRESH64_V8_R2_REPORTED exit=0`](../runs/coord/rsi_route_20261007/heldout-v8-r2.status)
    (terminal SHA-256
    `b814dba64e2136e3f249d8868278af45268666b9a3dcafd6a6873f65df3528a8`).
    Its [report](../runs/coord/rsi_route_20261007/heldout-v8-r2-result.json)
    SHA-256 `f60d3504b66de974864016a9585cf0b65452c27a954329e755b5332926bd419e`
    is paired **quality NO_GO**; the GPU actor exited. Terminal
    `/dev/kfd` fuser rc1 was empty, all nine historical/current locks
    free, AC online, MemAvailable 39,335,264 KiB, and the frozen-v5
    singleton/base SHA and selected bundle SHA
    `5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`
    remained unchanged without base WAL/SHM. The user's separate
    DeepSeek containers remained running on all three DGX Sparks;
    e442 `/v1/models` returned `deepseek-v4.1-flash`.
  - **2026-10-15 status: offline.** In the user's read-only probe (23:55 UTC), Tailscale had
    last seen bonsai about three days earlier, and its LAN address 192.168.1.36 gave "no route
    to host".

| | bonsai |
|---|---|
| Machine | GPD Pocket 4 (G1628-04) laptop |
| OS | NixOS 26.11.20260629.7a1a647, kernel 6.18.37 |
| CPU | AMD Ryzen AI 9 HX 370: 12 cores / 24 threads, 5.16 GHz max |
| RAM | 46.7 GiB usable; the GPU's 16 GiB carve-out is on top [64 GB total, inferred]. Swap: 40.6 GiB zram |
| GPU | Radeon 890M iGPU, gfx1150, 16 CUs, amdgpu. VRAM carve-out 16 GiB and GTT 23.33 GiB; torch sees one 23.33 GiB pool. `/dev/kfd` and `renderD128` are world read/write |
| Disk | `/` (NVMe, 1.9 TB) holds `~` and `/nix`: 470 GB free before setup. `/tmp` tmpfs 24 GB |
| Network | Wi-Fi only (192.168.1.36, home LAN). About 16 MiB/s from download.pytorch.org; Hugging Face, crates.io, PyPI and GitHub reachable |
| Toolchain | git, rsync, C toolchain; zero-Nix Mantle (`mantle shell`, `mantle direnv hook <shell>` / `mantle direnv export --format sh`) |
| Other load | Prometheus, Grafana, Loki and Alloy (about 1.3 GB RAM). No GPU services and GPU idle at the baseline/pre-v8 launch inspection; authorized v8 CHECK actor PID `1925802` subsequently started |

- **GPU verdict: torch works natively on gfx1150.** `torch==2.14.0+rocm7.2` ships gfx1150 kernels,
  so no `HSA_OVERRIDE_GFX_VERSION` is needed. A throwaway-venv probe checked every result
  against a CPU float64 reference:

  | check | bonsai (Radeon 890M) | linux-host-a (Radeon 8060S) |
  |---|---|---|
  | 4096³ matmul, fp32 | 0.78 TFLOP/s (175 ms) | 3.2 TFLOP/s (43 ms) |
  | 4096³ matmul, fp16 | 8.07 TFLOP/s (17.0 ms) | 36 TFLOP/s (3.8 ms) |
  | 4096³ matmul, bf16 | 7.81 TFLOP/s (17.6 ms) | 32 TFLOP/s (4.2 ms) |
  | fla 0.5.2 RWKV-7 kernels (chunk, fused_recurrent, fused_mul), B=1 T=256 H=4 K=64 | max relative error ≤ 5.6e-3 in bf16 and ≤ 3.6e-7 in fp32; first call 10–36 s (Triton JIT and autotune), then 0.5–1.1 ms | – |

  bonsai reaches about a quarter of linux-host-a's matmul throughput; expect model work to be
  similarly slower [inferred].
- **C compiler for Triton.** Triton builds a small launcher at run time with `$CC`, or `gcc`
  when `CC` is unset. bonsai's system `gcc` is unwrapped and cannot link (`cannot find crti.o`),
  so outside `mantle shell` Triton fails and fla warns "Triton is not supported on current platform".
  Inside `mantle shell`, the devshell exports a working C compiler (`CC`/`cc`) so the fla kernels
  compile and run cleanly.
- **Zero-Nix Mantle environment** (`mantle.ncl`, `mantle.devshell.ncl`, `.envrc`). Enter the
  project environment with `mantle shell` (or auto-load via `mantle direnv hook <shell>` /
  `mantle direnv export --format sh`), and validate the
  manifest with `mantle eval mantle.ncl` or `cargo xtask mantle-check`. Historically, Bonsai
  bootstrapped with a user-profile devshell before the repository migrated to zero-Nix Mantle.
- **Checked on bonsai:**
  - `cargo fmt --all --check` clean. `cargo clippy --all-targets -- -D warnings` clean (32 s
    cold). `cargo test -j 8`: 82 passed, 0 failed, 0 ignored.
  - `cargo test -p swarm-model` with `RWKV_CLM_ADAPTER_PYTHON=python/.venv/bin/python`: 20
    passed, including the tests against the real Python adapter.
  - `uv sync --extra rocm --frozen`: 24 s, from the uv cache the probe filled.
  - `scripts/fetch-models.sh` as a job: every repo except Qwen3-8B arrived at about 11 MB/s. The
    Qwen3-8B shards are Xet-backed; `hf-xet` reached about 3.6 MB/s and then hung (all sockets in
    CLOSE-WAIT, no progress). Plain HTTPS resumes partial files instead:
    `scripts/remote.sh job start fetch-models -- 'HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
    bash scripts/fetch-models.sh'`, re-run until its sha256 check passes.
- **Memory caution.** The 23.3 GiB GPU pool is GTT carved out of the 46.7 GiB of system RAM,
  so every GiB on the GPU is a GiB less for the host. The full adapter holds 17 GiB of weights
  (Qwen3-8B, RWKV-1.5B, CLM). Run one model process at a time, leave headroom for the OS and the
  monitoring stack, and avoid wide cargo builds while a model loads.
- **It is a laptop.** Keep it on AC: during setup it was plugged in, battery at 97 % "not
  charging", power profile `balanced`. Sustained CPU or GPU load may throttle on thermals, so
  timings can vary more than on linux-host-a [inferred].

## DGX Sparks

Build/run hosts from 2026-09-27: **A = gb10-node-3** (DAgger path) and **B = gb10-node-2**
(runtime evals). gb10-node-1 stays idle. Observed on 2026-09-27.

- **Reaching them.** `scripts/remote.sh` knows all three, so `REMOTE_HOST=<name>` alone works.
  User `brittonr`, login shell bash, key `~/.ssh/framework`. The host keys were already pinned in
  `~/.ssh/known_hosts` under the LAN addresses.

  | Host | Path from linux-host-b | Pinned ED25519 key |
  |---|---|---|
  | gb10-node-3 | Tailscale (MagicDNS `gb10-node-3`, 100.64.0.10), direct, 45 ms; `HostKeyAlias=192.0.2.12` | SHA256:/igZAqsQHqfVpJ49VMkpdmIBa/qdTbk/9hoNggBf/N8 |
  | gb10-node-2 | 192.0.2.11 through `-J workstation-host` (not on the tailnet) | SHA256:YT7DxbMuiqEtnnYJ05MFaGwvjfTml3ffhsiOfVM+9RY |
  | gb10-node-1 | 192.0.2.10 through `-J workstation-host` (tailscaled logged out) | SHA256:zlasS3wU7JT/lzjdbs+fbRtaGOVzU64DupNRdjOLtpk |

  Plain ssh: `ssh -o IdentitiesOnly=yes -i ~/.ssh/framework -o HostKeyAlias=192.0.2.12
  user@gb10-node-3`, or `ssh -o IdentitiesOnly=yes -i ~/.ssh/framework -J workstation-host
  user@192.0.2.11`.
- **No sudo.** `sudo -n true` wants a password on all three (brittonr is in `sudo` and `docker`),
  so everything here is user-level: nix profiles, `docker stop`/`start`, files under `~`.

| | gb10-node-3 (A) | gb10-node-2 (B) | gb10-node-1 (idle) |
|---|---|---|---|
| OS | DGX OS, Ubuntu 24.04.4, kernel 6.17.0-1029-nvidia | Ubuntu 24.04.4, 6.17.0-1029-nvidia | Ubuntu 24.04.5, 7.0.0-1019-nvidia |
| GPU | NVIDIA GB10, compute capability 12.1, driver 580.173.02, CUDA 13.0 (`/usr/local/cuda-13.0`; nvcc not on PATH) | same | same |
| CPU | aarch64, 20 cores (10× Cortex-X925, 10× Cortex-A725) | same | same |
| Memory | 121.7 GiB, unified between CPU and GPU; 16 GiB swapfile | same | same |
| Disk | `/` NVMe 3.7 TB, 2.5 TB free | 2.7 TB free | 2.8 TB free |
| Tools | mantle (zero-Nix devshell/build), docker 29.2.1, python3 3.12.3 | same | docker 29.6.2 |
| HF download (500 MB range) | 76 MB/s | 74 MB/s | 92 MB/s |
| Services | dgx-dashboard, lldpd, nvidia-dgx-telemetry, rasdaemon, rdma-ndd, smartmontools, tailscaled; a user nginx `deepseek-access` (iroh front end) | same, without telemetry and tailscale | same, without telemetry |

- **Network: a triangle.**
  - 10 GbE (`enP7s7`, r8127) to the home LAN through a UniFi USW-Flex-XG (e442 on te3, a0a0 on
    te1, 6d1b on te4). This carries the default route.
  - ConnectX-7: four mlx5 ports per Spark at 200 Gb/s (`enp1s0f{0,1}np{0,1}`,
    `enP2p1s0f{0,1}np{0,1}`; RoCE devices `rocep1s0f{0,1}`, `roceP2p1s0f{0,1}`). LLDP shows direct
    cables e442 ↔ a0a0 (port f1), e442 ↔ 6d1b (port f0) and a0a0 ↔ 6d1b.
  - Only the e442–a0a0 link has IPv4: **10.44.0.1/30** (e442 `enp1s0f1np1`) ↔ **10.44.0.2/30**
    (a0a0 `enp1s0f1np1`). The other links carry IPv6 link-local addresses only.
- **DeepSeek: historic unloads/restores 2026-09-27 and 2026-10-05; returned to service 2026-10-07 UTC.** The user
  authorized each stop and restore.
  - Before: container `vllm_dsv41` on all three Sparks (image `vllm-dsv41:exl3a`, restart policy
    `unless-stopped`, host network and IPC). Together they served
    `DeepSeek-V4.1-Flash-EXL3-TP3-Ablit` as `deepseek-v4.1-flash` on gb10-node-3:8888, with vLLM
    tensor parallel 3 over `--distributed-executor-backend mp --nnodes 3 --master-addr
    192.0.2.12 --master-port 29541`. Rank 0 (head) is e442; rank 1 a0a0 and rank 2 6d1b run
    `--headless`. NCCL went over TCP on the 10 GbE LAN (`NCCL_SOCKET_IFNAME=enP7s7`,
    `NCCL_IB_DISABLE=1`). Each rank held about 99 GB, leaving about 15 GiB available. No
    systemd unit or cron starts it; the `~/src/DeepSeek-V4.1-Flash-vLLM-DGX-Spark` launch
    scripts boot workers first.
  - Stopped with `docker stop -t 60 vllm_dsv41`: e442 at 15:07:14 EDT, a0a0 at 15:07:50, 6d1b at
    15:08:25. All three exited with status 0 and about 118 GiB became available. Nothing was
    removed, disabled or edited, and while stopped, `unless-stopped` kept them stopped across
    reboots. The nginx `deepseek-access` front end on e442 was left running.
  - Restart, workers first (only once nothing of ours holds the GPU memory):

    ```sh
    O="-o IdentitiesOnly=yes -i $HOME/.ssh/framework"
    ssh $O -J workstation-host user@192.0.2.10 docker start vllm_dsv41          # rank 2
    ssh $O -J workstation-host user@192.0.2.11 docker start vllm_dsv41          # rank 1
    ssh $O -o HostKeyAlias=192.0.2.12 user@gb10-node-3 docker start vllm_dsv41  # rank 0, API :8888
    ```

  - **Restored** after the rwkv-clm runs, with those commands. First, a read-only check at 19:04
    EDT: no process of ours on any GPU, no running job, 117–118 GiB available on each Spark.
    `docker start` returned on 6d1b at 19:05:03, on a0a0 at 19:05:15 and on e442 at 19:05:21
    (started 5 s apart).
    - Loading the 48 weight shards took about 6.5 min, and FlashInfer autotuning started at
      19:13:04. `/v1/models` on e442:8888 listed `deepseek-v4.1-flash` (`max_model_len` 300000)
      at 19:13:49, 508 s after the head started. vLLM reports `vllm-0.28.1rc1.dev388+g8a728663c`.
    - A test completion (`"The capital of France is"`, `max_tokens` 8, temperature 0) returned
      " Paris." with HTTP 200 in 0.39 s.
    - Afterwards `nvidia-smi` shows `VLLM::Worker_TP0/1/2` at about 94,000 MiB on e442 / a0a0 /
      6d1b, and MemAvailable is 16.2 / 17.3 / 18.1 GiB, close to the ~15 GiB before the stop.
      They are running again under `unless-stopped`, so they also come back after a reboot.
    - With DeepSeek loaded, rwkv-clm GPU jobs on the Sparks need it unloaded again: one Qwen3-8B
      phase alone allocates about 16 GiB.
  - **Unloaded again for MiMo training.** After a read-only check at 19:49 EDT (only
    `VLLM::Worker_TP0/1/2` on the GPUs, no job of ours), `docker stop -t 60 vllm_dsv41` returned
    on e442 at 19:49:38, a0a0 at 19:50:01 and 6d1b at 19:50:21, all with exit status 0. No GPU
    compute apps remain; MemAvailable is 117.0 / 117.1 / 118.2 GiB. Restart as above.
  - **Restored again after the MiMo training**, whose job on e442 ended at 21:34 EDT, with the
    commands above. First, a read-only check at 21:38: no GPU compute apps, no job of ours,
    MemAvailable 116.9 / 117.1 / 118.2 GiB. `docker start` returned on 6d1b at 21:39:08, on a0a0 at
    21:39:17 and on e442 at 21:39:24, all with exit status 0 (each started 5 s after the previous
    one returned).
    - Model loading took 184 s on 6d1b, 210 s on a0a0 and 396 s on the head. `/v1/models` on
      e442:8888 listed `deepseek-v4.1-flash` at 21:47:16, 472 s after the head started (checked
      every 10 s).
    - The same test completion returned " Paris." with HTTP 200 in 0.42 s.
    - Afterwards `VLLM::Worker_TP0/1/2` hold 95,026 / 95,112 / 95,252 MiB and MemAvailable is
      15.2 / 16.3 / 17.1 GiB. The restart policy is still `unless-stopped`, with 0 restarts.
  - **Stopped at the user's request on 2026-09-27** ("we can stop running deepseek for now"), and
    remained stopped until the 2026-10-05 restoration below. A read-only check at 23:24 EDT
    found only `VLLM::Worker_TP0/1/2` on the GPUs and no job of ours; at 23:23 vLLM had 0
    running and 0 waiting requests. `docker stop -t
    60 vllm_dsv41` returned on e442 at 23:24:20, a0a0 at 23:24:40 and 6d1b at 23:25:01, all with
    exit status 0.
    - At 23:25: all three `Exited (0)`, no GPU compute apps, nothing listening on :8888, and
      MemAvailable 117.4 / 117.7 / 118.1 GiB. The containers were not removed and the restart
      policy was still `unless-stopped`, so they remained stopped across reboots until the
      2026-10-05 restart. The nginx `deepseek-access` front end on e442 is still running.
    - Restore only when the user asks, and only once nothing of ours holds GPU memory. Run the
      `docker start` commands above in their order: 6d1b (rank 2), a0a0 (rank 1), then e442 (rank
      0), about 5 s apart. The API takes about 8 min (508 s and 472 s after the head started in
      the two restores above). Then, on e442, expect HTTP 200 and " Paris.":

      ```sh
      until curl -s localhost:8888/v1/models | grep -q deepseek-v4.1-flash; do sleep 10; done
      q=$(printf '{"model":"%s","prompt":"%s","max_tokens":8,"temperature":0}' \
        deepseek-v4.1-flash "The capital of France is")
      curl -s localhost:8888/v1/completions -H 'Content-Type: application/json' -d "$q"
      ```

  - **GO — restored at the user's request on 2026-10-05 UTC.** Read-only preflight found no
    competing GPU jobs; e442's `dgemma` occupied GPU memory that could not safely coexist with
    DeepSeek. Only `dgemma` was gracefully stopped (`docker stop -t 60`); it exited at
    02:21:53 UTC and remains preserved, not removed or reconfigured. Do not auto-resume it
    while DeepSeek remains resident.
    - Started the existing `vllm_dsv41` containers workers first: 6d1b/rank 2 at 02:22:21 UTC,
      a0a0/rank 1 at 02:24:00 UTC, e442/rank 0 at 02:24:18 UTC. All three were still running
      after verification.
    - e442:8888 `/v1/models` listed `deepseek-v4.1-flash` at 02:33:35 UTC. A deterministic
      completion (`"The capital of France is"`, `max_tokens` 8, temperature 0) returned
      HTTP 200 and `" Paris."` at 02:34:03 UTC; the API also returned HTTP 200 from the
      workstation over Tailscale.
    - Final MemAvailable: e442 17,838,036 kB, a0a0 20,087,056 kB, 6d1b 20,776,172 kB.
      The existing nginx `deepseek-access` and API gateway front ends were left unchanged:
      nginx returned its expected 401 without credentials, and the gateway remained active.
  - **Temporarily borrowed again 2026-10-06 UTC**, authorized to stop only `vllm_dsv41`.
    Read-only precheck (e442 / a0a0 / 6d1b): the expected TP0/TP1/TP2 compute apps
    held 96,910 / 96,628 / 96,612 MiB; MemAvailable was 13,278,240 / 18,411,620 /
    16,312,984 kB. No other jobs were found on the workers. On e442, the separately
    owned `deepseek-mesh-llm.service` was active with PID 1412866, using 649 MiB GPU
    memory; preserve its process, service and GPU allocation throughout the borrow.
    `docker stop -t 60 vllm_dsv41` ran head-first and finished at 03:47:20.955Z on
    e442, 03:47:54.886Z on a0a0 and 03:48:14.490Z on 6d1b. All three are `Exited (0)`
    with their `unless-stopped` policies intact. At 03:48:26–27Z MemAvailable had
    recovered to 122,086,228 / 123,651,812 / 123,185,968 kB; workers had no compute
    apps, while e442's mesh-llm was still active at 649 MiB. No other container,
    service, front end or user workload was stopped or changed. For any e442 canary,
    budget around mesh-llm and guard MemAvailable at 12 GiB; restore DeepSeek only
    after this borrow is released, workers first, using the checks above.
    - **One isolated CUDA/ROCm same-pending canary, 03:55:52–03:56:29Z** on e442:
      pinned 26 Bonsai runtime modules and the exact selected bundle, existing
      Qwen/RWKV weights, immutable first 16 FIT open World snapshots and FIT-only
      prehead cache; outputs stayed in
      `~/.cache/rwkv-clm-tmp/spark-rsi7-canary-20261006/` (73 MiB, receipt
      `cuda-parity.json` SHA-256
      `8a4c0a82333b6af35ce9f55c2bab4c3ff16bbf03234e544cdea35f2b73a98f61`).
      Original 16/16 snapshot hashes and native actor candidate indices matched,
      but maximum absolute errors against the frozen Bonsai scores were **5.0**
      for RWKV features, **0.049434661865234375** for served logits,
      **0.04943537712097168** for CUDA native logits, and
      **7.450580596923828e-7** for candidate vectors. This fails the strict
      frozen `1e-4` feature/logit ceilings; CUDA and ROCm labels **must not
      share the rsi7 FIT lineage**. No branch, CHECK, heldout or frozen source
      was written. The external 12 GiB watchdog observed a minimum of 109.8 GiB
      MemAvailable. After exit, the only GPU compute app on e442 remained the
      untouched `deepseek-mesh-llm.service` PID 1412866 at 649 MiB; both workers
      had no compute apps. DeepSeek remained `Exited (0)` on all three, e442
      MemAvailable 121,957,016 kB. Existing e442 checkout/model/venv/target
      sizes: models 22 GiB, venv 5.3 GiB, target 14 GiB (not new copies).
    - The first Spark-only `rsi8-cuda-train-` source is **invalid under its own
      stricter CHECK no-open plan**: its FIT scorer parsed combined 256-episode
      FIT+CHECK scenario and text files. Its FIT-only embedding finished, but
      the first-score job was stopped at 04:07:39Z before its receipt; no
      parity, forced labels, FIT weights or CHECK outcomes existed. The
      existing files are preserved with
      `runs/coord/rsi_cuda_20261006/INVALID_CHECK_TEXT_EXPOSED.json`.
    - Fresh `rsi9-cuda-train-` uses seed 2026100901 and **physically distinct**
      192-FIT and 64-CHECK scenario/manifest/text paths, source-plan SHA-256
      `4dc8573c379147f93132af5ecd61df704dcdf2d251e57bd40df00d4eac9ae97d`.
      A CPU proof denied all three CHECK payload/text opens and successfully
      preflighted 16 FIT Worlds (log SHA-256
      `5a3e6d794d14ced2f769e4a4f495c0d17c4f28a244e0b7ca0d5ffc237c0908a7`).
      The guarded e442 FIT-only singleton/Service first-score parity passed
      all 16 original actor indices with maximum feature/vector/logit errors
      0 / 8.940696716308594e-8 / 7.152557373046875e-7 (receipt SHA-256
      `88dc1ee90e9995cb024dafb932af6ed81ace39bdd62df8eae44804a13812a967`).
      This is **CUDA-internal** parity, not permission to mix Bonsai labels.
      Original FIT batch00 completed 16 episodes and 14 eligible score-time
      points (archive SHA-256
      `4e4a2068091d0d15bff2633b494b5a4e17127aa997bb975da3eedbbc837ac73a`);
      the sequential guarded 12-batch original-source chain completed at
      04:33:13Z (terminal marker SHA-256
      `bff1558a7013c4f2d5b36e681a9736970e377c51debe6fb028c94c90e8e3`).
      The frozen branch plan SHA-256
      `04a3771d0362132e4c21c906f42489585a6dfe85e2d19069af9ed952d600d4f1`
      declares 104 exact FIT points across seven distinct 16-member cohorts.
      Canonical v4 full-cohort source SHA-256 `1cb17050da492b92b7fabcdb8657bdcd1e1903bd8558a80578e334ab0c635521`
      and protocol SHA-256 `12c2d14e8d5df4896aaf7e17b436d373c63b73302c8feba69c30f8322b3f047a`
      require all 208 batch16/solo native roots to pass each member's own
      original root/cap/choice before any forced candidate. Guarded native
      point 0 passed both topologies and an independent read-only fidelity
      replay with zero drift; the detached resumable native attempt began at
      04:39:04Z in `fit-native-chain-v3-attempt01.status`, with no forced or
      CHECK paths opened. The **pre-label** rank-8 FIT optimizer is frozen in
      `fit_train_cuda_v4.py` SHA-256
      `c59ae1f0fc29ea3631065bfc560181b855437721788a45698b2a157eee82607f`
      and `fit-optimizer-plan-v4.json` SHA-256
      `b75189d822811200bda64d62de1f47e04c6bb63ef74c40e3aa04e9b99b8590c4`.
      Its CPU-only synthetic 80-step gradient and original fixed-scale
      no-route bit-exact smoke passed with zero CHECK denials (archived log
      SHA-256 `79d9f95dca1cf04cd42e5e78e28c929f7f6fcb53b19e34be79acc67288289abd`,
      receipt `fit-rank8-smoke-v4-attempt02.status` SHA-256
      `c6411b10c9c41513e43c66112f2a31e435f366ad84c04bfacb1eb5f724660f8e`).
      The earlier `fit-rank8-smoke-v4.status` is preserved historical evidence,
      **not** the receipt pinned for subsequent forced roots.
      The optimizer may consume only FIT labels after the native and forced
      source-bound gates; CHECK remains physically sealed until immutable
      weights and a source-bound freeze.
      At 70/104 verified native points, a read-only parallel-host assessment
      rejected distribution: a0a0 and 6d1b lacked the selected bundle,
      rsi9 frozen protocol and root wrapper (6d1b also lacked the project
      Python venv); their checkout revisions differed from e442, and both
      the CUDA GPU gate and native runner explicitly pin `gb10-node-3`.
      Neither worker had same-CUDA parity/native-root receipts. The remaining
      34 native targets stayed on the existing serial e442 chain rather than
      weakening frozen provenance for idle GPU capacity.
      The same e442 native chain completed 2026-10-06T07:49:18Z, terminal
      marker SHA-256
      `98fd5c83d2f968a1e3d4a841fef7d1bf98a5efc97f8d6179cffdfe8dd92ed8ad`.
      All 104 exact target pairs (208 arms) passed global original-source
      fidelity with **zero** own-root/cap/choice drift; immutable native
      receipt `fit-native-fidelity-cuda-v2.json` SHA-256
      `dd42a35377504bf9f5ad6aebc16e347480109f409329812d42395a27aeee6b14`.
      Before any forced root, `fit-forced-chain-plan-v2.json` SHA-256
      `103ed31afbeab0722de1dbc98f913f2db06dca2e75ff7c0b92a6d8c4b0fba619`
      bound that exact native verdict and the frozen FIT optimizer/receipt;
      312 offered candidate-index arms imply 416 forced topology receipts,
      624 native+forced receipts in total. Native GO alone does **not**
      release forced, FIT weights, CHECK or heldout.
      Independent e442 byte/hash audit cleared the frozen forced plan and
      runner before any intervention. The first guarded forced point began
      07:53:44Z and completed its exact idx0/idx2 batch16+solo cohort arms
      (four receipt SHAs recorded in `fit-forced-chain-v2-attempt01.status`)
      without the all-member spillover veto; lowest step MemAvailable was
      102.6 GiB. At that observation, the global FIT audit/labels were not yet
      complete, so that first-point smoke did not release FIT optimization or
      CHECK.
      The serial forced chain completed 2026-10-06T10:25:38Z, terminal
      SHA-256 `cd828994a7fc1e19110732a453be84ee918f1427695a80c8eb1c1009e8d8250e`.
      All 416 forced alternatives and 208 native arms passed the 624-receipt
      exact-index/full-cohort census; a separate read-only receipt verifier
      recorded 104/104 paired-stable FIT points and 31 distinct discriminative
      FIT UIDs. Global audit SHA-256
      `f738157e380282353fba3702b8935c6be558faa204613d2d2a5e7d6547990631`
      records zero non-target own-root regressions, new event caps or own-actor
      drifts; FIT-only label SHA-256
      `37c0447e5fb924076bc87b940eeb2c6915ce0895313a919c1b2c3052d3d9211c`.
      This opened only the predeclared rank-8 **FIT** optimizer, not CHECK or
      heldout.
      The CPU-only FIT optimizer completed at 2026-10-06T10:27:43Z (run log
      SHA-256 `276cdfcac50b0af582586dc898e95bf11b68c8adaf4ecb8000387ecb72460d8e`;
      its external 12 GiB watchdog saw at least 108.6 GiB MemAvailable).
      In `runs/coord/rsi_cuda_20261009/fit_route_cuda_v4/`, immutable
      `weights.safetensors` SHA-256
      `3f3c18307492104ed310b5f99d5358a1392116ff8236ea4abbc785136535ae55`
      contains only the rank-8 helper tensors A [8,512] and B [512,8],
      with nonzero B; `fit-freeze.json` SHA-256
      `41c1d7d4d55674265fbce3d620dbf9aea6c3605f6b9628398e3c01905c3fa458`
      reports `STABLE_CUDA_FIT_WEIGHTS_FROZEN_BEFORE_ANY_CHECK_OPEN`. Its
      provenance binds all 624 exact native+forced arm SHA-256 hashes, the
      forced terminal, full-cohort audit, FIT labels, optimizer source/plan,
      branch plan and selected original bundle. All 104 points remained
      paired-stable, none excluded, with 31 distinct discriminative FIT
      UIDs (minimum 20); the original-logit maximum absolute error was
      2.002716064453125e-5 (ceiling 1e-4), and solo no-route Torch
      logits were bit-exact. On FIT-only training predictions, 31 points
      gained their root and none regressed; this is **not** CHECK or
      heldout generalization and did not set a selector.
      The freeze recorded CHECK payload/outcomes embargoed and heldout
      unopened. At the 10:29Z exclusive CHECK GPU handoff, no FIT model
      job remained, e442's sole GPU compute app was the preserved mesh-llm
      PID 1412866 / 649 MiB, and MemAvailable was 122,059,132 kB;
      `vllm_dsv41` remained `Exited (0)` on all three Sparks, and the
      workers had no GPU compute apps.
      Before opening any CHECK payload, an independent e442
      `check_gate.release()` replayed the FIT source-bound provenance in
      14.52 s and returned GO for the exact weights/freeze, native
      fidelity and forced full-cohort audit. The nine audited CHECK code
      file hashes matched their staged code plan SHA-256
      `61170fbf6fcf2ff9c9512a126c9f33be084374e1ed5a259348eb1a120f60881b`.
      DeepSeek was still exited on all three, with mesh-llm the sole e442
      GPU app and 121,937,020 kB MemAvailable. The owner then launched
      the one-shot signed CHECK attempt01 under the mesh/memory guards;
      fresh heldout data was not opened at launch.
      At 2026-10-06T11:16:36Z that runner stopped with
      `status=FAILED phase=native-p0011 exit=141` after successful native
      points p0000–p0010, with no p0011 log in the contemporaneous
      directory listing. This runner failure is **not** a CHECK
      acceptance NO_GO. The CHECK owner was re-engaged to diagnose the
      exact failure, active processes, lock and partial artifacts
      read-only before any guarded source-bound continuation; heldout
      remained sealed and DeepSeek remained stopped.
      Read-only diagnosis preserved the attempt01 FAILED marker SHA-256
      `ad07069f0de49d3da3d20ad5cfa533cb2916c9304578c3d8974dfb1d5aba2648`:
      exactly 22 native arms p0000–p0010 matched the marker-attested
      per-point hashes and passed the frozen-plan `arm()` validation with
      zero source/native drift. No p0011, later native, forced, audit,
      label or result artifact existed; the shared lock had no user.
      Exit 141 means SIGPIPE; an inherited SSH transport pipe closing
      before p0011 logging is a plausible **[inference]**, not a
      research verdict. Mesh-llm was the sole e442 compute app at
      649 MiB, MemAvailable was 122,051,236 kB, and DeepSeek stayed
      exited on all three.
      With the user's explicit approval, distinct attempt02 launched
      at 2026-10-06T11:24:45Z under the unchanged audited runner
      SHA-256
      `3fff3b9c7e66239fbbebaad2297f21083e105d0ba765328f12e4c910fd7eda8b`,
      CHECK plan SHA-256
      `f50a2b12ba7bef2dc28af3d673832c77cf36c522cea0b5ffbcf00ec97f55c37d`,
      previously frozen FIT weights/receipt, shared lock and memory
      guard. Its remote PID 1681440 had PPID 1 / session ID
      1681440, stdin `/dev/null`, and stdout+stderr exclusively
      redirected to `check-train-cuda-v1-attempt02-launcher.log`;
      existing 22 arms validate without rewrite and p0011 is the
      first new root. Attempt01 evidence remains unchanged. Heldout
      remains sealed until a terminal CHECK GO.
      Attempt02 completed native p0032, native finalization and the
      native-only global gate with exit 0; `global_check_native_go_sha256`
      was
      `975e6ee6aa0e67cc0a5c2c11cdb1357a99625ccb7f6957613ce6e429f4422b1e`
      before the first forced root. The first forced point p0000 then
      exited 0; this was a native-only, not a CHECK acceptance verdict.
      All 33 forced points p0000–p0032 subsequently exited 0 and
      finalization exited 0. The one-time CHECK evaluation completed
      2026-10-06T14:35:29Z with
      `COMPLETE phase=CHECK_CUDA_ONE_TIME_TRAIN_CHECK_EVALUATED exit=0`.
      Its `train-check.json` reports
      `ONE_TIME_CUDA_TRAIN_CHECK_ONLY`, `go=true`: 33 CHECK points,
      11 distinct discriminative CHECK UIDs (minimum 8), eight gain
      points across four distinct gain UIDs, and zero regression
      points/UIDs. Original-logit error was about 9.2983e-6 and solo
      no-route Torch logits were bit-exact. This is a **CHECK GO
      only**, not heldout evidence or permission to restore DeepSeek:
      the separately audited fresh-64 heldout gate must release, run
      once without tuning, and reach its terminal state first.
      The independent `heldout_gate.release()` subsequently passed
      the frozen source-bound CHECK marker SHA-256
      `43f824546b19316e7bb30df329c6566a418773a46ab79a4f893012e373704afc`
      and CHECK report SHA-256
      `a801d900006b8b953f8d72b7879afede21f2c200883069106dfefb3830f75bd2`
      against the audited code plan. At the exclusive e442 GPU
      handoff, mesh-llm was the sole compute app (PID 1412866,
      649 MiB), MemAvailable was 122,017,880 kB and DeepSeek was
      still exited. The pre-audited, fresh-64 paired heldout
      attempt01 then launched detached as PID 1761458 / PPID 1 /
      session ID 1761458, with stdin `/dev/null` and isolated log
      descriptors. CHECK GO did not reopen model selection or permit
      DeepSeek restoration before that heldout run's terminal result.
      Heldout attempt01 instead failed at 2026-10-06T14:50:37Z,
      `phase=embed exit=1`, **before** Qwen/model loading, original
      actor/root capture or any outcome score. Its frozen source-plan
      SHA-256 was
      `ed9d58f0e003091b096eb3f6d362dc86af7f2a5c976624257de0fcb79c5b19a9`;
      failed marker SHA-256
      `7f8cf92085ee03038689c217ed60bcc69d21aa0d0731e43d5c47d1b88459800d`,
      embed log SHA-256
      `3523216625d486d724a775293780633983594a0a89e3b53e00e8dae3b5f9f0f1`.
      The v1 embed import loaded the adapter before
      `heldout_gate.release()`, causing the guard to reject the wrong
      isolated CUDA actor runtime. No heldout embed/cache, original
      archive, branch plan or result was produced. The user authorized
      a distinct import-order-only corrective attempt02 **only**
      after independent exact staged source/runner/bootstrap audit GO:
      it must reuse the same immutable 64 UID/seed/scenario/text
      identity and CHECK/FIT bindings, preserve all v1 bytes and
      failed evidence, and make no model, branch, selection, tuning
      or payload changes. If source identity cannot be proved, fail
      closed. DeepSeek stayed stopped through this review; mesh-llm
      was the sole GPU app at 649 MiB with 122,020,952 kB
      MemAvailable after the pre-model failure.
      Independent final exact-staged audit cleared versioned recovery
      plan SHA-256
      `7e2261938245436e8ce183ef37799a014778b33ac046ea5841be5c5164d8ffe0`,
      import-order-only bootstrap SHA-256
      `d8ad860c0d03404920b76ed75bf457f65e1dbc1c4d07d13e4b232f6017a91c28`
      and runner SHA-256
      `bdcb50c3af4b01f7db87bd0b1c5227d9b0315837babf381ebbeb4f6388efb4f8`.
      The independent pinned-devenv/12 GiB CPU preflight completed
      after 222.64 s with `SOURCE_BOUND_V2_IMPORT_ORDER_PREFLIGHT_GO`,
      the exact frozen source plan and CHECK receipt, no Qwen/actor/root
      and at least 101.7 GiB MemAvailable. The launch preflight found
      no heldout actor, cache, archive, root or result; the v1 failed
      marker/log and exact source/CHECK hashes remained unchanged.
      Mesh-llm was the sole GPU app (PID 1412866, 649 MiB), with
      122,052,524 kB MemAvailable and DeepSeek still exited.
      The exact guarded heldout v2 attempt02 then launched detached
      as PID 1772011 / PPID 1 / session ID 1772011 with stdin
      `/dev/null` and isolated stdout+stderr, reusing the same frozen
      64 identities without reranking or tuning.
      That v2 run completed 2026-10-07T17:36:13Z:
      `COMPLETE phase=HELDOUT_FRESH_MATCHED_PAIRED_COMPLETE exit=0`,
      marker SHA-256
      `c7ee1fb88e64f66874a0c4c6b76b5116419364ce1fa1a06414ccd79914d98245`.
      The fresh matched report SHA-256 is
      `bca17032787f287e34f478f852682dabf6f86a70133ee0762a0fff54ac18e49a`.
      All 28/28 target points from 18 distinct heldout UIDs were
      paired-stable; matched declared-root correctness rose
      **3/28 → 12/28**, nine gains across five distinct UIDs, zero
      regressions and bit-exact no-route Torch logits. All 56 original
      batch16/solo roots passed fidelity before any helper (native
      SHA-256
      `da02349556aeac04d4f74afd039a38ad528df175f7e6d3379bc1cd31e7ae1e83`);
      15 changed choices added 30 matched helper roots. The exact
      86-arm all-member audit SHA-256
      `6b34d915a07b799f5f3488db3e490141ab769c7977009f59914e0134f8934fc4`
      found zero non-target declared-root regressions, new caps and
      own-actor drifts. The final read-only verifier exited 0
      (log SHA-256
      `f3ca8b3d1191b190b58b21f68d5f7b77ff3f16c2c9c7e968b16c7a53f5c6b5d6`).
      This measures delegated roots, not whole-episode success; no
      heldout tuning, reranking, model selection or bundle promotion
      followed. The detached runner exited, e442's sole GPU compute
      app was the untouched mesh-llm PID 1412866 / 649 MiB, and
      MemAvailable was 121,891,744 kB.
    - **Returning the borrowed DeepSeek workers, 2026-10-07 UTC.**
      The read-only 17:39:53Z preflight found `vllm_dsv41` `Exited (0)`
      with its original `unless-stopped` restart policy and image
      `vllm-dsv41:exl3a` on all three Sparks, no compute app on
      a0a0 or 6d1b and only mesh-llm on e442; MemAvailable was
      121,994,816 / 123,137,864 / 123,584,548 kB on e442 / a0a0 /
      6d1b. The existing containers then started workers first:
      6d1b/rank 2 at 17:40:03Z, a0a0/rank 1 at 17:40:19Z, and
      e442/rank 0 at 17:40:36Z. Each returned `running` with
      `unless-stopped` intact; e442's separately owned mesh service
      remained active with PID 1412866.
      At 17:48:31Z, 475 s after the head started, `/v1/models` on
      e442:8888 listed `deepseek-v4.1-flash` with HTTP 200.
      A tiny deterministic `/v1/completions` request (prompt
      `"The capital of France is"`, `max_tokens=8`, temperature 0)
      returned HTTP 200 and `" Paris. The Eiffel Tower is"`.
      The same model-listing and completion checks returned HTTP 200
      directly at `127.0.0.1:8888` **on e442**. A subsequent
      read-only check found all three containers still `running`
      under `unless-stopped`, with the original image unchanged;
      mesh-llm remained active at PID 1412866. MemAvailable was
      16,581,864 / 18,184,564 / 19,230,328 kB on e442 / a0a0 /
      6d1b. The borrowed GPU window is closed; no further rwkv-clm
      Spark GPU job was started after DeepSeek resumed.
  - **Status 2026-10-15** (user's read-only probe, 23:55 UTC): `vllm_dsv41` is resident on
    gb10-node-3 and gb10-node-2, about 97 GB of GPU memory each, with MemAvailable about 12 / 14
    GiB. Spark GPU work needs a new user-authorized borrow.
  - **Borrowed again 2026-10-16** (user: "we can stop linux-host-a's llama service or use deepseek
    from the sparks. do what will give the best result"). The Sparks were chosen over linux-host-a:
    e442 holds the selected bundle, the models, a CUDA venv and the rsi9 lineage, while linux-host-a
    lacks the bundle and has 32 dirty synced files a `scripts/remote.sh` sync would delete.
    Read-only pre-check at 13:13:38 EDT: vLLM had 0 running and 0 waiting requests; the GPUs
    held only `VLLM::Worker_TP0/1/2` (97,308 / 96,832 / 96,574 MiB) and e442's mesh-llm (PID
    1412866, 649 MiB). `docker stop -t 60 vllm_dsv41` returned on e442 at 13:13:52, a0a0 at
    13:14:06 and 6d1b at 13:14:20 EDT, all with exit status 0 (restart policy still
    `unless-stopped`; nothing removed). Afterwards only mesh-llm remained on a GPU and
    MemAvailable was 115.9 / 117.2 / 117.7 GiB. The rwkv-clm jobs run from isolated workspaces
    `~/rwkv-clm-eval-20261016` (source exports with their own uv venvs, a private copy of
    `runs/cache/actions.sqlite`), so the main checkouts, their venvs and the registered
    `runs/cache` stay untouched.
    - Jobs in the window: three sealed runtime checks (e442, a0a0, e442; about 15 min each),
      two lossy real-model diagnostics on a0a0 (about 35 min each) and the preregistered
      rsi9 Fresh64 gate on e442 (18:30:54–18:36:42Z); see docs/RESULTS.md.
    - **Restored** at 14:42 EDT after a read-only check (only mesh-llm on any GPU, no job of
      ours running, MemAvailable 116.3 / 117.2 / 117.7 GiB): `docker start vllm_dsv41`
      returned on 6d1b at 14:42:57, a0a0 at 14:43:03 and e442 at 14:43:09 EDT, all with exit
      status 0. `/v1/models` on e442:8888 listed `deepseek-v4.1-flash` at 14:51:16 (about
      487 s after the head started), and the test completion returned `" Paris."` with HTTP
      200 in 0.40 s. Afterwards all three run under `unless-stopped` with 0 restarts,
      `VLLM::Worker_TP0/1/2` hold 93,926 / 94,250 / 94,006 MiB, MemAvailable is 15.2 / 16.7 /
      18.0 GiB, and mesh-llm (PID 1412866) is unchanged. The borrowed window
      (13:13:52–14:43:09 EDT) is closed.

- **Zero-Nix Mantle environment** on A and B:
  Ubuntu's `~/.profile` puts `~/.local/bin` on the PATH of login shells (as used by `remote.sh`).
  Enter the project shell with `mantle shell` (or `mantle direnv hook <shell>` /
  `mantle direnv export --format sh`), and validate with
  `mantle eval mantle.ncl` / `cargo xtask mantle-check`.
- **Rust on aarch64 (A), inside `mantle shell`:** `cargo fmt --all --check` and
  `cargo clippy --all-targets -- -D warnings` are clean (clippy 20 s cold). `cargo test -j 8
  --no-fail-fast` after 9b12a23: 84 passed, 0 failed, 0 ignored (the earlier 82 plus 2 rebind
  tests).
  - **Crash-recovery flake, fixed in 9b12a23.** Before it, the result was 81 passed, 1 failed:
    `swarm-core/tests/network.rs::crash_and_recovery_matches_uninterrupted_run` failed in 7 of
    10 isolated runs with "binding iroh endpoint: Address already in use" (it passed on bonsai).
  - Cause: `Cluster::crash_and_restart` rebound the crashed node's address right after
    `endpoint.close()`. Iroh closes the UDP socket only once every `Endpoint` clone is dropped,
    and the crashed node's aborted tasks drop theirs asynchronously.
  - Fix: the restart now binds through `transport::rebind_endpoint`. It retries only AddrInUse,
    with a doubling backoff for up to 2 s; any other error fails at once. On A the rebind needed
    at most one retry (≤ 25 ms), and 20 of 20 isolated runs passed.
- **Models on A and B:** `scripts/fetch-models.sh` ran as a job on each
  (`REMOTE_HOST=<host> scripts/remote.sh job start fetch-models -- 'HF_HUB_DISABLE_XET=1
  HF_HUB_DOWNLOAD_TIMEOUT=60 bash scripts/fetch-models.sh'`). Both finished in about 10 min
  (15:22–15:32 EDT, Qwen3-8B at 35–66 MiB/s): all 11 pinned sha256 checks ok, 22 GB, no partial
  files. On a0a0 the vocab cross-check prints a WARNING because `find` reached RWKV-v5's
  `rwkv_vocab_v20230424.txt` before RWKV-v7's; e442 compared against the v7 copy and found it
  identical.
- **A → B over ConnectX:** A's `~/.ssh/config` has `Host dspark-worker` (10.44.0.2, key
  `~/.ssh/dspark-cluster`), so `rsync -e ssh … dspark-worker:…` from A to B works (RTT ≈ 0.5 ms);
  A's default key is refused.
- **Python / torch** on the Sparks (aarch64, CUDA) is set up separately, through the project's
  `cuda` extra.

### djev (DiffusionGemma) on gb10-node-3

Structured decisions for the hybrid: [mmastrac/djev](https://github.com/mmastrac/djev) serves
Jev's `POST /v1/systemone` (noul / choice / score / span reads with probabilities) in front of
vLLM serving DiffusionGemma 26B-A4B NVFP4. It is deployed with
[mmastrac/djev-spark](https://github.com/mmastrac/djev-spark), user-level only: no sudo and no
system configuration. Everything lives under `~/djev/` on e442, outside the repo. It was set up
on 2026-09-27 (EDT) next to the rwkv-clm jobs.

- **Pins.**
  - `~/djev/djev-spark` is at `08b708e51bb8d9f4eba0e85b61dab0be7093d20e`.
  - `~/djev/djev` (reference only) is at `e5841cf41e9211608e698492658685c36e24e77a`. The image
    takes the server at `DJEV_REF=9a67e54` (`9a67e54845388020a223c87c42b2dc5133f39e0e`, branch
    `djev-spark-build`), which is not an ancestor of that HEAD. `/opt/dgemma/structured_server.py`
    in the image has the same md5 as that commit's file.
  - Build args: `BASE=vllm/vllm-openai:nightly-e9757321527ca1ecd514c07c1418dd2c53da3d19` (pulled
    as `sha256:427c69f9…`, 22.1 GB, arm64; vLLM `0.29.1rc1.dev573+ge97573215`),
    `VLLM_REF=2751ece02505565231a1368b21f43825a1637192` on `mmastrac/vllm`, and
    `VLLM_BASE=e9757321527ca1ecd514c07c1418dd2c53da3d19`. The build verified the seven perf
    branches of `vllm-stack.tsv` and overlaid 12 vllm files.
  - `docker compose build` ran with BuildKit and kept `patches/verify_image.py` ("image ok"). It
    took 3 min 14 s and produced `djev-spark:latest` = `sha256:54ca2566…` (22.3 GB).
  - Checkpoint `models/dgemma`: `nvidia/diffusiongemma-26B-A4B-it-NVFP4` at
    `ec4ff3df205028f4e81c954c2227f9312b3ec2ea` (not gated, Apache-2.0). It has 14 files and
    18,864,432,762 bytes, every size equal to the HF API's, and downloaded in about 3 min.
    `scripts/download-model.sh` cannot pin a revision, so the download used the base image's
    `hf`:

    ```sh
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf \
      -v "$PWD/models:/models" --entrypoint hf <BASE> download \
      nvidia/diffusiongemma-26B-A4B-it-NVFP4 --revision ec4ff3df205028f4e81c954c2227f9312b3ec2ea \
      --local-dir /models/dgemma
    ```

- **Override** (`compose.override.yaml`, ours): `runtime: runc` and `gpus: all`. The daemon has
  no `nvidia` runtime (no `/etc/docker/daemon.json`, and no sudo to add one), so djev-spark's
  `runtime: nvidia` cannot start. The container now gets the same device request as `vllm_dsv41`
  (`Driver ""`, `Count -1`, `Capabilities [[gpu]]`).
- **Env** (`.env`, lean profile):
  - `MAX_SEQS=16`, `CANVAS=256`, `CANVAS_SCHEDULE=[[1, 2, 256], [3, 6, 128], [7, 16, 64]]` and
    `MAX_MODEL_LEN=8192` (4096 until 2026-09-28 02:11; see "Context bump" below).
  - `KV_CACHE_GB=3` (was 2), `HEADROOM_GB=12`, `TRANSIENT_COPIES=2`, `GPU_UTIL=0.25`,
    `TORCH_MEM_FRACTION=0.28` and `MAX_SAMPLES=8`.
  - `MAX_JOBS=2` halves the first start's FlashInfer JIT parallelism.
  - The served name stays `dgemma`; everything else keeps its default.
  - Batch sizes above the last schedule range keep its width (64), per the image's
    `diffusion_scheduler.py`.
  - TORCH_MEM_FRACTION caps each worker's allocator. It must stay above GPU_UTIL.
  - With the KV pool fixed, vLLM skips memory profiling (`reserved 2.0 GiB memory for KV Cache
    as specified by kv_cache_memory_bytes`), so GPU_UTIL only sets vLLM's start check. On this
    UMA box that check compares MemAvailable (psutil), not the driver's free figure, with
    GPU_UTIL × 121.7 GiB = 30.4 GiB. The entrypoint's guard (43 GiB since the context bump, 42 before) is stricter.
- **First start**, at 23:53:25 EDT, after dagger's selflearn-smoke had left its embed step.
  - The entrypoint logged `memory: 117 GB available, need 42 (weights 19 + KV 2 + start-up
    transient 9 + headroom 12)`; its figures are GiB. Loading the two shards took about 100 s.
  - FlashInfer autotuning saved 32 configs under `cache/`, and graph capture took 6 s and
    2.13 GiB. Both ports answered after 206 s, at 23:56:51.
  - A watchdog (under 20 GiB available, or the container restarting, means
    `docker compose down`) saw MemAvailable fall no lower than 75.3 GiB, at 23:56:16 during the
    autotune. That was 117.0 before the start, with a small rwkv-clm process (1–3 GiB) running.
- **Memory with djev resident.**
  - About 27 GiB right after the start: MemAvailable went from 117.0 to 86.9 GiB, with a 3.3 GiB
    rwkv-clm process also on the GPU.
  - In the first minutes `VLLM::EngineCore` held 20.8–21.5 GiB (nvidia-smi). The container's
    cgroup held 6.6 GiB of host memory (peak 12.7 GiB; peak RSS summed over its processes
    14.5 GiB). The cgroup does not count GPU allocations.
  - It grows under load, because the torch allocator keeps what it has taken. At 01:37 on
    2026-09-28, after the bench and teach's reads, `VLLM::EngineCore` held 27.4 GiB and the
    cgroup 5.0 GiB of anonymous memory: about 32 GiB in all. `TORCH_MEM_FRACTION=0.28` caps torch
    allocations at 34.1 GiB, so plan for up to about 40 GiB [inferred: the cap, the CUDA context
    and the container's processes].
  - The first start peaked at about 38–40 GiB [inferred from the MemAvailable minimum]: the
    autotune and compile transients on top of the weights. Later starts reuse `cache/`.
  - nvidia-smi's memory fields read `[N/A]` on GB10. `cudaMemGetInfo` (via `docker exec dgemma
    python3`) gave 36.3 GiB free of 121.7 GiB while MemAvailable was 77.3 GiB, with an 11.5 GiB
    rwkv-clm train step running. The driver does not count page cache as free, so
    `capped_reservation` is bounded by that figure.
    - At 01:37 it was 16.8 GiB free against 47.1 GiB MemAvailable, with djev, a 24.1 GiB and a
      4.9 GiB rwkv-clm process resident.
- **Context bump** (2026-09-28, approved by Main, done by teach):
  - The change: `MAX_MODEL_LEN` 4096 → 8192 and `KV_CACHE_GB` 2 → 3, with the old file kept as
    `.env.bak`. Teach's coordinator views with 18–19 candidates need 4.26–4.35k prompt tokens,
    because the candidate text is in both the state and the criteria.
  - Recreated with `docker compose up -d` at 02:11:53. MemAvailable was 58.0 GiB with the old djev
    resident, the collection adapter was idle (swarm's hold file), and dagger's train step was still
    running.
  - The entrypoint logged `memory: 87 GB available, need 43 (weights 19 + KV 3 + start-up transient
    9 + headroom 12)`. The model loaded in 140.7 s (17.08 GiB), and `/health` answered at 02:16:15,
    about 4.4 min after the recreate.
  - vLLM: `GPU KV cache size: 43,271 tokens, Maximum concurrency for 8,192 tokens per request:
    5.28x`. `/v1/models` reports `max_model_len` 8192.
  - Resident right after the start: `VLLM::EngineCore` 21.9 GiB (nvidia-smi) plus 7.1 GiB of
    container host memory, about 29 GiB. `cudaMemGetInfo` showed 48.8 GiB free of 121.7 GiB, with
    MemAvailable 94.8 GiB once dagger's train had ended.
  - Plan for about 27–32 GiB resident, up to the 34.1 GiB torch cap (`TORCH_MEM_FRACTION` 0.28)
    plus the container's processes. The start guard now needs 43 GiB.
  - Check: all 20 views that had failed with HTTP 400 read with 200, at 4,261–4,353 prompt tokens.
  - To roll back: `cp .env.bak .env && docker compose up -d`.
- **Start and stop** on e442, in `~/djev/djev-spark`: `docker compose up -d` and `docker compose
  down`; `docker compose logs -f dgemma` follows the log.
  - Compose keeps `restart: unless-stopped`, so a running djev comes back after a reboot.
  - Start it only with at least about 50 GiB available: the entrypoint refuses below 43 GiB (42 before the context bump), and
    the first start peaked about 12 GiB above the 27 GiB it settled at.
- **Endpoint.** `http://gb10-node-3:8011` is djev: `POST /v1/systemone`, structured or plain
  `POST /v1/chat/completions`, `GET /health`. `:8010` is vLLM's OpenAI API with served name
  `dgemma` and `max_model_len` 8192.
  - Host network, all interfaces, no API key.
  - From linux-host-b, `curl http://gb10-node-3:8011/health` (Tailscale MagicDNS, or 100.64.0.10)
    answers in 0.1 s. Through ssh instead: `ssh -o IdentitiesOnly=yes -i ~/.ssh/framework -o
    HostKeyAlias=192.0.2.12 -f -N -L 127.0.0.1:18011:127.0.0.1:8011 user@gb10-node-3`,
    then `http://127.0.0.1:18011`.
  - A prompt longer than `MAX_MODEL_LEN` minus the read's canvas gets HTTP 400 from vLLM; djev's
    server has no length check of its own. At 4096, 20 of teach's 272 hier_test coordinator views
    (18–19 candidates, 4.26–4.35k tokens) hit this. The bump to 8192 fixed it.
  - The mesh override `diffusiongemma` in `~/.omp/agent/models.yml` does not match: this
    instance serves `dgemma` and is not on the mesh.
- **Smoke** (23:57, while an rwkv-clm train step shared the GPU):
  - `/health` 200 on both ports; `/v1/models` lists `dgemma`.
  - Plain generation on :8010 (`max_tokens` 64, `enable_thinking` false): HTTP 200 in 1.62 s,
    27 completion tokens: "Sharing facts ensures the entire team makes informed decisions based
    on a complete picture, preventing redundant work and costly errors."
    - Sending `temperature` gets HTTP 400: vLLM rejects temperature, min_p, seed, min_tokens,
      logit_bias, bad_words and allowed_token_ids for diffusion models.
  - `/v1/systemone` with `samples: "auto"`, one read each:
    - choice, which of agents A/B/C takes a log-summary task: `A`, p = 0.987, in 1.49 s cold and
      0.94 s warm.
    - noul, does agent A need to reply: 0.999, in 0.27 s.
    - span, on the invoice example: `invoice_id` "A-1042" [9, 15] with confidence 0.994 and
      `amount` "$1,234.56" [51, 60] with confidence 1.000, in 1.55 s over 2 reads.
- **Bench**, 23:58–00:01 EDT, with the rwkv-clm train step (11.6 GiB) sharing the GPU the whole
  time, so these are not idle-box numbers. The scripts were derived copies of djev-spark's with
  shorter client lists (`~/djev/bench/`).
  - djev-spark's own idle-GX10 figures, at its defaults, were 9.58 req/s and p50 0.10 s for
    1-client reads, and 94 / 144 tok/s for 1- / 4-way generation.
  - The lowest MemAvailable during the bench was 69.7 GiB.

  `read-curve.py 15`, a three-question state per request:

  | samples | clients | req/s | decisions/s | p50 s | p95 s |
  |---|---|---|---|---|---|
  | 1 | 1 | 1.70 | 5.1 | 0.64 | 0.83 |
  | 1 | 4 | 7.18 | 21.5 | 0.53 | 0.92 |
  | 1 | 8 | 13.60 | 40.8 | 0.54 | 0.94 |
  | 4 | 1 | 2.10 | 6.3 | 0.46 | 0.89 |
  | 4 | 8 | 4.29 | 12.9 | 1.84 | 2.49 |

  `gen-bench.py`, 200-token completions:

  | concurrent | requests | tok/s | req/s | mean s per request |
  |---|---|---|---|---|
  | 1 | 8 | 28.1 | 0.14 | 7.12 |
  | 4 | 16 | 61.3 | 0.31 | 12.04 |

## scripts/remote.sh

```sh
scripts/remote.sh sync                                # mirror repo -> $REMOTE_HOST:~/git/rwkv-clm
scripts/remote.sh run mantle shell -c cargo build     # sync, then run in the repo (bash -l)
scripts/remote.sh run 'cargo test --workspace'
scripts/remote.sh fetch runs/ runs/                   # copy results back; never deletes
scripts/remote.sh job start train1 -- 'cargo run --release -p rsi-runner -- ...'   # detached
scripts/remote.sh job status train1                   # running/exited/killed + last lines
scripts/remote.sh job log train1 -n 50
scripts/remote.sh job kill train1
```

- **`sync`** mirrors the working tree **including `.git/`**, so remote runs can record the commit.
  It deletes remote files that were removed locally. Excluded paths are never touched on the
  remote: `target/`, `.venv/`, `__pycache__/`, `*.pyc`, `/models/`, `/runs/`, `/.cache/`,
  `/.mantle/`, `/.devenv*`, `.direnv/`, `/result*`; the generated-data paths `/data/`, `/python/data/` and
  `/python/runs/`; and the node-key paths `/configs/**/keys/`, `/configs/**/run/` and `*.key`
  (the same set as `.gitignore`, including `/configs/keys/` and `/configs/run/`).
  - **Generated data** (datasets, episode files, caches) therefore stays on the host that made
    it: data written on linux-host-a under these paths is never deleted by a sync from linux-host-b, and
    local data is never sent. Copy data deliberately: `fetch` to bring it back, plain `rsync`
    or `scp` to send it.
  - **Node identities** also stay on the host that generated them (configs/README.md): a local
    key is never sent, and a key that exists only on the remote is never deleted. If a
    remote-only directory holds such a key, rsync keeps it and prints
    `cannot delete non-empty directory` (exit status 0).
  - **Lockfiles** generated remotely (`/Cargo.lock`, `/mantle.lock`, `uv.lock`) are kept while
    they are missing locally. Use `fetch` to bring them back.
- **`run`**:
  - A single argument is run as a bash snippet. Several arguments are run as an exact argv.
  - The remote exit status is passed through; 255 means ssh itself failed.
  - The command is base64-encoded, so fish never parses it.
- **Connection handling**:
  - `ConnectTimeout` is 180 s, with 5 attempts and backoff of 5, 10, 20 and 40 s. Only transport
    errors are retried (ssh 255; rsync 10, 12, 24, 30, 35).
  - One ControlMaster connection is shared for up to 2 h idle. Its socket is in
    `$XDG_RUNTIME_DIR/rwkv-clm-ssh`, not `/tmp`.
  - rsync runs with `--partial --timeout=120`.
- **Environment overrides**: `REMOTE_HOST`, `REMOTE_USER`, `REMOTE_DIR`, `REMOTE_ADDR`,
  `REMOTE_JUMP`, `REMOTE_HOST_KEY_ALIAS`, `REMOTE_IDENTITY`, `REMOTE_CONNECT_TIMEOUT`,
  `REMOTE_RETRIES`, `REMOTE_MUX`, `REMOTE_TTY`, `REMOTE_RSYNC_PATH`. See `scripts/remote.sh --help`.
- **Per-host defaults** live in tables in the script, so `REMOTE_HOST` alone is enough for
  every known host: linux-host-a gets `HostKeyAlias=linux-host-a`, gb10-node-3 gets
  `HostKeyAlias=192.0.2.12`, and gb10-node-2 / gb10-node-1 connect to `REMOTE_ADDR`
  192.0.2.11 / 192.0.2.10 through `REMOTE_JUMP=workstation-host`. bonsai needs no entry.
- **Zero-Nix Mantle execution**: `scripts/remote.sh` puts `~/.local/bin` on `PATH` and requires no
  Nix daemon or substituter configuration. When `mantle` and `mantle.ncl` are present on the remote
  host, `job start` executes the job inside `mantle shell -c bash runs/jobs/<name>/cmd.sh`;
  otherwise it executes `bash runs/jobs/<name>/cmd.sh` directly using the host `PATH`.
- **Long jobs**: use `job` instead of `run` for anything longer than a few minutes, so a dropped
  connection cannot kill the work. The sections below describe how it behaves.

### Detached jobs (`scripts/remote.sh job`)

- **`job start <name> [--budget D] [--grace D] -- <cmd...>`**
  - Syncs first. The command follows the same rule as `run`: one argument is a bash snippet,
    several are an exact argv.
  - On the host it starts the job's supervisor, `runs/jobs/<name>/wrapper.sh`, with
    `setsid nohup`, so the job survives the ssh connection.
  - The supervisor runs `mantle shell -c bash runs/jobs/<name>/cmd.sh` (or direct `bash` when
    `mantle` is not installed) from the repo root, in a session of its own and with
    `RWKV_CLM_JOB_ATTEMPT` set to the attempt's id. stdout and stderr are appended to
    `runs/jobs/<name>/log`.
  - **`--budget D`** (`90`, `90s`, `15m`, `4h`, `2d`) bounds the attempt's total wall time,
    shell setup included. The supervisor records the budget and deadline in `status.json`
    before the command runs, and enforces them on the host, so losing ssh changes nothing. When
    the deadline passes it stops the attempt's processes: SIGTERM, then SIGKILL after
    `--grace D` (default 30s). Without `--budget` a job is unbounded, as before.
  - A zero or malformed duration is refused before anything is synced. A host without `ps`,
    `setsid` or `/proc` refuses to start a job, since it could not track the job's processes.
  - It refuses to start, with exit code 1, while a job of the same name is running.
  - If an older run with that name exists, it is kept as `runs/jobs/<name>.<YYYYmmdd-HHMMSS>/`.
- **The attempt's processes** are the command's session plus any process carrying the
  attempt's `RWKV_CLM_JOB_ATTEMPT`, so a child that starts its own session is still found.
  - That is the boundary of every stop and every `settled`. A process that leaves the session
    and also clears its environment is outside it. A cgroup would close that gap; this does not
    use one.
  - Unrelated processes are never signalled.
  - When the command exits, whatever it left running is stopped the same way.
- **`runs/jobs/<name>/status.json`** is written by the supervisor:
  - `state`: `running`, then `exited` (completed or failed), `killed` (cancelled), `expired`
    (out of budget) or `interrupted` (the supervisor vanished).
  - `reason`: `completed`, `failed`, `cancelled`, `budget_exhausted` or `interrupted`.
  - `cleanup`: `settled` when no process of the attempt is left, else `unverified`. It is
    never `settled` for an interrupted attempt.
  - Also `name`, `attempt`, `pid` (the supervisor), `command_sid`, `budget_s`, `grace_s`,
    `deadline`, `host`, `cwd`, `git` (`git describe --always --dirty` of the synced tree),
    `command`, `started_at`, `ended_at`, `exit_code` and `log`. `ended_at`, `exit_code`,
    `reason` and `cleanup` are `null` while the job runs.
- **`job status <name>`** prints `status.json`, a state line and the last 10 log lines.
  - A `running` record whose supervisor is gone becomes `interrupted`, with `cleanup`
    `unverified`. This happens after a reboot or a SIGKILL, and is recognised by the attempt id
    in the supervisor's command line, not by its pid alone. The count of the attempt's
    processes still running is printed. Nothing is restarted or moved.
  - An unknown name exits with code 1.
- **`job log <name> [-n N]`** prints the whole log, or its last N lines.
- **`job kill <name>`** sends SIGTERM to the supervisor, which stops the attempt the same way
  (grace, then SIGKILL) and records `killed` / `cancelled`. A record written before supervisors
  existed has no attempt id; its whole session is stopped instead, as before.
- **What a job budget is not.** It bounds one attempt's wall time on its host, and nothing else.
  - Host memory stays with `memguard` (`python/scripts/pipeline_lib.sh`) and the cooperative
    launcher's watchdog (`train/coop/launch.py`). GPU admission is the next section.
  - A swarm run's episode and proposal budgets bound work inside the runtime.
  - Nothing here meters money.
- **Copying results back**: `scripts/remote.sh fetch runs/jobs/<name>/ runs/jobs/<name>/`.
  `pueue` 4.0.4 is also installed on linux-host-a as an alternative.

Checked on linux-host-a on 2026-09-26:

- A job running `sleep 15` then `exit 3` showed `running`, then `exited, exit code 3`. A second
  start with the same name was refused with exit code 1.
- `sleep 600` was killed to `killed, exit code 143`; no `sleep` process was left behind.
- Restarting a finished name archived the old directory.

Checked on linux-host-a on 2026-11-07 (budgets, #19): a TERM-ignoring child in its own session under
`--budget 90s --grace 10s` was stopped at the recorded deadline with no ssh session attached. The
record ended `expired` / `budget_exhausted` / `cleanup: settled` (exit 143), and no process with the
attempt's marker remained.

### Accelerator admission (`python -m rwkv_clm_adapter.admission`)

Cooperating launchers take an exclusive, host-local admission to an accelerator before they load a
model, whatever their checkout or job name (issue #20). State is in `$RWKV_CLM_ACCEL_DIR` (default
`~/.cache/rwkv-clm/accel`), per device:
- `<device>.lock`, an flock;
- `<device>.owner.json`, the holder. It is written as soon as the lock is taken, with
  `state: measuring` until the headroom check admits it, so a refusal in that window names the
  holder;
- `<device>.events.jsonl`, the receipt: admission (`admitted`, `refused`,
  `stale_owner_replaced`), the process (`started`, `exited`) and cleanup (`released`,
  `release_pending`, `release_ignored`), each recorded separately.

- **`run --device gpu0 [--min-gpu-gib G] [--min-host-gib H] [--wait S] -- CMD...`**
  - Takes the lock atomically, then measures headroom while holding it: host MemAvailable, and
    the GPU's free memory from `torch.cuda.mem_get_info` in a subprocess.
  - A refusal exits with code 75 and starts nothing. Refusals cover another owner, too little
    room, and a sensor that fails, hangs or answers nonsense; an unknown is never taken for room.
  - Admitted, it runs CMD with the lock's descriptor inherited and `RWKV_CLM_ACCEL_ATTEMPT` set
    (default: the job's `RWKV_CLM_JOB_ATTEMPT`). It forwards SIGTERM, SIGINT and SIGHUP to CMD,
    and releases when CMD exits.
  - If the admitting process dies, the device stays held until CMD and every descendant that
    kept the descriptor are gone.
- **`status`** shows the holder, or `free` with any stale record. **`release --attempt ID`** is a
  late cleanup: it clears only a record of that attempt while nobody holds the lock, and never
  touches a newer owner.
- **`inventory`** prints this host's facts: device ownership, headroom, GPU backend, and
  `--artifact PATH=SHA256` presence. **`plan --allowlist HOSTS.json --inventory HOST=FILE ...`**
  is a dry run over those facts. It classifies every allowlisted host as unavailable, stale,
  incompatible, missing_artifact, busy, low or ok, with the age of its facts, and selects the first
  ok one or refuses (exit code 3).
  - Inventories are collected by hand, for example
    `scripts/remote.sh run 'cd python && .venv/bin/python -m rwkv_clm_adapter.admission inventory'`.
  - A plan is not an execution grant: the launch on the selected host goes through `run`, which
    admits afresh. Explicit placement stays the default, and locked Spark cohorts stay on their
    Sparks.
- **Who takes it.**
  - `python/scripts/run_runtime_eval.sh` runs everything after the `runs/adapter.hold` wait under
    one admission. Its GPU floor is the adapter's own reservation (`RESERVE_VRAM_GB`, default 20)
    and its host floor `ACCEL_MIN_HOST_GIB` (default 12); `ACCEL_WAIT_S` (default 0) is how long it
    waits for another owner.
  - The cooperative launcher (`train/coop/launch.py`) admits with its own preflight as the
    measurement and passes the descriptor to every owned process.
  - A launcher already running under an admission keeps it.
  - `runs/adapter.hold` remains an operator override that launchers wait on first.
- **Limits.**
  - Only cooperating launchers take the lock. Another user's or service's GPU use is seen only
    through the headroom measured after locking.
  - Nothing is ever killed to make room.
  - No throughput or utilisation gain is claimed.

## Hardware

| | linux-host-a (`scripts/remote.sh`'s default host; bonsai and the DGX Sparks have their own sections) | linux-host-b (local) |
|---|---|---|
| OS | NixOS 26.11, build 26.11.20260908.e9b9cbe, kernel 7.2.4 | NixOS 26.11, build 26.11.20260924.34ca302, kernel 6.18.51 |
| CPU | AMD Ryzen AI MAX+ 395, 16 cores / 32 threads, 5.19 GHz max | same |
| RAM (visible to the OS) | 62 GiB, 51 GiB available; zram swap 54 GiB, 2.2 GiB used | 121 GiB, 46 GiB available; zram swap 106 GiB, **85 GiB used** |
| GPU | Radeon 8060S, gfx1151, 40 CU. **64 GiB dedicated VRAM** plus 48 GiB GTT (`amdgpu.gttsize=49152`, `ttm.pages_limit=12582912`); torch reports 64.0 GiB | Radeon 8060S, gfx1151; 4 GiB VRAM plus 100 GiB GTT |
| ROCm on the host | rocminfo/rocm-smi (runtime 1.18), `/dev/kfd` and `/dev/dri` mode 0666, no hipcc. The torch wheel bundles ROCm 7.2 | rocminfo/rocm-smi |
| Disk | `/` (ext4, 1.8 TB) holds `$HOME` and `/nix`: **1.5 TB free**. `/tmp` tmpfs 32 GiB, empty | zfs, 111 GiB free. **`/tmp` tmpfs 61 GiB, 100 % full** |
| Load | 0.2–0.5, GPU idle (305 MiB VRAM in use). Other long-running work: nixarr qemu VM (2.5 GB), another user's python3.14 (1.6 GB, 6 days), mesh-llm, prometheus/grafana/loki | 3–4 (lean/lake builds, many agent sessions) |
| Network | index.crates.io, huggingface.co (~120 MB/s download), github.com, pypi.org, the pytorch rocm7.2 index and cache.nixos.org are all reachable | same |

Total physical memory on linux-host-a is 128 GB (64 GiB VRAM + 64 GB system) [inferred]. linux-host-b was not
suitable for model work when this table was written (memory pressure, full `/tmp`); on 2026-10-24 it
ran the served bundle end to end in parity with linux-host-a — see "This host as a real-model host"
below. For local commands that need temp space, set `TMPDIR` to somewhere under `$HOME`.

### This host as a real-model host (linux-host-b, 2026-10-24)

linux-host-b is the same Strix Halo CU as linux-host-a (Radeon 8060S, gfx1151) with a **4 GiB VRAM
carve-out** instead of 64 GiB, so every weight page lives in GTT (torch reports 100 GiB). That
costs matmul throughput — 17.5 TFLOP/s bf16 at 8192³ against linux-host-a's 32 TFLOP/s at 4096³ —
but at a serving packet's size it costs almost nothing: on the identical frozen scenario
(`e4e4ffbb…`) and the identical bundle (`5c2461cf…`), one `single-agent` episode solves 100% in
18.20 s here against 18.05 s on linux-host-a, with decision p50 134.8 against 122.9 ms and 3.45
against 3.29 s of backend time. Evidence: `runs/local_gpu_20261024/measurements.json`.

What the measurements say (all on linux-host-b, `python/scripts/`):

| probe | result |
|---|---|
| `gpu_probe.py` | bf16 17.54 TFLOP/s, fp32 0.92; fla chunk vs fused-recurrent agree (bf16 out cos 0.99999374) |
| `gpu_encode_bench.py` (Qwen3-8B prefill) | sdpa bf16 392/511/1811 ms at 256/512/2048 tokens; **eager 1.55x slower at 2048** (2813 ms); fp16 no faster than bf16 |
| `gpu_encode_graph_probe.py` (HIP graph replay) | 0.996-1.011 of the plain forward at exact shapes 48-256 tokens: **no win**, so per-call launch overhead is not the cost |
| `gpu_memory_bench.py` | ingest 3×20 tokens 65.8 ms, single read 57.0 ms, one-token ingest 52.0 ms (median) |
| `gpu_adapter_op_probe.py` | the live adapter's ingest op is 6.5-50 ms, so the trace's 2 s ingest-to-decision gaps are the runtime's request patience (the scenario's 2000 ms), not the adapter |

| `gpu_encode_compile_probe.py` | compiled prefill (static shapes) **0.874** of the pinned sdpa path at 210 tokens and **0.858** at 512; pooled embedding cos 0.9997; one-off compile 24-29 s per shape. `--dynamic` reuses one graph but gives back the win on short texts (0.971 at 210, 0.883 at 512) |
| `gpu_score_parity.py` | five real-shaped packets through a plain and a compiled adapter: same argmax on all five, per-score drift <= 0.20 |

The served encoder therefore **pins `attn_implementation="sdpa"`** in `LastTokenEncoder` rather
than inheriting transformers' default: a default flip would cost 1.55x silently.

A compiled encoder is therefore **opt-in only** (`--encoder-compile`): it is 13-14% faster once
warm, but every distinct padded length costs a 24-29 s compile and real traffic spans many
lengths (57-262 tokens in five packets), so a serving process would stall per new shape; the
backend caps compiled shapes at 4 and falls back to eager after that. Where the shape set is
fixed (sealed and paired campaigns) it is worth using. Its flag is part of the action-space
revision, so cached vectors never mix the two paths.
`run_runtime_eval.sh` takes `ENCODER_DTYPE` (bf16 default) so dtype can be measured without
patching the harness; on gfx1151 fp16 buys nothing, so bf16 stays the default everywhere.

Serving runs a **mode**, not a knob: `--serving-mode evidence` (default, one request at a time,
what sealed and paired evidence relies on) or `--serving-mode swarm` (packs the concurrent
`score_hybrid` reads of up to `--swarm-batch-max` 8 agents into one forward within a 2 ms
`--swarm-batch-window-ms` window, writes one JSONL line per batch to `--swarm-receipt`, and reports
`serving_mode: swarm` in `info` and a `swarm` block per batched decision). Swarm mode is 1.31x at
eight agents on a real 37-token read with a 0.040 worst score drift, so it never serves evidence
(docs/RESULTS.md, "Serving modes"). A mode comparison is
`runs/local_gpu_20261024/scripts/swarm-parity.sh` with `MODE=evidence` then `MODE=swarm`.

Where the remaining per-decision time is. A hybrid decision against a live adapter is
`read_and_project` **73 ms** at a fixed snapshot (60-token read; the second call at the same
snapshot returns identical scores), and the read alone is 63 ms. Three candidates were
measured and rejected:

- **A different kernel.** fla already dispatches by length — `seq_len >= 64` in
  `fla/layers/rwkv7.py` uses `chunk_rwkv7`, below it `fused_mul_recurrent_rwkv7` — and real
  reads measure 60-62 tokens (94% below 64 on linux-host-b single-agent), so they already take the
  fused kernel. At the lengths above the threshold the kernel sweep
  (`gpu_rwkv7_kernel_sweep.py`) shows fused is 0.19-0.33 of chunk, but 24 layers of that is only
  ~7 ms of a 73 ms request.
- **A cheaper read dtype.** `--rwkv-dtype fp16` measures 50.6 against 57.0 ms per read and
  57.5 against 65.8 ms per packed ingest, i.e. ~11-13% for numerics that move.
- **Dropping `cu_seqlens` for a single sequence** (no packing to describe). The read's hidden
  stays bitwise identical (max abs 0.0 at 60 and 128 tokens), but the returned recurrent state
  differs (max abs `wkv` 144.3, `att` 30.8, `ffn` 95.6 at 60 tokens), so every later ingest
  would drift; and it is not faster (67.0 → 174.5 ms median at 60 tokens including its cold
  first call, 0.972 of the packed path at 128).

What remains is **CPU-side**: the profiler on a 31-63 ms read shows `LayerNormFunction` 9.1 ms
over 74 calls, 334 kernel launches at ~18 µs each, `TokenShift` 2.7 and `GateOutputCorrection`
2.2 ms — roughly half the read inside fla's layer path, not in the GPU kernels.

fla syncs to the host once or twice per forward to read the packed lengths
(`prepare_maxlens`: `torch.max(cu_seqlens.diff()).item()`, memoized by tensor identity with a
4-entry queue). Two measurements settle what that is worth on this host:

- **Reusing one `cu_seqlens` tensor per packed-length tuple removes every host sync** without
  touching the dependency: 2 → 0 syncs per forward at 60 tokens, 1 → 0 at 128, because fla's
  own memo now hits. Latency 69.59 → 68.56 ms and 108.14 → 106.86 ms (0.985 / 0.988 of the
  fresh-tensor path), values bitwise identical. The backend does this now (`_cu_cache`,
  first 64 distinct length tuples); the fla suite passes 7/7 on this host including upstream
  parity (the memo checks live inside its state-carry test, so the gate's skip count does not move).
- **HIP-graph replay of a sync-free read is possible, and is not worth landing.** With no host
  sync left inside the forward the read captures and replays at **0.962 / 0.964** of the plain
  path (66.9 vs 69.6 ms at 60 tokens, 104.2 vs 108.1 at 128) — about 4 %, below any gate, and
  it needs static state buffers plus a graph per token length. An earlier "capture is
  impossible" reading was a probe artifact: that probe built a fresh `cu_seqlens` tensor inside
  the captured region, so the capture hit the sync itself.

Upstream 0.6.0 is the latest release and still host-syncs; the sync simply costs nothing
measurable (2 syncs are inside the run-to-run spread). `read-cpu-overhead` is therefore closed
as accepted: no dependency change, no graph, the memo-warm `cu_seqlens` only.

The four probe scripts are the tuning toolkit for any gfx115x host; each prints JSON. To run a
local real-model episode, `runs/local_gpu_20261024/scripts/measure.sh` wraps
`run_runtime_eval.sh` around one frozen scenario with `COND`, `RESERVE_VRAM_GB` and `TAG`.

The largest items in the local `/tmp` (read-only `du`; nothing was deleted):

| Size | Path |
|---|---|
| 12G | noble-m7-final.h5NLp2 |
| 11G | nanokvm-ramboot-PNh8Wj |
| 8.1G | molten-node-tests-81a2 |
| 2.8G | noble-m7-peer-target |
| 2.1G each | noble-m6-quality-xz-roundtrip, noble-m6-quality-stage-HxYiKy, noble-m6-quality-roundtrip, noble-m6-m5-regression-build-final1 |
| 2.0G | noble-m6-build-final1 |
| 1.7G each | molten-node-target-{commitgate,mainreview,stableconst}-20260925 |
| 1.3G | noble-m7-octet-clean.tMbzZK |
| 1.1G | noble-m6-workspace-target |

In total, `/tmp` holds 5,106 entries.

## Toolchains

linux-host-a system packages: mantle, direnv 2.37.1, git 2.55.0, rsync 3.5.0, curl 8.21, and pueue 4.0.4.

**Project environment (`mantle.ncl` / `mantle.devshell.ncl` / `.envrc`):**

- Pure zero-Nix Mantle environment declared in `mantle.ncl` and `mantle.devshell.ncl`, auto-loaded
  by `.envrc` (`mantle direnv hook <shell>` / `mantle direnv export --format sh`).
- Provides the Rust toolchain (cargo, rustc, clippy, rustfmt), C compiler, `pkg-config`, and
  workspace tools (`cargo xtask`).
- The minimum Rust version is 1.91, from iroh 1.2.0, irpc 0.17.0 and irpc-iroh 0.17.0. iroh's
  default TLS backend is ring, which only needs a C compiler, not OpenSSL.
- Validate the project manifest with `mantle eval mantle.ncl` (or `cargo xtask mantle-check`).
- Enter an interactive shell with `mantle shell`, or run a single command with
  `mantle shell -c <cmd...>`.
- Check the setup with: `scripts/remote.sh run mantle shell -c cargo --version`

**PyTorch (checked in a throwaway venv, `~/.cache/rwkv-clm-probe` on linux-host-a):**

- `torch==2.14.0+rocm7.2` (HIP 7.2.53211) sees "AMD Radeon 8060S" (gfx1151) with 64.0 GiB.
- 4096³ matmul: fp32 43 ms (3.2 TFLOP/s), bf16 4.2 ms (32 TFLOP/s), fp16 3.8 ms (36 TFLOP/s).
  Backward passes work.
- On start-up it prints "(null): No such file or directory" twice, with no effect on these checks.
- Install through uv with `--extra-index-url https://download.pytorch.org/whl/rocm7.2`. Use
  `--extra-index-url`, not `--index-url`, because uv gives extra indexes priority. `python/`
  handles this itself with `uv sync --extra rocm`.
- vLLM on gfx1151 has not been tested. CLM's reference server runs the encoder with
  `vllm serve --runner pooling`.

### Zero-Nix Mantle Stage 3, Fleet Daemons & Kiln Permissions

- **Zero-Nix Stage 3 workflow (`mantle 0.1.0`):**
  - Validate manifests and zero-Nix staged-index hygiene with `mantle eval mantle.ncl` and
    `cargo run -p xtask -- mantle-check` (`cargo xtask mantle-check`).
  - Inspect host store, active FUSE mounts (`lazy-store`, `omnibin`), and Stage 3 strict mode
    with `mantle status` and `mantle onboard`.
  - `.envrc` evaluates in `< 100 ms` (`env -i` verified at `17 ms`) with zero `cache.nixos.org`
    calls and `DEVENV_PROFILE` unset, exporting `MANTLE_COMPAT_MODE=strict`,
    `MANTLE_DEVSHELL_SCHEMA=mantle.devshell.v1`, `CARGO_INCREMENTAL=0`, and
    `ROCPROFILER_REGISTER_ENABLED=0`.
  - **Stale `.devenv/` cleanup on migrated hosts:** After confirming `git ls-files .devenv` is
    empty and no running process holds open file descriptors or memory mappings under `.devenv/`,
    remove the leftover untracked directory (`rm -rf .devenv`).
- **Mantle `rust-cache`:**
  - Inspect cache and peer metrics with `mantle rust-cache fleet-status` (there is no `status`
    subcommand).
  - Default `cargo` invocations keep `RUSTC_WRAPPER=""` per `mantle.ncl` (`env_policy`). For
    opt-in cached builds, invoke `mantle rust-cache cargo-accel --workspace . -- <cargo-args...>`
    (verified clean on `check -p xtask`).
  - `eval "$(mantle rust-cache activate)"` currently defaults `MANTLE_RUST_CACHE_POLICY` to
    `/var/lib/kiln-mantle/state/rust-cache/wrapper-policy.json`, which fails closed (`exit 70`,
    `open-wrapper-policy: No such file or directory`) unless pointed at the host-provisioned
    `/etc/kiln/mantle-rust-cache-policy.json` (fail-open when `/run/mantle-rust-cache/daemon.sock`
    is idle). Setting `RUSTC_WRAPPER="$HOME/.local/bin/mantle-rustc-wrapper"` without a policy
    file strips `PATH` and fails linker discovery (`linker 'cc' not found`).
- **Live user-level fleet daemons (`systemd --user`):**
  - Check active user services with `systemctl --user is-active`:
    `noble-iroh-store.service`, `mnemed.service`, `mneme-aspen-code-relay.service`, and
    `mantle-omnibin.service`.
- **Kiln fleet claim permissions & upstream Mantle discovery notes:**
  - **Kiln key permissions (`onix-core` admin fix):** On `linux-host-b`, `/var/lib/kiln-fleet`
    is `drwx--x--x kiln-fleet:kiln-fleet` and `/var/lib/kiln-fleet/iroh-secret.key` is
    `-rw-------` (`0600`) `kiln-fleet:kiln-fleet`, while the operator user is not a member of
    `kiln-fleet`. Never bypass file permissions locally; fix upstream in `onix-core` `main` (and
    deploy via `onix-deploy`) by either adding the operator user to
    `users.groups.kiln-fleet.members` with group-read permissions (`0750` dir / `0640` key) or
    configuring a user-owned Kiln client key/socket.
  - **Upstream `OnixResearch/mantle` native `mantle.ncl` shell discovery:** Installed
    `mantle 0.1.0` recognizes `mantle.ncl` in `mantle status` and `mantle onboard`, but
    `mantle direnv export --format sh` and `mantle shell` still require `mantle-project.ncl` or
    `crunch.ncl` (`no mantle-project.ncl or crunch.ncl found`). `.envrc` tolerates this cleanly
    and applies the deterministic `mantle.devshell.v1` exports directly until upstream
    `OnixResearch/mantle` enables native `mantle.ncl` shell discovery.

## Model and source artifacts (`~/git/rwkv-clm/models/` on the build/run host, gitignored)

`scripts/fetch-models.sh` downloads the pinned revisions and is safe to re-run; the full download
took about 3.5 min on linux-host-a. It writes `models/MANIFEST.tsv`, which lists every file with its
size and sha256 (a copy is fetched to local `models/`). Every weight file matched the sha256 the
Hub reports for its revision. Nothing is gated. Total size is 22 GB. The Hub requests were
unauthenticated.

| Path under `models/` | Source @ revision | Bytes | sha256 | dtype |
|---|---|---|---|---|
| `hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt` (+config.json, README, LICENSE) | Contrastive-LM/CLM-v0.1-8B @ e939398d4556fcd9400c76fa8c5a513202f42b0a (Apache-2.0) | 75,557,149 | b2b4a8c9c2d39263eff78a351eb909a342ce9b3bf21a3f07c1d1bf15f1c4eda5 | fp32 |
| `hf/Qwen/Qwen3-8B/` (5 safetensors shards, tokenizer, config) | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 (Apache-2.0) | 16,397,461,266 | per shard in MANIFEST | bf16 |
| `hf/fla-hub/rwkv7-0.1B-g1a/` (HF format, includes tokenizer and vocab) | fla-hub/rwkv7-0.1B-g1a @ 212410124ccec1199db846f15960111aa1fca59e | 383,222,576 | model.safetensors 569ad97767a155676c15b3357cd00d4fd1b0dff21b8533fc07a0917d45e00176 | bf16 on disk (config says float32) |
| `hf/fla-hub/RWKV7-G1j-1.5B-20260831/` | fla-hub/RWKV7-G1j-1.5B-20260831 @ 1045beb21e5be5cad784a9f47531850586e74015 | 3,056,515,157 | model.safetensors 40b0d5b8be0c3f84d69881d3ac1ae7f33efea779400bb0fc14f4ea8f1d91ab82 | bf16 |
| `hf/shoumenchougou/RWKV7-G1l-1.5B-20261031-FLA/` (candidate, not served; issue #29) | shoumenchougou/RWKV7-G1l-1.5B-20261031-FLA @ d8aeef85e31f0f07ee7d0cbf2999853ac43b1cde (Apache-2.0) | 3,054,894,936 | model.safetensors b14360abaa2d74a56e31180f7ee1ecd046409b6a199c13a516269f341563e5bb | bf16 |
| `hf/BlinkDL/rwkv7-g1/rwkv7-g1j-1.5b-20260831-ctx16384.pth` | BlinkDL/rwkv7-g1 @ 4b033f8f4c78f1322994cc85d939fb69b4e3155c | 3,055,444,605 | c43176881caf85fe22ad654ab02e7519260d560f3d20420ab590adb0c823860f | bf16; 1.528 B params, 24 layers, d=2048 |
| `hf/BlinkDL/rwkv7-g1/rwkv7-g1d-0.1b-20260129-ctx8192.pth` | same revision | 382,223,725 | e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f | bf16; 0.191 B params, 12 layers, d=768 |
| `tokenizer/rwkv_vocab_v20230424.txt` | copied from fla-hub/rwkv7-0.1B-g1a; identical to `src/RWKV-LM/RWKV-v7/` | 1,093,733 | e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89 | – |

**CLM specifics:**

- The checkpoint contains two projection heads, `state_head` and `action_head`, each with 9.44 M
  fp32 parameters, plus `logit_scale`=4.6132.
- Head config: `width` 1536, `depth` 3, `projection_dim` 512, gelu, layernorm, no residual.
- The heads run on top of a frozen Qwen3-8B encoder that uses last-token pooling over 4096-dim
  embeddings. Inputs are truncated at 2048 tokens by default.
- The heads only work with that encoder and pooling. `config.json` confirms
  `base_model: Qwen/Qwen3-8B`.

**Upstream sources:** shallow clones in `models/src/<name>`, each checked out at the exact commit
below.

| Name | Repository @ commit |
|---|---|
| CLM | github.com/Contrastive-LM/CLM @ bb42c6c5bf914fd449bed2f6ca65be80602cb1f7 |
| RWKV-LM | github.com/BlinkDL/RWKV-LM @ aeda8a06fc4803655473c7e7359b1d7166e2c604 (canonical) |
| RWKV-LM-fork | github.com/RWKV/RWKV-LM @ 846b08c1f192f93a72b1064c1637186f0e2c19af (stale fork, last updated 2025-03) |
| rwkv7-state-embedding | github.com/cgisky1980/rwkv7-state-embedding @ e51c24ec2a3491c94cec1e4aca503fe298488df7 |
| irpc | github.com/n0-computer/irpc @ 86e58a69db1d3f783566e4cecb181e4715c1b957 |
| flash-linear-attention | github.com/fla-org/flash-linear-attention @ 2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d |
| ChatRWKV | github.com/BlinkDL/ChatRWKV @ 2e2bb1cd390cefbedae0a89f4a343f6f754d6621 |
| Albatross | github.com/BlinkDL/Albatross @ 545dd1870ea6cf424d7f7d4da16b7f87491405db |

### What fits on linux-host-b: a UMA GPU, so VRAM *is* host RAM

linux-host-b's Radeon 8060S (`gfx1151`) reports ~100 GB of addressable GPU memory and the figure is honest,
but it is **host RAM**: the APU has no separate VRAM. Measured 2026-11-02 while trying to hold an
all-GDN model at issue #7's Longbook shape with random init:

| shape | weights bf16 | outcome |
|---|---|---|
| 16 layers, hidden 2048, 16/48 heads | 9.4 GB | runs; 32 agents ingest at 1336 tok/s, peak 10.4 GB |
| 64 layers, hidden 5120, 16/48 heads | ~52 GB (MLP ~0.5 GB/layer) | host OOM-killed the allocation |

So on this host model size is bounded by free RAM (~36 GB with `/dev/shm` and ZFS ARC resident), not by
a VRAM budget: a 27B bf16 checkpoint (54 GB) cannot load here even though `mem_get_info` says 100 GB.
The DGX Sparks' discrete 128 GB is the machine that fits it. Anything that measures "VRAM" on linux-host-b
should say "UMA host memory" instead.

## What fits (linux-host-a: 64 GiB VRAM, 62 GiB system RAM)

| Item | Memory |
|---|---|
| Qwen3-8B encoder, bf16 | 16.4 GB of weights (8.19 B params), plus modest activations at 2048 tokens |
| CLM heads, fp32 | 76 MB |
| RWKV-7 1.5B, bf16 | 3.1 GB |
| RWKV-7 0.1B, bf16 | 0.38 GB |
| **Everything above loaded at once** | **≈ 20 GB, leaving about 44 GiB of VRAM** |
| RWKV-7 recurrent state per sequence, fp32: layers × (d·64 + 2d) | about 13 MB (1.5B), about 2.4 MB (0.1B) |
| Full fine-tune of the 1.5B RWKV with AdamW (≈16 B/param) | ≈ 25 GB plus activations; fits |
| CLM head training | only the heads plus cached 4096-dim embeddings; Qwen3-8B stays frozen |

At these state sizes, thousands of agent states fit in memory.

## Known blockers and caveats

1. **Unreliable tailnet path.** DERP-relay periods bring multi-second round-trip times and packet
   loss. `scripts/remote.sh` retries and multiplexes connections. Run anything longer than a few
   minutes with `scripts/remote.sh job` and poll it with `job status`.
2. **Historical linux-host-a Nix cache issue (resolved by zero-Nix Mantle).** linux-host-a's legacy
   `nix.conf` listed the offline linux-host-0 cache; the repository now uses zero-Nix Mantle
   (`mantle.ncl` / `mantle.devshell.ncl`, which also exports `ROCPROFILER_REGISTER_ENABLED=0`), so
   no Nix substituter workaround is needed.
3. **The local `/tmp` is full.** Set `TMPDIR` under `$HOME` for local tools; `sort` and `nix`
   fail without it.
4. **vLLM on gfx1151 is untested.** Use transformers with last-token pooling for Qwen3-8B
   embeddings unless vLLM is proven to work.
5. **`.gitignore` anchoring.** `.gitignore` anchors `/models/` and `/runs/`, so source folders
   with those names deeper in the tree are still tracked.
6. **A system llama.cpp service on linux-host-a is in a restart loop and competes for the GPU and
   RAM.** Unit: `llamacpp-server-qwen38-flash-next-linux-host-a.service`. It belongs to the user's
   system config, so we do not stop, mask or modify it. Observed read-only on 2026-09-26 (EDT),
   without sudo:
   - **Command:**
     - `ExecStart`: `llama-server --model …/Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf
       --ctx-size 32768 --gpu-layers 999 --mmproj …-F16.gguf --flash-attn on --parallel 1
       --cache-type-k q8_0`, running as root.
     - `Restart=on-failure`, `RestartSec=10s`. `ExecStartPre` locks the GPU clocks.
   - **Failure cycle:**
     - Every attempt since the 16:47:22 boot has failed: first start 16:50:26, `NRestarts=23`
       by 18:01.
     - Each attempt runs for about 3m05–3m21, then fails with `cudaMalloc failed: out of
       memory` on a 408 MiB KV-cache buffer and "failed to create_context".
     - Per attempt: 4–49 GB host-memory peak and 63–142 GB read from disk.
   - **It fails on its own:** our jobs are not the cause.
     - A 5-s `rocm-smi` sample (job `gpu-watch`, 17:58–18:03) covered a full cycle.
     - From the 17:57:47 start to the 18:00:54 failure, no process of ours held GPU memory:
       VRAM stayed at the 0.32 GB baseline and the only GPU pid was llama-server.
     - At 18:00:33 the model upload filled VRAM to 68.70 of 68.72 GB. At 18:00:54 it failed
       and VRAM dropped back to 0.32 GB.
     - The same failure message also appears at 17:41, 17:44 and 17:48, when we had no GPU
       job running.
     - The weights plus a 32k context do not fit the 64 GiB carve-out.
   - **Effect on us:**
     - For about 20–40 s of every ~3m20 cycle, VRAM is full. Any allocation our job makes in
       that window fails. Example: at 17:51:10 the runtime-eval adapter hit `torch.OutOfMemoryError`
       while loading.
     - The service's host-memory peak (up to 49 GB) together with a Qwen3-8B + RWKV job
       (about 25 GB while loading) exceeds 62 GiB. [INFERENCE] This may explain the 16:47 reboot,
       which killed a Stage C job.
   - **Our mitigation:**
     - No idle model processes stay resident.
     - Stage D training runs without Qwen3-8B, using action vectors pre-encoded in one short
       job.
     - GPU steps are resumable and are retried from their checkpoints on OOM.
     - Jobs may reserve their measured peak VRAM at startup through the torch caching
       allocator, so mid-run growth never allocates inside the service's window.
   - **Status 2026-10-15** (read-only watch, 22:02–22:12 EDT, 5-s samples of amdgpu sysfs VRAM/GTT,
     MemAvailable and `systemctl show`; nothing stopped or changed). The cycle is unchanged and
     the service never serves as configured (ctx 32768, `--gpu-layers 999`, `--fit off`):
     - The `ExecCondition` check-models step (a python process reading 68–130 GB from disk) runs
       ≈2 min 45 s. llama-server is then active for ≈25 s.
     - Within 5 s of each start, VRAM rises from 200 MiB to 65,415 MiB of the 64 GiB carve-out.
       The start then fails with `cudaMalloc failed: out of memory` on a 408 MiB KV-cache buffer
       and exits 1. `RestartSec` is 10 s.
     - The cycle is ≈3 min 20 s: `NRestarts` went 524 → 527 in 10 min.
     - At 5-s resolution MemAvailable stayed steady at ≈54 GiB (53.8–54.7 GiB) and GTT was
       unchanged. systemd's 12.6–50 GB cgroup memory peaks are mostly page cache.
     - **Consequence:** real-model GPU runs on linux-host-a are unsafe while it cycles. A free-VRAM
       check passes in the gaps, but every ~200 s the service takes the whole GPU. Such runs need
       a user-authorized pause of the unit or a fix to its configuration.
7. **linux-host-a went offline on 2026-09-26 at about 21:15 EDT.**
   - **Observed:**
     - The last successful `scripts/remote.sh` call was at 21:15:22 EDT.
     - From 21:18 on, `tailscale ping` and ssh time out, and `tailscale status` shows the host
       "offline, last seen …".
     - Still unreachable at 22:13, 23:29, 00:27 and 11:30 EDT (the last two on 2026-09-27).
       On linux-host-b, `tailscale status --json` shows `LastSeen` 21:18:23 EDT, no WireGuard
       handshake and 0 bytes received. workstation-host's Tailscale also shows it offline,
       nothing received.
     - The cause, uptime and llama.cpp `NRestarts` after return are not known yet.
   - **The Thunderbolt fallback does not work** (read-only check from workstation-host, 00:30 EDT
     on 2026-09-27):
     - `br-tbt` has no carrier and no member ports, and no Thunderbolt peer is attached.
       `ping 10.10.10.2` goes out the default route and gets "Destination Net Unreachable".
     - workstation-host's journal, retained from 2026-09-25 05:21 EDT, has no Thunderbolt or
       `br-tbt` events, so the link was already down before the outage.
     - `REMOTE_JUMP=workstation-host REMOTE_HOST=10.10.10.2` is therefore not a path right now.
   - **The LAN fallback does not answer either** (read-only checks from workstation-host, 11:30–11:46
     EDT on 2026-09-27):
     - 192.168.1.239 does not answer ARP: `ping` gets "Destination Host Unreachable" from
       workstation-host itself, and the neighbour entry stays `INCOMPLETE`/`FAILED`.
     - ssh through the jump fails with "connect failed: No route to host". `scripts/remote.sh`
       with the fallback variables gave up after 5 attempts (exit 255), before syncing.
     - `linux-host-a.local` does not resolve over mDNS (`workstation-host.local` does). An
       `ssh-keyscan` of 192.168.1.1–254 finds no host with linux-host-a's pinned key.
     - One unidentified Framework host (MAC 9c:bf:0d:00:e4:c2, IPv6 link-local only, no IPv4
       address) accepts TCP on port 22 but closes before the SSH banner. Whether it is linux-host-a is
       unknown.
   - **No working network path:** neither Tailscale nor the LAN fallback reaches linux-host-a; it needs
     console or power access. Meanwhile the work moved to [bonsai](#bonsai) and then to the
     [DGX Sparks](#dgx-sparks).
   - **Ours at that moment** (started 20:19–20:20):
     - two adapter processes, each with Qwen3-8B + RWKV-1.5B + CLM (17 GiB of weights) and a
       26 GiB VRAM pool reservation;
     - two `swarm eval` processes (jobs `final-hybrid-learned`, `final-hybrid-rules`).
   - **The llama.cpp service** (item 6) was cycling throughout, with a host-memory peak of up
     to 49 GB per attempt.
   - [INFERENCE] Host memory exhaustion from both loads together is a plausible cause. This is
     unverified; the journal is unreachable.
   - **Our rule since then:**
     - at most ONE model process on linux-host-a at a time;
     - reserve only the job's footprint (the runtime scripts now default to 20 GiB);
     - start a job only with ≥ 20 GiB host RAM free.
   - **Status 2026-10-15** (user's read-only probe, 23:55 UTC): linux-host-a is back online on a
     direct Tailscale path, up about 26 h, GPU idle (0.2 of 64 GiB VRAM used), MemAvailable
     53 GiB. The llama.cpp service (item 6) is still restart-looping: `ActiveState=activating`,
     `SubState=condition`, `NRestarts=485` since boot. The 2026-09-26 ~21:15 EDT outputs
     (`runs/final/rt_hybrid_learned/{summary.md,summary.json,eval.*}`,
     `runs/final/demo_hybrid/adapter.log`) survive on its disk and have not been fetched; its
     `runs/jobs` records `final-hybrid-learned`, `final-hybrid-rules` and `stage-c-smoke` still
     say `running` with dead PIDs. The DGX Spark reruns remain the reported results
     (docs/RESULTS.md § Real models through the runtime).
8. **torch's rocprofiler registration corrupts long GPU processes on linux-host-b; Mantle turns it off.**
   `libtorch_cpu.so` (torch 2.14.0+rocm7.2) defines `rocprofiler_configure`. So every process
   registers kineto as a rocprofiler-sdk tool when HIP starts: API wrappers on every HIP call and a
   worker thread pool, profiling or not.
   - **Symptoms** (gfx1151, HIP 7.2.53211, Linux 6.18.59; 2026-11-06, latent-transfer probe). Most
     probe processes died within their first one or two episodes, at varying sites:
     - segfaults in HIP's allocation table (`amd::MemObjMap::FindMemObj`, under `hipMemcpyAsync` or
       `hipPointerGetAttribute`);
     - heap corruption in torch's argument parser (`unknown parameter type`, then glibc
       `free(): invalid size`);
     - a segfault in the garbage collector's tensor traversal;
     - one 46-minute stall.
   - **No kernel trace.** The kernel logged no GPU page fault. The rocprofiler-sdk wrappers were in
     every crashing HIP call path.
   - **Measured.** Four concurrent processes ran the same four probe episodes. Both with
     `ROCPROFILER_REGISTER_ENABLED=0` finished every episode. Both without it died before their
     first episode, with SIGSEGV and SIGABRT.
   - **Numbers are unchanged.** Rows with and without the setting are identical, and so are the rows
     of two processes with it.
   - **Fix.** `mantle.devshell.ncl` sets `ROCPROFILER_REGISTER_ENABLED=0`. Outside `mantle shell`, export it before
     Python starts. The cost is that rocprofiler tools and torch's GPU profiler cannot attach.

## Disk on linux-host-b: the pool slop, hit twice on 2026-11-01

`zroot` is 952 G, so ZFS keeps a slop of `pool/32` ≈ **29.75 G**. When free falls below it, every
unprivileged write on `/home` fails with `EACCES`/`ENOSPC` while `avail` still looks plausible:
`git index.lock`, `rm`, `touch`, and the gate's `last-linux-host-b.json.tmp` all die. Deleting caches in
`/home` frees nothing if they are snapshot-pinned (that needs `sudo zfs destroy`, the user's call).

Both hits were **Harbor screens**, which build one image per task: a 66-task screen consumed ~5.5 G
and died mid-job, and the edited commit survived but the gate could not write its own state.

Recovery without sudo, measured: `docker image prune -af` reclaims 0 B while named volumes hold the
space; `docker volume rm` on 0-link volumes (`dev-hell-*` Harbor caches: 26.78 G + 5.54 G + 0.1 G)
plus `docker builder prune -af` (2.26 G) freed ~7 G. Check `zpool list -o free zroot` **before** a
screen and prune between batches - the batched screen runner in this session's notes set did that.
