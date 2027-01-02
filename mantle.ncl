# Canonical unified Mantle repository manifest (`mantle.repo.v1`) for OnixResearch/rsi-lab (`rwkv-clm`).
#
# Replaces legacy `flake.nix` and `devenv.nix` with a self-contained, zero-Nix, typechecked
# Nickel source of truth aligned with upstream `OnixResearch/mantle/lib/repo_manifest.ncl`
# (`schema = "mantle.repo.v1"`), populating all upstream core fields (`repo`, `devShell`,
# `packages`, `checks`, `ratchets.{max_nix_files, max_allow_suppressions,
# max_remove_dir_all_sites, min_verus_proofs, max_devshell_wall_ms}`, `workflows`) while
# preserving `rsi-lab`-specific extensions (`devShell.{supported_systems, rust_toolchain,
# runtime_libs, env, aarch64_cuda_policy, scripts, shell_hook}`, `packages.*.supported_arches`,
# `ratchets.{max_py_files, max_py_loc, max_agents_md_bytes}`) until upstream `repo_manifest.ncl`
# opens its record contracts (`..`) for repo extensions.
#
# Unifies:
# - `devShell` (directly importing `mantle.devshell.ncl`)
# - `packages` (all 11 workspace binaries across 8 crates: `xtask`, `rsi-tools`,
#   `rsi-noble-m2-rlvr`, `rsi-runner`, `rsi-sim`, `swarm-server`, `swarm-cli`, `rsi-noble-ca`,
#   `swarm-cuda-bench`, `swarm-cuda-batch-bench`, `swarm-cuda-ckpt-parity`)
# - `checks` (`zero-nix`, `python-ratchet`, `rust-tests`, `noble-gate-smoke`, `lattice-pre-commit`, `agents-md-size-cap`)
# - `ratchets` (`max_nix_files = 0`, `max_py_files = 264`, `max_py_loc = 192192`, `max_agents_md_bytes = 22000`)
# - `workflows` (key Lattice Nickel DAGs governing pre-commit and 3-Spark RSI campaigns)
#
# Validate:
#   mantle eval mantle.ncl
#   nickel typecheck mantle.ncl

let NonEmptyString =
  std.contract.from_validator (fun value =>
    if std.is_string value && std.string.length value > 0 then
      'Ok
    else
      'Error { message = "expected a non-empty string, got: %{std.serialize 'Json value}" }
  )
in

let SafeIdent =
  std.contract.from_validator (fun value =>
    if std.is_string value
      && std.string.length value > 0
      && std.string.length value <= 128
      && std.string.is_match "^[A-Za-z0-9][A-Za-z0-9_.-]*$" value
      && !(std.string.contains ".." value)
    then
      'Ok
    else
      'Error { message = "invalid identifier, got: %{std.serialize 'Json value}" }
  )
in

let RepoSlug =
  std.contract.from_validator (fun value =>
    if std.is_string value
      && std.string.is_match "^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$" value
      && !(std.string.contains ".." value)
    then
      'Ok
    else
      'Error { message = "expected an 'owner/repo' slug without '..', got: %{std.serialize 'Json value}" }
  )
in

let RelNickelPath =
  std.contract.from_validator (fun value =>
    if std.is_string value
      && std.string.is_match "^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*\\.ncl$" value
      && !(std.string.contains ".." value)
    then
      'Ok
    else
      'Error { message = "expected a relative '.ncl' path without '..', got: %{std.serialize 'Json value}" }
  )
in

let StorePrefix =
  std.contract.from_validator (fun value =>
    if std.is_string value
      && std.string.is_match "^/[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)*$" value
      && !(std.string.contains ".." value)
    then
      'Ok
    else
      'Error { message = "expected an absolute store prefix without '..', got: %{std.serialize 'Json value}" }
  )
in

let RustEdition =
  std.contract.from_validator (fun value =>
    if value == "2015" || value == "2018" || value == "2021" || value == "2024" then
      'Ok
    else
      'Error { message = "expected Rust edition '2015', '2018', '2021', or '2024', got: %{std.serialize 'Json value}" }
  )
in

let TargetArch =
  std.contract.from_validator (fun value =>
    if value == "x86_64-linux"
      || value == "aarch64-linux"
      || value == "x86_64-darwin"
      || value == "aarch64-darwin"
    then
      'Ok
    else
      'Error { message = "expected canonical target arch, got: %{std.serialize 'Json value}" }
  )
in

let NonNegInt =
  std.contract.from_validator (fun value =>
    if std.is_number value && std.number.is_integer value && value >= 0 then
      'Ok
    else
      'Error { message = "expected a non-negative integer, got: %{std.serialize 'Json value}" }
  )
in

let PositiveInt =
  std.contract.from_validator (fun value =>
    if std.is_number value && std.number.is_integer value && value > 0 then
      'Ok
    else
      'Error { message = "expected a positive integer (> 0), got: %{std.serialize 'Json value}" }
  )
in

let ZeroNixCap =
  std.contract.from_validator (fun value =>
    if std.is_number value && value == 0 then
      'Ok
    else
      'Error { message = "nix_invocations_cap must equal 0 for zero-Nix repository checks, got: %{std.serialize 'Json value}" }
  )
in

let isForbiddenNixCli = fun token =>
  let parts = std.string.split "/" token in
  let base = std.array.last parts in
  base == "nix"
    || base == "nix-build"
    || base == "nix-shell"
    || base == "nix-store"
    || base == "nix-instantiate"
    || base == "nix-develop"
    || base == "nix-env"
    || std.string.is_match
      "(^|[\\s;|&()`$'\"=<>/])(nix|nix-build|nix-shell|nix-store|nix-instantiate|nix-develop|nix-env)($|[\\s;|&()`$'\"=<>])"
      token
in

let ZeroNixCommand =
  std.contract.from_validator (fun value =>
    if !(std.is_array value) || std.array.length value == 0 then
      'Error { message = "check command must be a non-empty Array String" }
    else if !(std.array.all (fun arg => std.is_string arg && std.string.length arg > 0) value) then
      'Error { message = "every element of check command must be a non-empty String" }
    else if std.array.any isForbiddenNixCli value then
      'Error { message = "zero-Nix check command cannot reference legacy Nix CLI executables in argv" }
    else
      'Ok
  )
in

let ToolSpec = {
  bin | NonEmptyString,
  description | NonEmptyString,
  store_name_prefixes | Array NonEmptyString,
  exclude_patterns | Array NonEmptyString | default = [".drv", "-musl-", "-doc", "-man", "-nls", "-dev"],
  version_args | Array NonEmptyString | default = ["--version"],
}
in

let PkgConfigSpec = {
  package | NonEmptyString,
  pc_file | NonEmptyString,
  description | NonEmptyString,
  store_name_prefixes | Array NonEmptyString,
  required_suffix | String | default = "",
  exclude_patterns | Array NonEmptyString | default = [".drv", "-musl-"],
  subdir | NonEmptyString | default = "lib/pkgconfig",
}
in

let RuntimeLibSpec = {
  soname | NonEmptyString,
  description | NonEmptyString,
  store_name_prefixes | Array NonEmptyString,
  exclude_patterns | Array NonEmptyString | default = [".drv", "-musl-", "-doc", "-man", "-nls", "-dev"],
  subdir | NonEmptyString | default = "lib",
}
in

let ScriptSpec = {
  description | NonEmptyString,
  command | Array NonEmptyString,
}
in

let EnvPolicy = {
  RUSTC_WRAPPER | String | default = "",
  RUSTC_WRAPPER_OPT_IN | String | default = "mantle rust-cache cargo-accel",
  CARGO_INCREMENTAL | std.contract.Equal "0" | default = "0",
  TMPDIR | NonEmptyString | default = "/tmp",
  OPENSSL_PKG_CONFIG_AUTO | Bool | default = true,
}
in

let LinkerPolicy = {
  linker | NonEmptyString | default = "clang",
  mold_flag | NonEmptyString | default = "-fuse-ld=mold",
}
in

let DevShellSpec = {
  schema | std.contract.Equal "mantle.devshell.v1" | default = "mantle.devshell.v1",
  repo | RepoSlug | optional,
  nix_invocations_allowed | std.contract.Equal 0 | default = 0,
  supported_systems | Array TargetArch | default = ["x86_64-linux", "aarch64-linux"],
  store_roots | Array StorePrefix | default = ["/mantle/store"],
  rust_toolchain | {
    version | NonEmptyString,
    edition | NonEmptyString,
    channel | NonEmptyString,
  } | optional,
  required_tools | { _ : ToolSpec },
  optional_tools | { _ : ToolSpec } | default = {},
  pkgconfig_deps | { _ : PkgConfigSpec } | default = {},
  runtime_libs | { _ : RuntimeLibSpec } | default = {},
  env | { _ : String } | default = {},
  env_policy | EnvPolicy | default = {},
  linker_policy | LinkerPolicy | default = {},
  aarch64_cuda_policy | {
    driver_search_dirs | Array NonEmptyString,
    lib_globs | Array NonEmptyString,
    state_subdir | NonEmptyString,
    isolate_driver_symlinks | Bool,
  } | optional,
  scripts | { _ : ScriptSpec } | default = {},
  shell_hook | NonEmptyString | optional,
}
in

let RepoIdentity = {
  org | SafeIdent,
  name | SafeIdent,
  edition | RustEdition | default = "2024",
}
in

let PackageSpec = {
  bin | SafeIdent,
  crate | SafeIdent,
  arch | TargetArch | default = "x86_64-linux",
  supported_arches | Array TargetArch | default = ["x86_64-linux", "aarch64-linux"],
  store_prefix | StorePrefix | default = "/mantle/store",
  hermetic_sandbox | Bool | default = true,
}
in

let CheckSpec = {
  command | ZeroNixCommand,
  timeout_secs | PositiveInt,
  nix_invocations_cap | ZeroNixCap | default = 0,
  description | NonEmptyString | optional,
}
in

let RatchetSpec = {
  # Upstream `OnixResearch/mantle/lib/repo_manifest.ncl` core fields:
  max_nix_files | NonNegInt,
  max_allow_suppressions | NonNegInt,
  max_remove_dir_all_sites | NonNegInt,
  min_verus_proofs | NonNegInt,
  max_devshell_wall_ms | PositiveInt | default = 1000,
  # `rsi-lab` repository ratchet extensions:
  max_py_files | NonNegInt,
  max_py_loc | NonNegInt,
  max_agents_md_bytes | PositiveInt,
}
in

let WorkflowRef = {
  name | SafeIdent,
  repo | RepoSlug,
  path | RelNickelPath,
}
in

let MantleRepoManifest = {
  schema | std.contract.Equal "mantle.repo.v1",
  repo | RepoIdentity,
  devShell | DevShellSpec,
  packages | { _ : PackageSpec } | default = {},
  checks | { _ : CheckSpec } | default = {},
  ratchets | RatchetSpec,
  workflows | Array WorkflowRef | default = [],
}
in

let devshell = import "mantle.devshell.ncl" in

{
  schema = "mantle.repo.v1",

  repo = {
    org = "OnixResearch",
    name = "rsi-lab",
    edition = "2024",
  },

  devShell = devshell,

  packages = {
    xtask = {
      bin = "xtask",
      crate = "xtask",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    rsi-tools = {
      bin = "rsi-tools",
      crate = "rsi-tools",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    rsi-noble-m2-rlvr = {
      bin = "rsi-noble-m2-rlvr",
      crate = "rsi-tools",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    rsi-runner = {
      bin = "rsi-run",
      crate = "rsi-runner",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    rsi-sim = {
      bin = "rsi-sim",
      crate = "rsi-sim",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    swarm-server = {
      bin = "swarm-server",
      crate = "swarm-server",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    swarm-cli = {
      bin = "swarm",
      crate = "swarm-cli",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    rsi-noble-ca = {
      bin = "rsi-noble-ca",
      crate = "rsi-noble-core",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    swarm-cuda-bench = {
      bin = "swarm-cuda-bench",
      crate = "swarm-cuda",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    swarm-cuda-batch-bench = {
      bin = "swarm-cuda-batch-bench",
      crate = "swarm-cuda",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
    swarm-cuda-ckpt-parity = {
      bin = "swarm-cuda-ckpt-parity",
      crate = "swarm-cuda",
      arch = "x86_64-linux",
      supported_arches = ["x86_64-linux", "aarch64-linux"],
      store_prefix = "/mantle/store",
      hermetic_sandbox = true,
    },
  },

  checks = {
    zero-nix = {
      command = ["cargo", "xtask", "mantle-check"],
      timeout_secs = 60,
      nix_invocations_cap = 0,
      description = "Zero-Nix repository hygiene and canonical staged-index Mantle manifest evaluation gate",
    },
    python-ratchet = {
      command = ["cargo", "xtask", "python-ratchet"],
      timeout_secs = 60,
      nix_invocations_cap = 0,
      description = "No-New-Python monotonic file-count (<= 264) and LOC (<= 192192) ratchet gate",
    },
    rust-tests = {
      command = ["cargo", "test", "--workspace"],
      timeout_secs = 600,
      nix_invocations_cap = 0,
      description = "Full pure-Rust workspace unit, parity, governance, and Noble core test suite",
    },
    noble-gate-smoke = {
      command = ["cargo", "run", "--release", "-p", "rsi-tools", "--bin", "rsi-tools", "--", "noble-gate", "smoke"],
      timeout_secs = 180,
      nix_invocations_cap = 0,
      description = "Live Noble v3 .nssa/.nsrc formal verification and playground smoke gate",
    },
    lattice-pre-commit = {
      command = ["lattice", "pre-commit"],
      timeout_secs = 180,
      nix_invocations_cap = 0,
      description = "Lattice shift-left pre-commit DAG validation and hygiene gate (workflows/pre-commit.ncl)",
    },
    agents-md-size-cap = {
      command = [
        "sh",
        "-eu",
        "-c",
        "bytes=$(wc -c < AGENTS.md); test \"$bytes\" -le 22000",
      ],
      timeout_secs = 30,
      nix_invocations_cap = 0,
      description = "AGENTS.md <= 22,000-byte size ratchet below Antigravity's 24 KB truncation cliff",
    },
  },

  ratchets = {
    max_nix_files = 0,
    # Exact tracked `*.rs` counts: 385 `#!?[allow(` sites (363 `#[allow(` + 22 `#![allow(`, all in `crates/`),
    # 236 `remove_dir_all` sites across all tracked `*.rs` (235 in `crates/`, 1 in `tools/coord-opt/tests/coord.rs`).
    max_allow_suppressions = 385,
    max_remove_dir_all_sites = 236,
    min_verus_proofs = 0,
    max_devshell_wall_ms = 1000,
    max_py_files = 264,
    max_py_loc = 192192,
    max_agents_md_bytes = 22000,
  },

  workflows = [
    {
      name = "pre-commit",
      repo = "OnixResearch/rsi-lab",
      path = "workflows/pre-commit.ncl",
    },
    {
      name = "neon-bootstrap-nemotron-3spark",
      repo = "OnixResearch/rsi-lab",
      path = "workflows/neon_bootstrap_nemotron_3spark.ncl",
    },
    {
      name = "neon-bootstrap-dev-hold-preflight",
      repo = "OnixResearch/rsi-lab",
      path = "workflows/neon_bootstrap_dev_hold_preflight.ncl",
    },
  ],
} | MantleRepoManifest
