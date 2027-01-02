# Declarative zero-Nix developer shell (`mantle.devshell.v1`) for OnixResearch/rsi-lab (rwkv-clm).
#
# Supports both `x86_64-linux` workstations and `aarch64-linux` DGX Spark (GB10) hosts
# with zero Nix CLI invocations and zero hardcoded host-local store paths.
#
# Validate:
#   mantle eval mantle.devshell.ncl
#   nickel typecheck mantle.devshell.ncl
let NonEmptyString =
  std.contract.from_predicate (fun s => std.is_string s && std.string.length s > 0)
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

let DevShell = {
  schema | std.contract.Equal "mantle.devshell.v1",
  repo | NonEmptyString,
  nix_invocations_allowed | std.contract.Equal 0,
  supported_systems | Array TargetArch,
  store_roots | Array NonEmptyString,
  rust_toolchain | {
    version | NonEmptyString,
    edition | NonEmptyString,
    channel | NonEmptyString,
  },
  required_tools | { _ : ToolSpec },
  optional_tools | { _ : ToolSpec },
  pkgconfig_deps | { _ : PkgConfigSpec },
  runtime_libs | { _ : RuntimeLibSpec },
  env | { _ : String },
  env_policy | {
    RUSTC_WRAPPER | String,
    RUSTC_WRAPPER_OPT_IN | NonEmptyString,
    CARGO_INCREMENTAL | std.contract.Equal "0",
    TMPDIR | NonEmptyString,
    OPENSSL_PKG_CONFIG_AUTO | Bool,
  },
  linker_policy | {
    linker | NonEmptyString,
    mold_flag | NonEmptyString,
  },
  aarch64_cuda_policy | {
    driver_search_dirs | Array NonEmptyString,
    lib_globs | Array NonEmptyString,
    state_subdir | NonEmptyString,
    isolate_driver_symlinks | Bool,
  },
  scripts | { _ : ScriptSpec },
  shell_hook | NonEmptyString,
}
in

{
  schema = "mantle.devshell.v1",
  repo = "OnixResearch/rsi-lab",
  nix_invocations_allowed = 0,
  supported_systems = [
    "x86_64-linux",
    "aarch64-linux",
  ],
  store_roots = [
    "/mantle/store",
  ],
  rust_toolchain = {
    version = "1.97.1",
    edition = "2024",
    channel = "stable",
  },
  required_tools = {
    rustc = {
      bin = "rustc",
      description = "Rust 1.97.1 compiler for rsi-lab workspace crates (edition 2024)",
      store_name_prefixes = ["rust-default-", "rustc-"],
    },
    cargo = {
      bin = "cargo",
      description = "Cargo workspace build, test, and xtask driver",
      store_name_prefixes = ["rust-default-", "cargo-"],
    },
    git = {
      bin = "git",
      description = "Git CLI for repository custody, ratchets, and workspace hooks",
      store_name_prefixes = ["git-2.", "git-"],
    },
    clang = {
      bin = "clang",
      description = "Clang C/C++ compiler and linker driver",
      store_name_prefixes = ["clang-wrapper-", "clang-"],
    },
    mold = {
      bin = "mold",
      description = "Fast ELF linker wired via -C link-arg=-fuse-ld=mold on x86_64 and aarch64",
      store_name_prefixes = ["mold-unwrapped-wrapper-", "mold-"],
    },
    pkg-config = {
      bin = "pkg-config",
      description = "Native library metadata discovery for system crates",
      store_name_prefixes = ["pkg-config-wrapper-", "pkg-config-"],
    },
    ar = {
      bin = "ar",
      description = "Static archive tool for Rust/C native dependencies",
      store_name_prefixes = ["binutils-wrapper-", "llvm-binutils-wrapper-", "binutils-"],
    },
    bwrap = {
      bin = "bwrap",
      description = "Bubblewrap sandboxing helper for isolated RSI evaluation and builds",
      store_name_prefixes = ["bubblewrap-"],
    },
    b3sum = {
      bin = "b3sum",
      description = "BLAKE3 content-addressed digest utility for manifests and custody proofs",
      store_name_prefixes = ["b3sum-"],
    },
    nickel = {
      bin = "nickel",
      description = "Nickel configuration evaluator and contract typechecker",
      store_name_prefixes = ["nickel-1.", "nickel-lang-1."],
    },
    mantle = {
      bin = "mantle",
      description = "Zero-Nix content-addressed store, DAG builder, and Nickel evaluator",
      store_name_prefixes = ["mantle-"],
    },
    nu = {
      bin = "nu",
      description = "Nushell interpreter for structured zero-Bash checks and tooling",
      store_name_prefixes = ["nushell-"],
    },
    lattice = {
      bin = "lattice",
      description = "Typed Lattice Nickel DAG workflow orchestrator for multi-Spark RSI pipelines",
      store_name_prefixes = ["lattice-"],
    },
  },
  optional_tools = {
    sccache = {
      bin = "sccache",
      description = "Optional compiler cache (Mantle rust-cache is preferred for zero-Nix builds)",
      store_name_prefixes = ["sccache-"],
    },
    rustfmt = {
      bin = "rustfmt",
      description = "Rust 2024 source formatter enforced by xtask check and pre-commit",
      store_name_prefixes = ["rust-default-", "rustfmt-"],
    },
    noble = {
      bin = "noble",
      description = "Noble v3 formal verification and .nssa/.nsrc kernel compiler CLI",
      store_name_prefixes = ["noble-", "noble-fleet-tcb-"],
    },
    vein = {
      bin = "vein",
      description = "Vein architectural seam and dependency-boundary auditor",
      store_name_prefixes = ["vein-"],
    },
    cairn = {
      bin = "cairn",
      description = "Cairn change-policy, claim-unit, and traceability CLI",
      store_name_prefixes = ["cairn-"],
    },
    cargo-octet = {
      bin = "cargo-octet",
      description = "Octet Tiger Style lint and safety-invariant verifier",
      store_name_prefixes = ["cargo-octet-"],
    },
  },
  pkgconfig_deps = {
    openssl-dev = {
      package = "openssl",
      pc_file = "openssl.pc",
      description = "OpenSSL development headers and pkg-config metadata for native TLS/iroh crates",
      store_name_prefixes = ["openssl-3.", "openssl-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    zlib-dev = {
      package = "zlib",
      pc_file = "zlib.pc",
      description = "zlib compression development headers and pkg-config metadata",
      store_name_prefixes = ["zlib-1.", "zlib-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    zstd-dev = {
      package = "libzstd",
      pc_file = "libzstd.pc",
      description = "Zstandard compression development headers and pkg-config metadata",
      store_name_prefixes = ["zstd-1.", "zstd-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    xz-dev = {
      package = "liblzma",
      pc_file = "liblzma.pc",
      description = "XZ/LZMA development headers and pkg-config metadata",
      store_name_prefixes = ["xz-5.", "xz-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    bzip2-dev = {
      package = "bzip2",
      pc_file = "bzip2.pc",
      description = "bzip2 development headers and pkg-config metadata",
      store_name_prefixes = ["bzip2-1.", "bzip2-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    elfutils-dev = {
      package = "libelf",
      pc_file = "libelf.pc",
      description = "elfutils libelf headers for ELF64 binary inspection and lowering",
      store_name_prefixes = ["elfutils-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    libdrm-dev = {
      package = "libdrm",
      pc_file = "libdrm.pc",
      description = "Direct Rendering Manager headers for GPU telemetry and device discovery",
      store_name_prefixes = ["libdrm-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
    numactl-dev = {
      package = "numa",
      pc_file = "numa.pc",
      description = "NUMA topology headers for multi-socket and GB10 unified-memory hosts",
      store_name_prefixes = ["numactl-"],
      required_suffix = "-dev",
      subdir = "lib/pkgconfig",
    },
  },
  runtime_libs = {
    libstdcxx = {
      soname = "libstdc++.so.6",
      description = "C++ standard runtime shared library (replaces stdenv.cc.cc.lib)",
      store_name_prefixes = ["gcc-", "libstdc++-"],
    },
    zlib = {
      soname = "libz.so.1",
      description = "zlib runtime shared library",
      store_name_prefixes = ["zlib-1.", "zlib-"],
    },
    zstd = {
      soname = "libzstd.so.1",
      description = "Zstandard runtime shared library",
      store_name_prefixes = ["zstd-1.", "zstd-"],
    },
    xz = {
      soname = "liblzma.so.5",
      description = "XZ/LZMA runtime shared library",
      store_name_prefixes = ["xz-5.", "xz-"],
    },
    bzip2 = {
      soname = "libbz2.so.1",
      description = "bzip2 runtime shared library",
      store_name_prefixes = ["bzip2-1.", "bzip2-"],
    },
    elfutils = {
      soname = "libelf.so.1",
      description = "elfutils runtime shared library",
      store_name_prefixes = ["elfutils-"],
    },
    libdrm = {
      soname = "libdrm.so.2",
      description = "libdrm runtime shared library",
      store_name_prefixes = ["libdrm-"],
    },
    numactl = {
      soname = "libnuma.so.1",
      description = "numactl runtime shared library",
      store_name_prefixes = ["numactl-"],
    },
  },
  env = {
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS = "-C link-arg=-fuse-ld=mold",
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS = "-C link-arg=-fuse-ld=mold",
    MANTLE_COMPAT_MODE = "strict",
    MANTLE_DEVSHELL_SCHEMA = "mantle.devshell.v1",
    ROCPROFILER_REGISTER_ENABLED = "0",
    RUST_TOOLCHAIN_VERSION = "1.97.1",
  },
  env_policy = {
    RUSTC_WRAPPER = "",
    RUSTC_WRAPPER_OPT_IN = "mantle rust-cache cargo-accel",
    CARGO_INCREMENTAL = "0",
    TMPDIR = "/tmp",
    OPENSSL_PKG_CONFIG_AUTO = true,
  },
  linker_policy = {
    linker = "clang",
    mold_flag = "-fuse-ld=mold",
  },
  aarch64_cuda_policy = {
    driver_search_dirs = [
      "/run/opengl-driver/lib",
      "/usr/lib/aarch64-linux-gnu",
    ],
    lib_globs = [
      "libcuda.so*",
      "libnvidia-*.so*",
    ],
    state_subdir = "mantle/rsi-lab/nvidia-driver-libs",
    isolate_driver_symlinks = true,
  },
  scripts = {
    xtask = {
      description = "Run workspace automation tasks via cargo xtask",
      command = ["cargo", "xtask"],
    },
    rsi-check = {
      description = "Run cargo fmt, clippy -D warnings, and workspace test suite",
      command = ["cargo", "xtask", "check"],
    },
    rsi-ratchet = {
      description = "Run pure-Rust custody, bundle, and docs ratchet check",
      command = ["cargo", "xtask", "ratchet"],
    },
    rsi-parity = {
      description = "Build rsi-tools and rsi-runner release binaries and run golden parity tests",
      command = ["cargo", "xtask", "parity"],
    },
    rsi-cuda-bench = {
      description = "Build and run swarm-cuda-bench with detected CUDA driver paths",
      command = ["cargo", "xtask", "cuda-bench"],
    },
    rsi-ckpt-parity = {
      description = "Build and run swarm-cuda-ckpt-parity",
      command = ["cargo", "xtask", "ckpt-parity"],
    },
    rsi-tools = {
      description = "Run pure-Rust rsi-tools CLI (custody, QP compiler, Noble gate, stats)",
      command = ["cargo", "run", "--release", "-p", "rsi-tools", "--bin", "rsi-tools", "--"],
    },
    rsi-runner = {
      description = "Run pure-Rust rsi-run execution and fleet orchestration CLI",
      command = ["cargo", "run", "--release", "-p", "rsi-runner", "--bin", "rsi-run", "--"],
    },
    swarm-server = {
      description = "Run swarm-server inference/training worker binary",
      command = ["cargo", "run", "--release", "-p", "swarm-server", "--"],
    },
    swarm-cli = {
      description = "Run swarm CLI client",
      command = ["cargo", "run", "--release", "-p", "swarm-cli", "--bin", "swarm", "--"],
    },
    rsi-noble-ca = {
      description = "Run Noble v3 content-addressed kernel certification and paired-gate CLI",
      command = ["cargo", "run", "--release", "-p", "rsi-noble-core", "--bin", "rsi-noble-ca", "--"],
    },
  },
  shell_hook = m%"
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=mold"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=mold"
    export CARGO_INCREMENTAL="0"
    export MANTLE_COMPAT_MODE="strict"
    export ROCPROFILER_REGISTER_ENABLED="0"

    # Expose NVIDIA driver libs cleanly on aarch64 DGX Spark without leaking distro glibc/libstdc++.
    if [ "$(uname -m)" = "aarch64" ]; then
      for _nv_dir in /run/opengl-driver/lib /usr/lib/aarch64-linux-gnu; do
        if [ -e "${_nv_dir}/libcuda.so.1" ]; then
          _nv_links="${XDG_STATE_HOME:-${HOME}/.local/state}/mantle/rsi-lab/nvidia-driver-libs"
          mkdir -p "${_nv_links}"
          find "${_nv_links}" -maxdepth 1 -type l -delete
          for _nv_lib in "${_nv_dir}"/libcuda.so* "${_nv_dir}"/libnvidia-*.so*; do
            [ -e "${_nv_lib}" ] && ln -sf "${_nv_lib}" "${_nv_links}/"
          done
          export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${_nv_links}"
          break
        fi
      done
      unset _nv_dir _nv_links _nv_lib
    elif [ -d /run/opengl-driver/lib ]; then
      export LD_LIBRARY_PATH="/run/opengl-driver/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  "%,
} | DevShell
