{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:

let
  aarch64 = pkgs.stdenv.hostPlatform.isAarch64;
in
{
  # https://devenv.sh/basics/
  env.GREET = "devenv";

  # https://devenv.sh/packages/
  packages = [
    pkgs.git
    pkgs.mold
    pkgs.sccache
    pkgs.bubblewrap
  ];

  # Rust build optimizations (sccache compiler caching and mold fast linking).
  env.RUSTC_WRAPPER = "${pkgs.sccache}/bin/sccache";
  env.CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS = "-C link-arg=-fuse-ld=mold";
  env.CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS = "-C link-arg=-fuse-ld=mold";

  env.LD_LIBRARY_PATH = lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
    pkgs.zstd
    pkgs.xz
    pkgs.bzip2
    pkgs.elfutils
    pkgs.libdrm
    pkgs.numactl
  ];

  # https://devenv.sh/languages/
  languages.rust = {
    enable = true;
    # Latest stable from rust-overlay, pinned by devenv.lock (iroh 1.2 / irpc 0.17 need >= 1.91).
    channel = "stable";
  };

  # https://devenv.sh/processes/
  # processes.dev.exec = "${lib.getExe pkgs.watchexec} -n -- ls -la";

  # https://devenv.sh/services/
  # services.postgres.enable = true;

  # https://devenv.sh/scripts/
  scripts.hello.exec = ''
    echo hello from $GREET
  '';
  scripts.xtask.exec = ''
    cargo xtask "$@"
  '';
  scripts.rsi-check.exec = ''
    cargo xtask check "$@"
  '';
  scripts.rsi-ratchet.exec = ''
    cargo xtask ratchet "$@"
  '';
  scripts.rsi-parity.exec = ''
    cargo xtask parity "$@"
  '';
  scripts.rsi-cuda-bench.exec = ''
    cargo xtask cuda-bench "$@"
  '';

  # https://devenv.sh/basics/
  enterShell = ''
    hello         # Run scripts directly
    git --version # Use packages
  ''
  # aarch64 CUDA (DGX Spark): the Nix python's loader never searches the distro library dirs, so
  # torch's dlopen("libcuda.so.1") fails. Expose ONLY the NVIDIA driver libraries (libcuda*,
  # libnvidia-*) through a directory of symlinks in $DEVENV_STATE, appended to LD_LIBRARY_PATH, and
  # point Triton at it. Adding all of /usr/lib/aarch64-linux-gnu instead would mix the distro's
  # glibc/libstdc++ into the Nix process. Driver dir: /run/opengl-driver/lib (NixOS) or
  # /usr/lib/aarch64-linux-gnu (DGX OS / Ubuntu). x86_64 shells are unchanged.
  + lib.optionalString aarch64 ''
    for nv_dir in /run/opengl-driver/lib /usr/lib/aarch64-linux-gnu; do
      if [ -e "$nv_dir/libcuda.so.1" ]; then
        nv_links="$DEVENV_STATE/nvidia-driver-libs"
        mkdir -p "$nv_links"
        find "$nv_links" -maxdepth 1 -type l -delete
        for nv_lib in "$nv_dir"/libcuda.so* "$nv_dir"/libnvidia-*.so*; do
          [ -e "$nv_lib" ] && ln -sf "$nv_lib" "$nv_links/"
        done
        export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$nv_links"
        break
      fi
    done
  '';

  # https://devenv.sh/tasks/
  # tasks = {
  #   "myproj:setup".exec = "mytool build";
  #   "devenv:enterShell".after = [ "myproj:setup" ];
  # };

  # https://devenv.sh/tests/
  enterTest = ''
    echo "Running tests"
    git --version | grep --color=auto "${pkgs.git.version}"
  '';

  # https://devenv.sh/git-hooks/
  # git-hooks.hooks.shellcheck.enable = true;

  # See full reference at https://devenv.sh/reference/options/
}
