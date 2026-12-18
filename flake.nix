{
  description = "rwkv-clm Rust and Nix development automation with cargo xtask";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs supportedSystems (system: f system nixpkgs.legacyPackages.${system});
    in {
      apps = forAllSystems (system: pkgs:
        let
          libPath = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
            pkgs.zstd
            pkgs.xz
            pkgs.bzip2
            pkgs.elfutils
            pkgs.libdrm
            pkgs.numactl
          ];

          # Common wrapper environment setup script
          mkAppScript = name: cmd: pkgs.writeShellScriptBin name ''
            set -euo pipefail

            # Discover repository root
            if git rev-parse --show-toplevel >/dev/null 2>&1; then
              REPO_ROOT="$(git rev-parse --show-toplevel)"
            else
              REPO_ROOT="$PWD"
            fi
            cd "$REPO_ROOT"

            # Wire mold and sccache
            export RUSTC_WRAPPER="${pkgs.sccache}/bin/sccache"
            export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=mold"
            export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=mold"
            export PATH="${pkgs.mold}/bin:${pkgs.sccache}/bin:$PATH"

            # Wire LD_LIBRARY_PATH
            if [ -n "''${LD_LIBRARY_PATH:-}" ]; then
              export LD_LIBRARY_PATH="${libPath}:$LD_LIBRARY_PATH"
            else
              export LD_LIBRARY_PATH="${libPath}"
            fi
            if [ -d /run/opengl-driver/lib ]; then
              export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"
            fi

            ${cmd}
          '';

          mkApp = name: script: {
            type = "app";
            program = "${script}/bin/${name}";
          };

          xtaskApp = mkApp "xtask" (mkAppScript "xtask" ''exec cargo xtask "$@"'');
          checkApp = mkApp "check" (mkAppScript "check" ''exec cargo xtask check "$@"'');
          ratchetApp = mkApp "ratchet" (mkAppScript "ratchet" ''exec cargo xtask ratchet "$@"'');
          parityApp = mkApp "parity" (mkAppScript "parity" ''exec cargo xtask parity "$@"'');
          cudaBenchApp = mkApp "cuda-bench" (mkAppScript "cuda-bench" ''exec cargo xtask cuda-bench "$@"'');
          ckptParityApp = mkApp "ckpt-parity" (mkAppScript "ckpt-parity" ''exec cargo xtask ckpt-parity "$@"'');
          rsiToolsApp = mkApp "rsi-tools" (mkAppScript "rsi-tools" ''
            cargo build --release -p rsi-tools
            exec "$REPO_ROOT/target/release/rsi-tools" "$@"
          '');
          swarmServerApp = mkApp "swarm-server" (mkAppScript "swarm-server" ''
            cargo build --release -p swarm-server
            exec "$REPO_ROOT/target/release/swarm-server" "$@"
          '');
        in {
          xtask = xtaskApp;
          check = checkApp;
          ratchet = ratchetApp;
          parity = parityApp;
          "cuda-bench" = cudaBenchApp;
          "ckpt-parity" = ckptParityApp;
          "rsi-tools" = rsiToolsApp;
          "swarm-server" = swarmServerApp;
          default = xtaskApp;
        }
      );
    };
}
