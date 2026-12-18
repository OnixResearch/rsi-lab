#!/usr/bin/env bash
export PATH="/workspace/git/rwkv-clm/python/.venv/bin:/nix/store/8bybpqpi9a6vlhaknh34qx243klrcsfs-devenv-profile/bin:$PATH"
export LD_LIBRARY_PATH="/nix/store/n65q2br81z7a9g3hcvskd2pvr8s6a7ms-gcc-15.3.0-lib/lib:/nix/store/8m1ckjz4k9v5ly0dkbyqpaw02kaxrp33-zlib-1.3.2/lib:/nix/store/zf5kl4x0zjkf6zl5d84ac0xahpp0las8-zstd-1.5.7/lib:/nix/store/444w0vhw2s72zp3lzdzygdhakb0wf2ap-xz-5.8.3/lib:/nix/store/36isqyq3hq26n3q37dazzb60g3jqpi07-bzip2-1.0.8/lib:/nix/store/5iig6m4qhvsmvyrblpl73bvh4vx3g4wc-elfutils-0.195/lib:/nix/store/ih1qd652s6zxqdfa2lvgdgn4rwby97dc-libdrm-2.4.134/lib:/nix/store/k1i8gyw377jp7ha4msdi3h8xssb8w6sb-numactl-2.0.18/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_LIBCUDA_PATH=/nix/store/s3qzapsmhnh6yl94xx3yp0dsy7fainfp-nvidia-x11-580.173.02/lib
export LD_LIBRARY_PATH="$TRITON_LIBCUDA_PATH:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export NIX_CONFIG='min-free = 0'
export RUSTC_WRAPPER=
