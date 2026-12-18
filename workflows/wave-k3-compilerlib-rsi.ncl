# Wave 2 (`Wave K3-CompilerLib-RSI`) — Verified Multi-Generation `noble-ssa/0` Rewrite-Library RSI DAG (Lattice Nickel)
#
# 4 atomic Lattice nodes:
#   [0: stage1a-cpu-probe] -> [1: stage1b-gpu-smoke] -> [2: run-multiseed-eval (S=6 seeds, 7 arms)] -> [3: seal-verdict]

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "wave-k3-compilerlib-rsi",
    description = "Wave K3-CompilerLib-RSI: Multi-generation verified noble-ssa/0 rewrite-library RSI via Nemotron-3.5-30B + compiled Rust compiler-lab Cranelift JIT -O3 (S=6 seeds, fresh-process SHA-256 reload, 7-arm causal control matrix)",
    created = "2026-12-05T05:05:00Z",
    modified = "2026-12-05T05:05:00Z",
  },
  nodes = [
    L.shell_node 0 "stage1a-cpu-probe" 0 0 0,
    L.shell_node 1 "stage1b-gpu-smoke" 4 1 0,
    L.shell_node 2 "run-multiseed-eval" 8 2 0,
    L.shell_node 3 "seal-verdict" 12 3 0,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 5, target = 8 },
    { source = 9, target = 12 },
  ],
  configs = [
    L.shell 0 300 (
      L.prologue
      ++ "W=\"${RSI_WORKSPACE:-$PWD/data/evidence/wave_k3_compilerlib_rsi}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/wave_k3_compilerlib_rsi.py\" stage1a --ws-dir \"$W\" "
      ++ "> \"$W/logs/00-stage1a.out\" 2> \"$W/logs/00-stage1a.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/wave_k3_compilerlib_rsi.py\" stage1b --ws-dir \"$W\" "
      ++ "> \"$W/logs/01-stage1b.out\" 2> \"$W/logs/01-stage1b.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 2 2400 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/wave_k3_compilerlib_rsi.py\" run-multiseed --ws-dir \"$W\" "
      ++ "--seeds \"${K3_SEEDS:-6}\" --samples-per-task \"${K3_SAMPLES:-1}\" "
      ++ "> \"$W/logs/02-multiseed.out\" 2> \"$W/logs/02-multiseed.err\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 3 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/wave_k3_compilerlib_rsi.py\" seal-verdict --ws-dir \"$W\" "
      ++ "> \"$W/logs/03-seal.out\" 2> \"$W/logs/03-seal.err\"; "
      ++ "printf 'k3-done'"
    ),
  ],
}
) | L.Workflow
