# `iroh-colab-frontier-feeder`: Phase 3 Live 3-Account Colab Pro -> Noble Iroh CA Store Frontier Feeder
#
# Runs all 3 Google Colab Pro GPUs (`colab-primary`, `colab-account-2`, `colab-account-3`) in parallel
# to autonomously invent + AST-sandbox-verify parameterized Python algorithmic skill families (7 variants
# each = 3 DEV + 3 EVAL + 1 Anchor), then ingests every verified family directly into `aspen3`'s
# Noble Mantle CA Store Frontier Pool (`iroh_ca_mesh.py ingest-frontier`) for <1s Spark consumption!

let L = import "./lib/rsi_lattice_v2.ncl" in
(
{
  meta = {
    name = "iroh-colab-frontier-feeder",
    description = "Phase 3 Iroh CA Store Mesh: 3 parallel Google Colab Pro GPUs continuously feeding verified multi-domain parameterized skill families into the Noble Mantle CA Store Frontier Pool",
    created = "2026-12-26T22:22:00Z",
    modified = "2026-12-26T22:22:00Z",
  },
  nodes = [
    L.shell_node 0 "selftest-frontier-producer" 0 0 1,
    L.shell_node 1 "colab1-produce-frontier" 4 1 0,
    L.shell_node 2 "colab2-produce-frontier" 8 1 1,
    L.shell_node 3 "colab3-produce-frontier" 12 1 2,
    L.merge_node 4 "join-colab-frontiers" 16 ["colab1", "colab2", "colab3"] 2 1,
    L.shell_node 5 "ingest-into-iroh-ca-pool" 20 3 1,
  ],
  edges = [
    { source = 1, target = 4 },
    { source = 1, target = 8 },
    { source = 1, target = 12 },
    { source = 5, target = 16 },
    { source = 9, target = 17 },
    { source = 13, target = 18 },
    { source = 19, target = 20 },
  ],
  configs = [
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_IROH_COLAB_FEEDER_WS:-$PWD/data/evidence/iroh_colab_frontier_feeder}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "python3 \"$RSI/colab_nextlevel_bundle/colab_iroh_frontier_producer.py\" --self-test > \"$W/logs/00-selftest.out\"; "
      ++ "printf '%s' \"$W\""
    ),
    L.shell 1 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_iroh_frontier_producer.py "
      ++ "--preferred-profile colab-primary --caller-owner brittonr "
      ++ "--tiers l4_24g,a100_40g,a100_80g,t4_16g --ttl-secs 1500 --timeout-secs 1200 "
      ++ "--requirement accelerate --label iroh_frontier_colab1 --out-receipt \"$W/colab1_receipt.json\" "
      ++ "-- --model auto --seed \"${RSI_FEEDER_SEED_1:-20291201}\" --attempts 16 --target-families 8 "
      ++ "> \"$W/logs/01-colab1.out\" 2> \"$W/logs/01-colab1.err\"; "
      ++ "printf '%s/colab1_receipt.json' \"$W\""
    ),
    L.shell 2 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_iroh_frontier_producer.py "
      ++ "--preferred-profile colab-account-2 --caller-owner gemini@robitzs.ch "
      ++ "--tiers l4_24g,a100_40g,a100_80g,t4_16g --ttl-secs 1500 --timeout-secs 1200 "
      ++ "--requirement accelerate --label iroh_frontier_colab2 --out-receipt \"$W/colab2_receipt.json\" "
      ++ "-- --model auto --seed \"${RSI_FEEDER_SEED_2:-20291202}\" --attempts 16 --target-families 8 "
      ++ "> \"$W/logs/02-colab2.out\" 2> \"$W/logs/02-colab2.err\"; "
      ++ "printf '%s/colab2_receipt.json' \"$W\""
    ),
    L.shell 3 1800 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 \"$RSI/colab_pool_stage.py\" "
      ++ "--code-dir \"$RSI/colab_nextlevel_bundle\" --entrypoint colab_iroh_frontier_producer.py "
      ++ "--preferred-profile colab-account-3 --caller-owner gemini2@robitzs.ch "
      ++ "--tiers l4_24g,a100_40g,a100_80g,t4_16g --ttl-secs 1500 --timeout-secs 1200 "
      ++ "--requirement accelerate --label iroh_frontier_colab3 --out-receipt \"$W/colab3_receipt.json\" "
      ++ "-- --model auto --seed \"${RSI_FEEDER_SEED_3:-20291203}\" --attempts 16 --target-families 8 "
      ++ "> \"$W/logs/03-colab3.out\" 2> \"$W/logs/03-colab3.err\"; "
      ++ "printf '%s/colab3_receipt.json' \"$W\""
    ),
    L.merge 4 "all" ["colab1", "colab2", "colab3"],
    L.shell_with_env 5 120
      [ L.env_var "FEEDER_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "W=\"$FEEDER_WS\"; "
        ++ "python3 -c 'import json, pathlib, sys; sys.path.insert(0, \"tools/nemotron-rsi\"); import iroh_ca_mesh as icm; w=pathlib.Path(sys.argv[1]); pool=icm.CaFrontierGossipPool(); tot=[]; [tot.append(pool.publish_families((json.loads((w/f).read_text()).get(\"dev_metrics\") or {}).get(\"families\") or [], source_worker=f.replace(\"_receipt.json\",\"\"))) for f in (\"colab1_receipt.json\",\"colab2_receipt.json\",\"colab3_receipt.json\") if (w/f).is_file()]; out={\"ingest\":tot, \"pool_summary\":pool.summary()}; (w/\"ca_pool_ingest_receipt.json\").write_text(json.dumps(out,indent=2,sort_keys=True)+\"\\n\"); print(json.dumps(out,indent=2))' \"$W\" "
        ++ "> \"$W/logs/05-ingest.out\" 2> \"$W/logs/05-ingest.err\"; "
        ++ "printf 'iroh-colab-feeder-done'"
      ),
  ],
}
) | L.Workflow
