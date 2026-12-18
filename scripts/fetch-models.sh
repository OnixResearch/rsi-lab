#!/usr/bin/env bash
# Fetch the pinned model weights and upstream sources into models/ (gitignored),
# write models/MANIFEST.tsv (path, bytes, sha256) and check every weight file
# against the sha256 the Hub reports for the pinned revision.
# Re-runnable: `hf download` skips finished files; git checkouts are reused.
#
#   scripts/remote.sh run 'nohup setsid scripts/fetch-models.sh >models/fetch.log 2>&1 </dev/null &'
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p models/hf models/src models/tokenizer

# name|url|commit — shallow checkouts of exact commits into models/src/<name>.
GIT_SOURCES=(
  "CLM|https://github.com/Contrastive-LM/CLM|bb42c6c5bf914fd449bed2f6ca65be80602cb1f7"
  "RWKV-LM|https://github.com/BlinkDL/RWKV-LM|aeda8a06fc4803655473c7e7359b1d7166e2c604"
  "RWKV-LM-fork|https://github.com/RWKV/RWKV-LM|846b08c1f192f93a72b1064c1637186f0e2c19af"
  "rwkv7-state-embedding|https://github.com/cgisky1980/rwkv7-state-embedding|e51c24ec2a3491c94cec1e4aca503fe298488df7"
  "irpc|https://github.com/n0-computer/irpc|86e58a69db1d3f783566e4cecb181e4715c1b957"
  "flash-linear-attention|https://github.com/fla-org/flash-linear-attention|2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d"
  "ChatRWKV|https://github.com/BlinkDL/ChatRWKV|2e2bb1cd390cefbedae0a89f4a343f6f754d6621"
  "Albatross|https://github.com/BlinkDL/Albatross|545dd1870ea6cf424d7f7d4da16b7f87491405db"
)

# repo|revision|files (empty = whole repo) — into models/hf/<repo>/, smallest first.
HF_REPOS=(
  "Contrastive-LM/CLM-v0.1-8B|e939398d4556fcd9400c76fa8c5a513202f42b0a|"
  "fla-hub/rwkv7-0.1B-g1a|212410124ccec1199db846f15960111aa1fca59e|"
  "BlinkDL/rwkv7-g1|4b033f8f4c78f1322994cc85d939fb69b4e3155c|rwkv7-g1d-0.1b-20260129-ctx8192.pth rwkv7-g1j-1.5b-20260831-ctx16384.pth"
  "fla-hub/RWKV7-G1j-1.5B-20260831|1045beb21e5be5cad784a9f47531850586e74015|"
  "shoumenchougou/RWKV7-G1l-1.5B-20261031-FLA|d8aeef85e31f0f07ee7d0cbf2999853ac43b1cde|"
  "Qwen/Qwen3-8B|b968826d9c46dd6066d109eabc6255188de91218|"
)

# Hub-reported sha256 of the LFS files at the revisions above (paths under models/).
EXPECTED_SHA256="\
b2b4a8c9c2d39263eff78a351eb909a342ce9b3bf21a3f07c1d1bf15f1c4eda5  hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt
569ad97767a155676c15b3357cd00d4fd1b0dff21b8533fc07a0917d45e00176  hf/fla-hub/rwkv7-0.1B-g1a/model.safetensors
e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f  hf/BlinkDL/rwkv7-g1/rwkv7-g1d-0.1b-20260129-ctx8192.pth
c43176881caf85fe22ad654ab02e7519260d560f3d20420ab590adb0c823860f  hf/BlinkDL/rwkv7-g1/rwkv7-g1j-1.5b-20260831-ctx16384.pth
40b0d5b8be0c3f84d69881d3ac1ae7f33efea779400bb0fc14f4ea8f1d91ab82  hf/fla-hub/RWKV7-G1j-1.5B-20260831/model.safetensors
b14360abaa2d74a56e31180f7ee1ecd046409b6a199c13a516269f341563e5bb  hf/shoumenchougou/RWKV7-G1l-1.5B-20261031-FLA/model.safetensors
31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f  hf/Qwen/Qwen3-8B/model-00001-of-00005.safetensors
5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282  hf/Qwen/Qwen3-8B/model-00002-of-00005.safetensors
c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836  hf/Qwen/Qwen3-8B/model-00003-of-00005.safetensors
b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a  hf/Qwen/Qwen3-8B/model-00004-of-00005.safetensors
20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff  hf/Qwen/Qwen3-8B/model-00005-of-00005.safetensors
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  hf/Qwen/Qwen3-8B/tokenizer.json
"

# World tokenizer vocab, copied out of the fla-hub checkpoint.
VOCAB_SRC=hf/fla-hub/rwkv7-0.1B-g1a/rwkv_vocab_v20230424.txt

export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
HF=(hf)
command -v hf >/dev/null || HF=(nix shell nixpkgs#python3Packages.huggingface-hub -c hf)

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

# attempts <n> <cmd...>: run <cmd> up to n times, 30 s apart.
attempts() {
  local n=$1 i
  shift
  for ((i = 1; ; i++)); do
    "$@" && return 0
    ((i < n)) || return 1
    log "attempt $i/$n failed: $*; retrying in 30s"
    sleep 30
  done
}

fetch_git() {
  local dir=models/src/$1 url=$2 rev=$3
  [[ -d $dir/.git ]] || git init -q "$dir"
  [[ $(git -C "$dir" rev-parse -q --verify HEAD 2>/dev/null || true) == "$rev" ]] && return 0
  git -C "$dir" remote get-url origin >/dev/null 2>&1 || git -C "$dir" remote add origin "$url"
  git -C "$dir" fetch -q --depth 1 origin "$rev"
  git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
}

for item in "${GIT_SOURCES[@]}"; do
  IFS='|' read -r name url rev <<<"$item"
  log "git $url @ $rev -> models/src/$name"
  attempts 3 fetch_git "$name" "$url" "$rev"
done

for item in "${HF_REPOS[@]}"; do
  IFS='|' read -r repo rev files <<<"$item"
  log "hf $repo @ $rev ${files:-(all files)}"
  # shellcheck disable=SC2086 # $files is a space-separated file list.
  attempts 3 "${HF[@]}" download "$repo" $files --revision "$rev" --local-dir "models/hf/$repo"
done

cp -f -- "models/$VOCAB_SRC" models/tokenizer/rwkv_vocab_v20230424.txt
vocab_ref=$(find models/src/RWKV-LM -name rwkv_vocab_v20230424.txt -print -quit)
if [[ -n $vocab_ref ]] && cmp -s -- "$vocab_ref" models/tokenizer/rwkv_vocab_v20230424.txt; then
  log "vocab identical to $vocab_ref"
else
  log "WARNING: vocab differs from (or missing in) models/src/RWKV-LM: ${vocab_ref:-none}"
fi

log "hashing -> models/MANIFEST.tsv"
manifest=models/MANIFEST.tsv
{
  printf 'kind\tsource\trevision\tpath\tbytes\tsha256\n'
  for item in "${HF_REPOS[@]}"; do
    IFS='|' read -r repo rev _ <<<"$item"
    while IFS= read -r -d '' f; do
      printf 'hf\t%s\t%s\t%s\t%s\t%s\n' "$repo" "$rev" "${f#models/}" "$(stat -c %s -- "$f")" \
        "$(sha256sum -- "$f" | cut -d' ' -f1)"
    done < <(find "models/hf/$repo" -type f -not -path '*/.cache/*' -print0 | sort -z)
  done
  f=models/tokenizer/rwkv_vocab_v20230424.txt
  printf 'file\t%s\t-\t%s\t%s\t%s\n' "$VOCAB_SRC" "${f#models/}" "$(stat -c %s -- "$f")" \
    "$(sha256sum -- "$f" | cut -d' ' -f1)"
  for item in "${GIT_SOURCES[@]}"; do
    IFS='|' read -r name url _ <<<"$item"
    printf 'git\t%s\t%s\tsrc/%s\t%s\t-\n' "$url" "$(git -C "models/src/$name" rev-parse HEAD)" "$name" \
      "$(du -sb --exclude=.git -- "models/src/$name" | cut -f1)"
  done
} >"$manifest.tmp"
mv -f -- "$manifest.tmp" "$manifest"

bad=0
while read -r sum path; do
  [[ -n $sum ]] || continue
  if awk -F'\t' -v p="$path" -v s="$sum" '$4 == p && $6 == s { found = 1 } END { exit !found }' "$manifest"; then
    log "ok   $path"
  else
    log "FAIL $path (expected $sum)"
    bad=1
  fi
done <<<"$EXPECTED_SHA256"
((bad == 0)) || { log "sha256 verification FAILED"; exit 1; }
log "done: $(du -sh models | cut -f1) in models/"
