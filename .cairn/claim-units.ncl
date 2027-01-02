# rsi-lab (`rwkv-clm`) Cairn narrow claim-unit manifest (schema v1).
# Declares exclusive claim units, generated files (excluded from overlap),
# and shared-append files (multi-holder permitted).
{
  schema_version = 1,
  units = [
    "crates/*",
    "tools/nemotron-rsi",
    "workflows",
    "docs",
    "tests",
    "configs",
    "scripts",
    ".cairn/changes/*",
    ".cairn/specs/*",
  ],
  generated = [
    "Cargo.lock",
    "mantle.lock",
  ],
  shared_append = [
    "Cargo.toml",
    "mantle.ncl",
    "mantle.devshell.ncl",
    ".envrc",
    "README.md",
    "docs/RESULTS.md",
  ],
} | {
  schema_version | std.contract.from_predicate (fun value => value == 1),
  units | Array String,
  generated | Array String,
  shared_append | Array String,
}
