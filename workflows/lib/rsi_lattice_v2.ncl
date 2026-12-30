# Modern strict-clean rsi-lab Lattice helpers (MIT OR Apache-2.0).
# Extends `./rsi_lattice.ncl` without perturbing immutable historical sprint DAGs.

let Base = import "./rsi_lattice.ncl" in
Base
& {
  ref_trim = fun nid pid =>
    "{{ node:" ++ std.string.from_number nid ++ ":port:" ++ std.string.from_number pid ++ "|trim }}",
}
