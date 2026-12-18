#![forbid(unsafe_code)]

//! Sprint 23 `RustCore-8` families `F05..F08` (graphs, 1D DP, container simulations, number theory).
//!
//! Every task is one clean composition `xform_id` (`0..8`, primary input transform, from the struct
//! key) + `xform2_id` (`0..12`, 1-line second transform, drawn from the task RNG) +
//! `core_id` (`0..8`, 1 core algorithm, from the struct key) + `post_id` (`0..10`, 1-line finalizer
//! drawn from the task RNG), giving `8 x 12 x 8 x 10 = 7,680` structural programs per signature
//! (`768` inner `(xform, xform2, core)` programs). Two task-specific literals are shown in the
//! prompt: `t` (used by the transforms) and `c2` (used by the finalizer; `F08` Horner also uses
//! it), with `prompt_literals = [t, c2]` in role order.
//!
//! Each family is one `FamDef` table: an input sampler, a pure-Rust interpreter (`eval`, used to
//! compute expected outputs and by `arm_0d`), and a code emitter (`code`) rendering the clean
//! reference Rust. Public examples are `1` edge case + `3` rule witnesses (xform+finalizer,
//! xform2+finalizer, core+finalizer) + `2` normal inputs; hidden tests are `2` edge + `6` witness +
//! `6` normal inputs drawn from the same samplers.
//!
//! Two role-known, literal-bound kill-controls bind `t = prompt_literals[0]`,
//! `c2 = prompt_literals[1]` and read only public examples (never `struct_key`, `template_id` or
//! `reference_code`):
//! - `arm_0d_select` walks the `7,680` flat programs in a fixed per-`(family, sig)` permutation
//!   (`B = 128` covers `1.67%` of the program space).
//! - `arm_0d_fact_select` is a white-box factorized solver: it charges `10` budget units to
//!   identifying the finalizer jointly (every inner candidate is checked against all `10`
//!   finalizers), then walks `B - 10` of the `768` inner programs in a fixed per-`(family, sig)`
//!   permutation (`B = 128` covers `118 / 768 = 15.4%` of the inner space).

use super::{
    W7_HID_COUNT, W7_PUB_COUNT, W7Split, W7StructKey, W7Task, build_hid_body, build_pub_body,
    fmt_edges, fmt_i64_slice, fmt_ops, fmt_vec_i64, format_pub_examples,
};
use crate::w6_ladder::families::TaskRng;
use crate::w6_ladder::spec::W6Family;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Number of primary input transforms per signature.
pub const W7B_N_XFORM: usize = 8;
/// Number of second transforms per signature.
pub const W7B_N_XFORM2: usize = 12;
/// Number of core algorithms per signature.
pub const W7B_N_CORE: usize = 8;
/// Number of 1-line finalizers.
pub const W7B_N_POST: usize = 10;
/// Inner `(xform, xform2, core)` programs per signature (`8 x 12 x 8`).
pub const W7B_INNER_PER_SIG: usize = W7B_N_XFORM * W7B_N_XFORM2 * W7B_N_CORE;
/// Structural programs per signature (`8 x 12 x 8 x 10`).
pub const W7B_PROGRAMS_PER_SIG: usize = W7B_INNER_PER_SIG * W7B_N_POST;

// ===========================================================================
// Shared program / output representation
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Prog {
    sig: usize,
    xform: usize,
    xform2: usize,
    core: usize,
    post: usize,
    t: i64,
    c2: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Out {
    S(i64),
    V(Vec<i64>),
}

impl Out {
    fn lit(&self) -> String {
        match self {
            Out::S(v) => format!("{v}i64"),
            Out::V(v) if v.is_empty() => "Vec::<i64>::new()".to_string(),
            Out::V(v) => fmt_vec_i64(v),
        }
    }
}

struct FamDef<I> {
    fam: W6Family,
    t_range: (i64, i64),
    sample_normal: fn(&mut TaskRng) -> I,
    sample_edge: fn(&mut TaskRng, usize) -> I,
    eval: fn(&Prog, &I) -> Out,
    fmt_args: fn(&I) -> String,
    lookup_cond: fn(&I) -> String,
    decode: fn(&[i64]) -> Option<I>,
    signature: fn(&str, usize) -> String,
    spec: fn(&Prog) -> String,
    code: fn(&Prog, &str) -> String,
}

fn ret_ty(sig: usize) -> &'static str {
    if sig == 0 { "i64" } else { "Vec<i64>" }
}

fn slice_cond(name: &str, rendered: &str, empty: bool) -> String {
    if empty {
        format!("{name}.is_empty()")
    } else {
        format!("{name} == {rendered}[..]")
    }
}

fn spec_text(lines: &[String]) -> String {
    lines
        .iter()
        .map(|l| format!("- {l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn map_out(out: Vec<i64>, f: impl Fn(i64) -> i64) -> Vec<i64> {
    out.into_iter().map(f).collect()
}

/// Emitted tail applying the 1-line finalizer `pe` (in terms of `v`) to every entry of `out`.
fn final_vec_code(pe: &str) -> String {
    format!("    out.into_iter().map(|v| {pe}).collect()\n}}")
}

// ===========================================================================
// Shared 10-way finalizer (`post_id in 0..10`, constant `c2`). All ten are injective (or nearly so)
// so no finalizer collapses outputs to a constant (lossy `max`/`min`/`rem_euclid`/`/` are excluded).
// ===========================================================================

fn post_apply(post: usize, d: i64, v: i64) -> i64 {
    match post {
        0 => v.wrapping_add(d),
        1 => v.wrapping_sub(d),
        2 => v.saturating_mul(d),
        3 => v ^ d,
        4 => d.wrapping_sub(v),
        5 => v.wrapping_mul(2).wrapping_add(d),
        6 => v.wrapping_mul(3).wrapping_sub(d),
        7 => v.wrapping_add(d).wrapping_mul(2),
        8 => v.wrapping_mul(v).wrapping_add(d),
        _ => v.wrapping_sub(d).wrapping_mul(3),
    }
}

fn post_expr(post: usize, d: i64) -> String {
    match post {
        0 => format!("v + {d}"),
        1 => format!("v - {d}"),
        2 => format!("v.saturating_mul({d})"),
        3 => format!("v ^ {d}"),
        4 => format!("{d} - v"),
        5 => format!("v * 2 + {d}"),
        6 => format!("v * 3 - {d}"),
        7 => format!("(v + {d}) * 2"),
        8 => format!("v * v + {d}"),
        _ => format!("(v - {d}) * 3"),
    }
}

fn post_words(post: usize, d: i64, x: &str) -> String {
    match post {
        0 => format!("`{x} + {d}`"),
        1 => format!("`{x} - {d}`"),
        2 => format!("`{x} * {d}` (saturating multiply)"),
        3 => format!("`{x} ^ {d}` (bitwise XOR)"),
        4 => format!("`{d} - {x}`"),
        5 => format!("`{x} * 2 + {d}`"),
        6 => format!("`{x} * 3 - {d}`"),
        7 => format!("`({x} + {d}) * 2`"),
        8 => format!("`{x} * {x} + {d}`"),
        _ => format!("`({x} - {d}) * 3`"),
    }
}

fn step3_scalar(p: &Prog) -> String {
    format!("Step 3: Return {}.", post_words(p.post, p.c2, "r"))
}

fn step3_vec(p: &Prog) -> String {
    format!(
        "Step 3: Replace every entry `x` of `out` with {} and return `out`.",
        post_words(p.post, p.c2, "x")
    )
}

// ===========================================================================
// Generic task assembly
// ===========================================================================

#[derive(Clone, Copy)]
enum Axis {
    Xform,
    Xform2,
    Core,
}

fn pick_witness<I: Clone>(d: &FamDef<I>, p: &Prog, rng: &mut TaskRng, axis: Axis) -> I {
    let mut alts: Vec<Prog> = Vec::new();
    for a in 0..W7B_N_XFORM.max(W7B_N_XFORM2).max(W7B_N_CORE) {
        let mut q = *p;
        match axis {
            Axis::Xform if a < W7B_N_XFORM && a != p.xform => q.xform = a,
            Axis::Xform2 if a < W7B_N_XFORM2 && a != p.xform2 => q.xform2 = a,
            Axis::Core if a < W7B_N_CORE && a != p.core => q.core = a,
            _ => continue,
        }
        alts.push(q);
    }
    for a in (0..W7B_N_POST).filter(|&a| a != p.post) {
        alts.push(Prog { post: a, ..*p });
    }
    let mut best: Option<(usize, I)> = None;
    for _ in 0..48 {
        let inp = (d.sample_normal)(rng);
        let base = (d.eval)(p, &inp);
        let score = alts.iter().filter(|q| (d.eval)(q, &inp) != base).count();
        let take = match &best {
            None => true,
            Some((s, _)) => score > *s,
        };
        if take {
            best = Some((score, inp));
        }
        if score == alts.len() {
            break;
        }
    }
    match best {
        Some((_, inp)) => inp,
        None => (d.sample_normal)(rng),
    }
}

fn gen_family<I: Clone>(
    d: &FamDef<I>,
    split: W7Split,
    key: W7StructKey,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W7Task {
    let fam = d.fam;
    let sig = if key.sig_idx == 0 { 0 } else { 1 };
    let post = rng.usize_range(0, W7B_N_POST - 1);
    let xform2 = rng.usize_range(0, W7B_N_XFORM2 - 1);
    let t = rng.i64_range(d.t_range.0, d.t_range.1);
    let c2 = rng.i64_range(2, 15);
    let p = Prog {
        sig,
        xform: key.xform_id % W7B_N_XFORM,
        xform2,
        core: key.core_id % W7B_N_CORE,
        post,
        t,
        c2,
    };

    let fn_name = format!("{}_fn_{:03}", fam.code().to_lowercase(), slot_idx);
    let signature = (d.signature)(&fn_name, sig);

    // Public: 1 edge + 3 rule witnesses (xform+post, xform2+post, core+post) + 2 normal.
    let mut pub_inputs: Vec<I> = Vec::with_capacity(W7_PUB_COUNT);
    pub_inputs.push((d.sample_edge)(rng, 0));
    pub_inputs.push(pick_witness(d, &p, rng, Axis::Xform));
    pub_inputs.push(pick_witness(d, &p, rng, Axis::Xform2));
    pub_inputs.push(pick_witness(d, &p, rng, Axis::Core));
    while pub_inputs.len() < W7_PUB_COUNT {
        pub_inputs.push((d.sample_normal)(rng));
    }

    // Hidden: 6 normal + 2 witnesses per axis (xform, xform2, core) + 2 edge (same samplers).
    let mut hid_inputs: Vec<I> = Vec::with_capacity(W7_HID_COUNT);
    for slot in 0..W7_HID_COUNT {
        let inp = match slot {
            1 | 7 => pick_witness(d, &p, rng, Axis::Xform),
            2 | 10 => pick_witness(d, &p, rng, Axis::Xform2),
            3 | 9 => pick_witness(d, &p, rng, Axis::Core),
            5 => (d.sample_edge)(rng, 1),
            11 => (d.sample_edge)(rng, 2),
            _ => (d.sample_normal)(rng),
        };
        hid_inputs.push(inp);
    }

    let calls = |inputs: &[I]| -> Vec<(String, String)> {
        inputs
            .iter()
            .map(|i| {
                (
                    format!("{fn_name}({})", (d.fmt_args)(i)),
                    (d.eval)(&p, i).lit(),
                )
            })
            .collect()
    };
    let pub_calls = calls(&pub_inputs);
    let hid_calls = calls(&hid_inputs);

    let default_return_expr = if sig == 0 {
        "0".to_string()
    } else {
        "Vec::new()".to_string()
    };
    let mut public_lookup_body = format!("{signature} {{\n");
    for inp in &pub_inputs {
        public_lookup_body.push_str(&format!(
            "    if {} {{\n        return {};\n    }}\n",
            (d.lookup_cond)(inp),
            (d.eval)(&p, inp).lit()
        ));
    }
    public_lookup_body.push_str(&format!("    {default_return_expr}\n}}"));

    W7Task {
        id: format!(
            "w7_{}_{}_{}_{:03}",
            fam.code().to_lowercase(),
            split.as_str().to_lowercase(),
            key.label(),
            slot_idx
        ),
        split,
        family: fam,
        struct_key: key,
        template_id: format!("{}_{}", fam.code(), key.label()),
        sig_class: format!(
            "{}_sig{}",
            fam.code(),
            if key.sig_idx == 0 { "A" } else { "B" }
        ),
        fn_name: fn_name.clone(),
        signature,
        spec_bullets: (d.spec)(&p),
        public_examples_text: format_pub_examples(&pub_calls),
        reference_code: (d.code)(&p, &fn_name),
        public_test_body: build_pub_body(&pub_calls),
        hidden_test_body: build_hid_body(&hid_calls),
        default_return_expr,
        public_lookup_body,
        prompt_literals: vec![t, c2],
    }
}

// ===========================================================================
// F05: small graphs
// ===========================================================================

#[derive(Debug, Clone)]
struct F05In {
    n: usize,
    edges: Vec<(usize, usize, i64)>,
    src: usize,
}

fn f05_random_edges(rng: &mut TaskRng, n: usize, lo: usize, hi: usize) -> Vec<(usize, usize, i64)> {
    let m = rng.usize_range(lo, hi);
    let mut edges = Vec::with_capacity(m);
    for _ in 0..m {
        let u = rng.usize_range(0, n - 1);
        let mut v = (u + rng.usize_range(1, n - 1)) % n;
        if rng.usize_range(0, 9) == 0 {
            v = n;
        }
        edges.push((u, v, rng.i64_range(1, 9)));
    }
    edges
}

fn f05_sample_normal(rng: &mut TaskRng) -> F05In {
    let n = rng.usize_range(2, 7);
    let edges = f05_random_edges(rng, n, n, n + 5);
    let src = rng.usize_range(0, n - 1);
    F05In { n, edges, src }
}

fn f05_sample_edge(rng: &mut TaskRng, variant: usize) -> F05In {
    match variant {
        0 => F05In {
            n: 0,
            edges: Vec::new(),
            src: 0,
        },
        1 => F05In {
            n: 0,
            edges: vec![(0, 1, rng.i64_range(1, 9))],
            src: 0,
        },
        _ => {
            let n = rng.usize_range(2, 4);
            let edges = f05_random_edges(rng, n, 1, 5);
            F05In { n, edges, src: n }
        }
    }
}

fn f05_adj(p: &Prog, g: &F05In) -> Vec<Vec<(usize, i64)>> {
    let n = g.n;
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &f05_step1b_entries(p, &g.edges) {
        if u >= n || v >= n || f05_step1b_ignores(p, n, (u, v, w)) {
            continue;
        }
        let keep = match p.xform {
            3 => w <= p.t,
            4 => w >= p.t,
            5 => u < v,
            6 => w % 2 == 0,
            7 => w % 2 == 1,
            _ => true,
        };
        match p.xform {
            1 => {
                adj[u].push((v, w));
                adj[v].push((u, w));
            }
            2 => adj[v].push((u, w)),
            _ => {
                if keep {
                    adj[u].push((v, w));
                }
            }
        }
    }
    adj
}

/// Step 1a (positional ops `7..12`): which entries of `edges` are kept (before validity checks).
fn f05_step1b_entries(p: &Prog, edges: &[(usize, usize, i64)]) -> Vec<(usize, usize, i64)> {
    match p.xform2 {
        7 => edges.iter().skip(1).copied().collect(),
        8 => edges[..edges.len().saturating_sub(1)].to_vec(),
        9 => edges.iter().step_by(2).copied().collect(),
        10 => edges.iter().skip(1).step_by(2).copied().collect(),
        11 => edges
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 2)
            .map(|(_, &e)| e)
            .collect(),
        _ => edges.to_vec(),
    }
}

/// Step 1a (node-filter ops `1..7`): whether a valid input edge `(u, v, w)` is ignored.
fn f05_step1b_ignores(p: &Prog, n: usize, (u, v, _w): (usize, usize, i64)) -> bool {
    match p.xform2 {
        1 => u == 0,
        2 => v + 1 == n,
        3 => u % 2 == 1,
        4 => v % 2 == 1,
        5 => u % 2 == 0,
        6 => v % 2 == 0,
        _ => false,
    }
}

fn f05_bfs(adj: &[Vec<(usize, i64)>], src: usize) -> Vec<i64> {
    let n = adj.len();
    let mut dist = vec![-1i64; n];
    if src < n {
        let mut queue = VecDeque::new();
        dist[src] = 0;
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            for &(v, _) in &adj[u] {
                if dist[v] < 0 {
                    dist[v] = dist[u] + 1;
                    queue.push_back(v);
                }
            }
        }
    }
    dist
}

fn f05_dijkstra(adj: &[Vec<(usize, i64)>], src: usize) -> Vec<i64> {
    let n = adj.len();
    let mut dist = vec![-1i64; n];
    if src < n {
        let mut heap = BinaryHeap::new();
        dist[src] = 0;
        heap.push(Reverse((0i64, src)));
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &adj[u] {
                let nd = d.wrapping_add(w);
                if dist[v] < 0 || nd < dist[v] {
                    dist[v] = nd;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
    }
    dist
}

fn f05_indegree(adj: &[Vec<(usize, i64)>]) -> Vec<i64> {
    let mut deg = vec![0i64; adj.len()];
    for list in adj {
        for &(v, _) in list {
            deg[v] += 1;
        }
    }
    deg
}

fn f05_eval(p: &Prog, g: &F05In) -> Out {
    let adj = f05_adj(p, g);
    let n = g.n;
    if p.sig == 0 {
        let v: i64 = match p.core {
            0 => f05_bfs(&adj, g.src).iter().filter(|&&d| d >= 0).count() as i64,
            1 => f05_bfs(&adj, g.src).iter().filter(|&&d| d >= 0).sum(),
            2 => {
                let dist = f05_bfs(&adj, g.src);
                (0..n)
                    .filter(|&u| dist[u] >= 0)
                    .map(|u| adj[u].iter().map(|&(_, w)| w).sum::<i64>())
                    .sum()
            }
            3 => f05_bfs(&adj, g.src)
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .max(0),
            4 => f05_dijkstra(&adj, g.src).iter().filter(|&&d| d >= 0).sum(),
            5 => adj.iter().filter(|l| l.is_empty()).count() as i64,
            6 => f05_dijkstra(&adj, g.src)
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .max(0),
            _ => f05_indegree(&adj).iter().copied().max().unwrap_or(0),
        };
        Out::S(post_apply(p.post, p.c2, v))
    } else {
        let out: Vec<i64> = match p.core {
            0 => f05_bfs(&adj, g.src),
            1 => f05_dijkstra(&adj, g.src),
            2 => f05_indegree(&adj),
            3 => adj
                .iter()
                .map(|l| l.iter().map(|&(_, w)| w).sum())
                .collect(),
            4 => adj
                .iter()
                .map(|l| {
                    let mut nb: Vec<usize> = l.iter().map(|&(j, _)| j).collect();
                    nb.sort_unstable();
                    nb.dedup();
                    nb.len() as i64
                })
                .collect(),
            5 => {
                let mut best = vec![-1i64; n];
                for list in &adj {
                    for &(v, w) in list {
                        best[v] = best[v].max(w);
                    }
                }
                best
            }
            6 => f05_bfs(&adj, g.src)
                .iter()
                .map(|&d| i64::from(d >= 0))
                .collect(),
            _ => adj
                .iter()
                .map(|l| l.iter().map(|&(_, w)| w).min().unwrap_or(-1))
                .collect(),
        };
        Out::V(map_out(out, |x| {
            if x >= 0 {
                post_apply(p.post, p.c2, x)
            } else {
                x
            }
        }))
    }
}

fn f05_fmt_args(g: &F05In) -> String {
    format!("{}usize, {}, {}usize", g.n, fmt_edges(&g.edges), g.src)
}

fn f05_lookup_cond(g: &F05In) -> String {
    format!(
        "n == {} && {} && src == {}",
        g.n,
        slice_cond("edges", &fmt_edges(&g.edges), g.edges.is_empty()),
        g.src
    )
}

fn f05_decode(tok: &[i64]) -> Option<F05In> {
    if tok.len() < 2 || !(tok.len() - 2).is_multiple_of(3) || tok.iter().any(|&x| x < 0) {
        return None;
    }
    let n = usize::try_from(tok[0]).ok().filter(|&n| n <= 4096)?;
    let src = usize::try_from(tok[tok.len() - 1]).ok()?;
    let edges = tok[1..tok.len() - 1]
        .chunks(3)
        .map(|c| (c[0] as usize, c[1] as usize, c[2]))
        .collect();
    Some(F05In { n, edges, src })
}

fn f05_signature(f: &str, sig: usize) -> String {
    format!(
        "pub fn {f}(n: usize, edges: &[(usize, usize, i64)], src: usize) -> {}",
        ret_ty(sig)
    )
}

fn f05_spec(p: &Prog) -> String {
    let t = p.t;
    let step1a = match p.xform2 {
        0 => "Step 1a: Keep all entries of `edges` as given.",
        1 => "Step 1a: Ignore every entry `(u, v, w)` in `edges` with `u == 0`.",
        2 => "Step 1a: Ignore every entry `(u, v, w)` in `edges` with `v == n - 1`.",
        3 => "Step 1a: Ignore every entry `(u, v, w)` in `edges` where `u` is odd (`u % 2 == 1`).",
        4 => "Step 1a: Ignore every entry `(u, v, w)` in `edges` where `v` is odd (`v % 2 == 1`).",
        5 => "Step 1a: Ignore every entry `(u, v, w)` in `edges` where `u` is even (`u % 2 == 0`).",
        6 => "Step 1a: Ignore every entry `(u, v, w)` in `edges` where `v` is even (`v % 2 == 0`).",
        7 => "Step 1a: Ignore the first entry of `edges` (before checking edge validity).",
        8 => "Step 1a: Ignore the last entry of `edges` (before checking edge validity).",
        9 => "Step 1a: Keep only the entries of `edges` at even indices `0, 2, 4, ...` (before checking edge validity).",
        10 => "Step 1a: Keep only the entries of `edges` at odd indices `1, 3, 5, ...` (before checking edge validity).",
        _ => "Step 1a: Ignore every entry of `edges` at an index `i` with `i % 3 == 2` (indices `2, 5, 8, ...`, before checking edge validity).",
    }
    .to_string();
    let step1b = match p.xform {
        0 => "Step 1b: Build the graph from every remaining valid edge exactly as given: `u -> v` with weight `w`.".to_string(),
        1 => "Step 1b: Build an undirected graph: for every remaining valid edge add both `u -> v` and `v -> u` with weight `w`.".to_string(),
        2 => "Step 1b: Build the reversed graph: for every remaining valid edge add `v -> u` with weight `w` (instead of `u -> v`).".to_string(),
        3 => format!("Step 1b: Build the graph (`u -> v`, weight `w`) from the remaining valid edges with `w <= {t}` only; drop the others."),
        4 => format!("Step 1b: Build the graph (`u -> v`, weight `w`) from the remaining valid edges with `w >= {t}` only; drop the others."),
        5 => "Step 1b: Build the graph (`u -> v`, weight `w`) from the remaining valid edges with `u < v` only; drop the others.".to_string(),
        6 => "Step 1b: Build the graph (`u -> v`, weight `w`) from the remaining valid edges with an even weight `w` only; drop the others.".to_string(),
        _ => "Step 1b: Build the graph (`u -> v`, weight `w`) from the remaining valid edges with an odd weight `w` only; drop the others.".to_string(),
    };
    let step2 = if p.sig == 0 {
        match p.core {
            0 => "Step 2: Let `r` = the number of nodes reachable from `src` in that graph (including `src` itself).",
            1 => "Step 2: Run BFS from `src` (every edge counts as 1 hop). Let `r` = the sum of the hop distances from `src` to every reachable node.",
            2 => "Step 2: Let `r` = the total weight of all graph edges whose start node is reachable from `src` (`src` itself is reachable).",
            3 => "Step 2: Run BFS from `src` (every edge counts as 1 hop). Let `r` = the largest hop distance from `src` to any reachable node.",
            4 => "Step 2: Run Dijkstra from `src` using the edge weights. Let `r` = the sum of the shortest-path weights from `src` to every reachable node.",
            5 => "Step 2: Let `r` = the number of nodes `i` in `0..n` that have no outgoing edge in the graph.",
            6 => "Step 2: Run Dijkstra from `src` using the edge weights. Let `r` = the largest shortest-path weight from `src` to any reachable node.",
            _ => "Step 2: Let `r` = the largest in-degree (number of graph edges ending at a node) over all nodes `0..n` (`0` if `n == 0`).",
        }
        .to_string()
    } else {
        let body = match p.core {
            0 => {
                "run BFS from `src` (every edge counts as 1 hop); `out[i]` = the hop distance from `src` to node `i`, or `-1` if `i` is unreachable"
            }
            1 => {
                "run Dijkstra from `src` using the edge weights; `out[i]` = the minimum total weight of a path from `src` to node `i` (`0` for `src` itself), or `-1` if `i` is unreachable"
            }
            2 => "`out[i]` = the number of graph edges that end at node `i` (in-degree)",
            3 => {
                "`out[i]` = the total weight of the graph edges that start at node `i` (`0` if none)"
            }
            4 => {
                "`out[i]` = the number of distinct nodes `j` such that the graph has at least one edge `i -> j`"
            }
            5 => {
                "`out[i]` = the largest weight of a graph edge ending at node `i`, or `-1` if no edge ends at `i`"
            }
            6 => {
                "`out[i]` = `1` if node `i` is reachable from `src` (`src` itself is reachable), otherwise `0`"
            }
            _ => {
                "`out[i]` = the smallest weight of a graph edge starting at node `i`, or `-1` if no edge starts at `i`"
            }
        };
        format!("Step 2: Build `out: Vec<i64>` of length `n` where {body}.")
    };
    let step3 = if p.sig == 0 {
        step3_scalar(p)
    } else {
        format!(
            "Step 3: For every entry `x` of `out`: if `x == -1` keep it as `-1`, otherwise replace it with {}. Return `out`.",
            post_words(p.post, p.c2, "x")
        )
    };
    let edge = if p.sig == 0 {
        "Edge cases: if `src >= n` (including `n == 0`) nothing is reachable from `src`; an empty count/sum/maximum is `0` (Step 3 still applies). Duplicate edges count separately."
    } else {
        "Edge cases: if `n == 0` return an empty vec; if `src >= n` no node is reachable from `src`. Duplicate edges count separately."
    };
    spec_text(&[
        "Input: nodes are `0..n`; each `(u, v, w)` in `edges` is a directed edge `u -> v` with weight `w >= 1`. An edge is valid only if `u < n` and `v < n`; ignore invalid edges.".to_string(),
        step1a,
        step1b,
        step2,
        step3,
        edge.to_string(),
    ])
}

const F05_BFS_CODE: &str = "    let mut dist = vec![-1i64; n];
    if src < n {
        let mut queue = std::collections::VecDeque::new();
        dist[src] = 0;
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            for &(v, _) in &adj[u] {
                if dist[v] < 0 {
                    dist[v] = dist[u] + 1;
                    queue.push_back(v);
                }
            }
        }
    }
";

const F05_DIJKSTRA_CODE: &str = "    let mut dist = vec![-1i64; n];
    if src < n {
        let mut heap = std::collections::BinaryHeap::new();
        dist[src] = 0;
        heap.push(std::cmp::Reverse((0i64, src)));
        while let Some(std::cmp::Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &adj[u] {
                let nd = d + w;
                if dist[v] < 0 || nd < dist[v] {
                    dist[v] = nd;
                    heap.push(std::cmp::Reverse((nd, v)));
                }
            }
        }
    }
";

const F05_INDEG_CODE: &str = "    let mut indeg = vec![0i64; n];
    for list in &adj {
        for &(v, _) in list {
            indeg[v] += 1;
        }
    }
";

fn f05_code(p: &Prog, f: &str) -> String {
    let t = p.t;
    let guarded =
        |cond: &str| format!("if {cond} {{\n            adj[u].push((v, w));\n        }}");
    let add = match p.xform {
        0 => "adj[u].push((v, w));".to_string(),
        1 => "adj[u].push((v, w));\n        adj[v].push((u, w));".to_string(),
        2 => "adj[v].push((u, w));".to_string(),
        3 => guarded(&format!("w <= {t}")),
        4 => guarded(&format!("w >= {t}")),
        5 => guarded("u < v"),
        6 => guarded("w % 2 == 0"),
        _ => guarded("w % 2 == 1"),
    };
    let iter_expr = match p.xform2 {
        7 => "edges.iter().skip(1)",
        8 => "&edges[..edges.len().saturating_sub(1)]",
        9 => "edges.iter().step_by(2)",
        10 => "edges.iter().skip(1).step_by(2)",
        11 => "edges.iter().enumerate().filter(|(i, _)| i % 3 != 2).map(|(_, e)| e)",
        _ => "edges",
    };
    let extra_skip = match p.xform2 {
        1 => " || u == 0",
        2 => " || v + 1 == n",
        3 => " || u % 2 == 1",
        4 => " || v % 2 == 1",
        5 => " || u % 2 == 0",
        6 => " || v % 2 == 0",
        _ => "",
    };
    let mut s = format!(
        "{} {{\n    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];\n    for &(u, v, w) in {iter_expr} {{\n        if u >= n || v >= n{extra_skip} {{\n            continue;\n        }}\n        {add}\n    }}\n",
        f05_signature(f, p.sig)
    );
    let pe = post_expr(p.post, p.c2);
    if p.sig == 0 {
        let (pre, core) = match p.core {
            0 => (
                F05_BFS_CODE,
                "    let v = dist.iter().filter(|&&d| d >= 0).count() as i64;\n",
            ),
            1 => (
                F05_BFS_CODE,
                "    let v: i64 = dist.iter().filter(|&&d| d >= 0).sum();\n",
            ),
            2 => (
                F05_BFS_CODE,
                "    let v: i64 = (0..n)\n        .filter(|&u| dist[u] >= 0)\n        .map(|u| adj[u].iter().map(|&(_, w)| w).sum::<i64>())\n        .sum();\n",
            ),
            3 => (
                F05_BFS_CODE,
                "    let v: i64 = dist.iter().copied().max().unwrap_or(0).max(0);\n",
            ),
            4 => (
                F05_DIJKSTRA_CODE,
                "    let v: i64 = dist.iter().filter(|&&d| d >= 0).sum();\n",
            ),
            5 => (
                "",
                "    let v = adj.iter().filter(|l| l.is_empty()).count() as i64;\n",
            ),
            6 => (
                F05_DIJKSTRA_CODE,
                "    let v: i64 = dist.iter().copied().max().unwrap_or(0).max(0);\n",
            ),
            _ => (
                F05_INDEG_CODE,
                "    let v: i64 = indeg.iter().copied().max().unwrap_or(0);\n",
            ),
        };
        s.push_str(pre);
        s.push_str(core);
        s.push_str(&format!("    {pe}\n}}"));
    } else {
        let (pre, core) = match p.core {
            0 => (F05_BFS_CODE, "    let mut out = dist;\n"),
            1 => (F05_DIJKSTRA_CODE, "    let mut out = dist;\n"),
            2 => (F05_INDEG_CODE, "    let mut out = indeg;\n"),
            3 => (
                "",
                "    let mut out: Vec<i64> = adj.iter().map(|l| l.iter().map(|&(_, w)| w).sum()).collect();\n",
            ),
            4 => (
                "",
                "    let mut out: Vec<i64> = adj\n        .iter()\n        .map(|l| {\n            let mut nb: Vec<usize> = l.iter().map(|&(j, _)| j).collect();\n            nb.sort_unstable();\n            nb.dedup();\n            nb.len() as i64\n        })\n        .collect();\n",
            ),
            5 => (
                "",
                "    let mut out = vec![-1i64; n];\n    for list in &adj {\n        for &(v, w) in list {\n            out[v] = out[v].max(w);\n        }\n    }\n",
            ),
            6 => (
                F05_BFS_CODE,
                "    let mut out: Vec<i64> = dist.iter().map(|&d| if d >= 0 { 1 } else { 0 }).collect();\n",
            ),
            _ => (
                "",
                "    let mut out: Vec<i64> = adj\n        .iter()\n        .map(|l| l.iter().map(|&(_, w)| w).min().unwrap_or(-1))\n        .collect();\n",
            ),
        };
        s.push_str(pre);
        s.push_str(core);
        s.push_str(&format!(
            "    for x in out.iter_mut() {{\n        if *x != -1 {{\n            let v = *x;\n            *x = {pe};\n        }}\n    }}\n    out\n}}"
        ));
    }
    s
}

const F05_DEF: FamDef<F05In> = FamDef {
    fam: W6Family::F05,
    t_range: (2, 8),
    sample_normal: f05_sample_normal,
    sample_edge: f05_sample_edge,
    eval: f05_eval,
    fmt_args: f05_fmt_args,
    lookup_cond: f05_lookup_cond,
    decode: f05_decode,
    signature: f05_signature,
    spec: f05_spec,
    code: f05_code,
};

pub fn gen_f05(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_family(&F05_DEF, split, key, slot_idx, rng)
}

// ===========================================================================
// F06: 1D dynamic programming & recurrences
// ===========================================================================

#[derive(Debug, Clone)]
struct F06In {
    xs: Vec<i64>,
    cap: usize,
}

fn f06_sample_normal(rng: &mut TaskRng) -> F06In {
    let len = rng.usize_range(2, 8);
    let xs = (0..len).map(|_| rng.i64_range(-9, 15)).collect();
    let cap = rng.usize_range(1, 20);
    F06In { xs, cap }
}

fn f06_sample_edge(rng: &mut TaskRng, variant: usize) -> F06In {
    match variant {
        0 => F06In {
            xs: Vec::new(),
            cap: rng.usize_range(0, 10),
        },
        1 => F06In {
            xs: Vec::new(),
            cap: 0,
        },
        _ => F06In {
            xs: vec![rng.i64_range(-9, 15)],
            cap: 0,
        },
    }
}

fn f06_ys(p: &Prog, xs: &[i64]) -> Vec<i64> {
    let t = p.t;
    let ys: Vec<i64> = match p.xform {
        0 => xs.iter().copied().filter(|&x| x > 0).collect(),
        1 => xs.iter().map(|x| x.wrapping_abs()).collect(),
        2 => xs.iter().map(|&x| x.max(0).min(t)).collect(),
        3 => xs.iter().map(|&x| x.saturating_add(t)).collect(),
        4 => xs.iter().map(|&x| x.wrapping_neg()).collect(),
        5 => xs.iter().step_by(2).copied().collect(),
        6 => xs
            .iter()
            .map(|&x| x.checked_rem_euclid(t).unwrap_or(0))
            .collect(),
        _ => xs.iter().copied().filter(|&x| x <= t).collect(),
    };
    vec_step1b(p.xform2, ys, t)
}

/// Shared `Vec<i64>` Step 1b for `F06` (`F08` uses its own list, see `f08_step1b`).
fn vec_step1b(x2: usize, ys: Vec<i64>, t: i64) -> Vec<i64> {
    let idx = |f: fn(usize, i64) -> i64| -> Vec<i64> {
        ys.iter().enumerate().map(|(i, &y)| f(i, y)).collect()
    };
    match x2 {
        1 => ys[..ys.len().saturating_sub(1)].to_vec(),
        2 => ys.iter().skip(1).copied().collect(),
        3 => idx(|i, y| if i % 2 == 0 { y.wrapping_add(1) } else { y }),
        4 => idx(|i, y| if i % 2 == 1 { y.wrapping_neg() } else { y }),
        5 => idx(|i, y| y.wrapping_add(i as i64)),
        6 => idx(|i, y| y.wrapping_sub(i as i64)),
        7 => ys.iter().copied().chain([t]).collect(),
        8 => ys.iter().map(|&y| y / 2).collect(),
        9 => idx(|i, y| if i % 2 == 1 { y.wrapping_add(1) } else { y }),
        10 => ys.iter().copied().filter(|&y| y % 2 != 0).collect(),
        11 => ys.iter().map(|&y| y ^ 1).collect(),
        _ => ys,
    }
}

/// Emitted Step 1b line for `F06` (empty for `xform2 == 0`).
fn vec_step1b_code(x2: usize, t: i64) -> String {
    let rhs = match x2 {
        1 => "ys[..ys.len().saturating_sub(1)].to_vec()".to_string(),
        2 => "ys.iter().skip(1).copied().collect()".to_string(),
        3 => "ys.iter().enumerate().map(|(i, &y)| if i % 2 == 0 { y + 1 } else { y }).collect()"
            .to_string(),
        4 => "ys.iter().enumerate().map(|(i, &y)| if i % 2 == 1 { -y } else { y }).collect()"
            .to_string(),
        5 => "ys.iter().enumerate().map(|(i, &y)| y + i as i64).collect()".to_string(),
        6 => "ys.iter().enumerate().map(|(i, &y)| y - i as i64).collect()".to_string(),
        7 => format!("ys.iter().copied().chain([{t}]).collect()"),
        8 => "ys.iter().map(|&y| y / 2).collect()".to_string(),
        9 => "ys.iter().enumerate().map(|(i, &y)| if i % 2 == 1 { y + 1 } else { y }).collect()"
            .to_string(),
        10 => "ys.iter().copied().filter(|&y| y % 2 != 0).collect()".to_string(),
        11 => "ys.iter().map(|&y| y ^ 1).collect()".to_string(),
        _ => return String::new(),
    };
    format!("    let ys: Vec<i64> = {rhs};\n")
}

fn f06_lis_ending(ys: &[i64]) -> Vec<i64> {
    let mut out = vec![1i64; ys.len()];
    for i in 0..ys.len() {
        for j in 0..i {
            if ys[j] < ys[i] {
                out[i] = out[i].max(out[j] + 1);
            }
        }
    }
    out
}

fn f06_robber_prefix(ys: &[i64]) -> Vec<i64> {
    let (mut a, mut b) = (0i64, 0i64);
    let mut out = Vec::with_capacity(ys.len());
    for &y in ys {
        let c = b.max(a.wrapping_add(y));
        a = b;
        b = c;
        out.push(b);
    }
    out
}

fn f06_kadane_ending(ys: &[i64]) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::with_capacity(ys.len());
    for (i, &y) in ys.iter().enumerate() {
        let cur = if i == 0 {
            y
        } else {
            y.max(out[i - 1].wrapping_add(y))
        };
        out.push(cur);
    }
    out
}

fn f06_inc_run_ending(ys: &[i64]) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::with_capacity(ys.len());
    for i in 0..ys.len() {
        let run = if i > 0 && ys[i - 1] < ys[i] {
            out[i - 1] + 1
        } else {
            1
        };
        out.push(run);
    }
    out
}

fn f06_coins(ys: &[i64], cap: usize) -> Vec<usize> {
    let mut coins: Vec<usize> = ys
        .iter()
        .filter(|&&y| y >= 1 && y <= cap as i64)
        .map(|&y| y as usize)
        .collect();
    coins.sort_unstable();
    coins.dedup();
    coins
}

fn f06_eval(p: &Prog, inp: &F06In) -> Out {
    let ys = f06_ys(p, &inp.xs);
    let cap = inp.cap;
    if p.sig == 0 {
        let v: i64 = match p.core {
            0 => f06_robber_prefix(&ys).last().copied().unwrap_or(0),
            1 => {
                let mut pos: Vec<i64> = ys.iter().copied().filter(|&y| y > 0).collect();
                pos.sort_unstable_by(|a, b| b.cmp(a));
                pos.iter().take(cap).fold(0i64, |s, &y| s.wrapping_add(y))
            }
            2 => {
                let mut ok = vec![false; cap + 1];
                ok[0] = true;
                for &y in &ys {
                    if y < 1 || y > cap as i64 {
                        continue;
                    }
                    let y = y as usize;
                    for s in (y..=cap).rev() {
                        if ok[s - y] {
                            ok[s] = true;
                        }
                    }
                }
                (0..=cap).rev().find(|&s| ok[s]).unwrap_or(0) as i64
            }
            3 => f06_lis_ending(&ys).iter().copied().max().unwrap_or(0),
            4 => f06_kadane_ending(&ys).iter().copied().max().unwrap_or(0),
            5 => f06_inc_run_ending(&ys).iter().copied().max().unwrap_or(0),
            6 => {
                let mut ways = vec![0i64; cap + 1];
                ways[0] = 1;
                for c in f06_coins(&ys, cap) {
                    for s in c..=cap {
                        ways[s] = ways[s].saturating_add(ways[s - c]);
                    }
                }
                ways[cap]
            }
            _ => {
                let coins = f06_coins(&ys, cap);
                let mut best = vec![i64::MAX; cap + 1];
                best[0] = 0;
                for s in 1..=cap {
                    for &c in &coins {
                        if c <= s && best[s - c] != i64::MAX {
                            best[s] = best[s].min(best[s - c] + 1);
                        }
                    }
                }
                if best[cap] == i64::MAX { -1 } else { best[cap] }
            }
        };
        Out::S(post_apply(p.post, p.c2, v))
    } else {
        let out: Vec<i64> = match p.core {
            0 => f06_robber_prefix(&ys),
            1 => {
                let mut s = 0i64;
                let mut best = i64::MIN;
                let mut out = Vec::with_capacity(ys.len());
                for &y in &ys {
                    s = s.wrapping_add(y);
                    best = best.max(s);
                    out.push(best);
                }
                out
            }
            2 => {
                let mut cnt = 0i64;
                let mut out = Vec::with_capacity(ys.len());
                for &y in &ys {
                    if y <= cap as i64 {
                        cnt += 1;
                    }
                    out.push(cnt);
                }
                out
            }
            3 => f06_lis_ending(&ys),
            4 => {
                let mut m = i64::MIN;
                ys.iter()
                    .map(|&y| {
                        m = m.max(y);
                        m
                    })
                    .collect()
            }
            5 => f06_inc_run_ending(&ys),
            6 => {
                let mut out: Vec<i64> = Vec::with_capacity(ys.len());
                for i in 0..ys.len() {
                    let prev = if i >= 2 { out[i - 2] } else { 0 };
                    out.push(prev.wrapping_add(ys[i]));
                }
                out
            }
            _ => {
                let mut m = i64::MAX;
                ys.iter()
                    .map(|&y| {
                        m = m.min(y);
                        m
                    })
                    .collect()
            }
        };
        Out::V(map_out(out, |x| post_apply(p.post, p.c2, x)))
    }
}

fn f06_fmt_args(inp: &F06In) -> String {
    format!("{}, {}usize", fmt_i64_slice(&inp.xs), inp.cap)
}

fn f06_lookup_cond(inp: &F06In) -> String {
    format!(
        "{} && cap == {}",
        slice_cond("xs", &fmt_i64_slice(&inp.xs), inp.xs.is_empty()),
        inp.cap
    )
}

fn f06_decode(tok: &[i64]) -> Option<F06In> {
    let (&cap, xs) = tok.split_last()?;
    let cap = usize::try_from(cap).ok().filter(|&c| c <= 4096)?;
    Some(F06In {
        xs: xs.to_vec(),
        cap,
    })
}

fn f06_signature(f: &str, sig: usize) -> String {
    format!("pub fn {f}(xs: &[i64], cap: usize) -> {}", ret_ty(sig))
}

fn f06_spec(p: &Prog) -> String {
    let t = p.t;
    let step1 = match p.xform {
        0 => "Step 1a: Let `ys` = the elements of `xs` that are `> 0`, in their original order."
            .to_string(),
        1 => "Step 1a: Let `ys` = `xs` with every element replaced by its absolute value."
            .to_string(),
        2 => {
            format!(
                "Step 1a: Let `ys` = `xs` with every element clamped into the range `[0, {t}]`."
            )
        }
        3 => format!("Step 1a: Let `ys` = `xs` with `{t}` added to every element."),
        4 => "Step 1a: Let `ys` = `xs` with every element negated (`x` becomes `-x`).".to_string(),
        5 => "Step 1a: Let `ys` = the elements of `xs` at even indices `0, 2, 4, ...`, in order."
            .to_string(),
        6 => format!(
            "Step 1a: Let `ys` = `xs` with every element `x` replaced by `x.rem_euclid({t})` (non-negative remainder)."
        ),
        _ => format!(
            "Step 1a: Let `ys` = the elements of `xs` that are `<= {t}`, in their original order."
        ),
    };
    let step1b = match p.xform2 {
        0 => "Step 1b: Leave `ys` unchanged.".to_string(),
        1 => "Step 1b: Remove the last element of `ys` (an empty `ys` stays empty).".to_string(),
        2 => "Step 1b: Remove the first element of `ys` (an empty `ys` stays empty).".to_string(),
        3 => {
            "Step 1b: Add `1` to every element of `ys` at an even index `0, 2, 4, ...`.".to_string()
        }
        4 => "Step 1b: Negate every element of `ys` at an odd index `1, 3, 5, ...`.".to_string(),
        5 => "Step 1b: Add its index to every element of `ys` (`ys[i]` becomes `ys[i] + i`)."
            .to_string(),
        6 => {
            "Step 1b: Subtract its index from every element of `ys` (`ys[i]` becomes `ys[i] - i`)."
                .to_string()
        }
        7 => format!("Step 1b: Append the value `{t}` to the end of `ys`."),
        8 => "Step 1b: Replace every element `y` of `ys` by `y / 2` (integer division truncating toward zero, so `-7 / 2 == -3`).".to_string(),
        9 => "Step 1b: Add `1` to every element of `ys` at an odd index `1, 3, 5, ...`.".to_string(),
        10 => "Step 1b: Keep only the odd elements of `ys` (`y % 2 != 0`, including negative ones), in order.".to_string(),
        _ => "Step 1b: Replace every element `y` of `ys` by `y ^ 1` (bitwise XOR with `1`).".to_string(),
    };
    let step2 = if p.sig == 0 {
        match p.core {
            0 => "Step 2: Let `r` = the maximum sum of elements picked from `ys` such that no two picked elements are adjacent in `ys` (picking nothing is allowed, so `r >= 0`).",
            1 => "Step 2: Let `r` = the maximum sum obtainable by picking at most `cap` elements of `ys` (that is, the sum of the `cap` largest positive elements; `0` if there are none).",
            2 => "Step 2: Let `r` = the largest value `<= cap` that is the sum of some subset of `ys` (each element used at most once; only elements in `1..=cap` can be used; the empty subset gives `0`).",
            3 => "Step 2: Let `r` = the length of the longest strictly increasing subsequence of `ys`.",
            4 => "Step 2: Let `r` = the maximum sum of a non-empty contiguous subarray of `ys` (`0` if `ys` is empty).",
            5 => "Step 2: Let `r` = the length of the longest contiguous run of strictly increasing elements in `ys` (a single element is a run of length `1`).",
            6 => "Step 2: Coin change: using the distinct values of `ys` that lie in `1..=cap` as coin values (each coin value usable any number of times), let `r` = the number of different multisets of coins that sum to exactly `cap` (order does not matter; `r = 1` when `cap == 0`).",
            _ => "Step 2: Coin change: using the distinct values of `ys` that lie in `1..=cap` as coin values (each coin value usable any number of times), let `r` = the minimum number of coins that sum to exactly `cap`, or `-1` if impossible (`r = 0` when `cap == 0`).",
        }
        .to_string()
    } else {
        let body = match p.core {
            0 => {
                "`out[i]` = the maximum sum of elements picked from `ys[0..=i]` with no two picked elements adjacent (picking nothing is allowed, so `out[i] >= 0`)"
            }
            1 => {
                "`out[i]` = the maximum among the prefix sums `ys[0]`, `ys[0] + ys[1]`, ..., `ys[0] + ... + ys[i]`"
            }
            2 => "`out[i]` = how many of `ys[0..=i]` are `<= cap`",
            3 => {
                "`out[i]` = the length of the longest strictly increasing subsequence of `ys` that ends at index `i`"
            }
            4 => "`out[i]` = the maximum of `ys[0..=i]` (running maximum)",
            5 => {
                "`out[i]` = the length of the longest contiguous run of strictly increasing elements of `ys` that ends at index `i`"
            }
            6 => {
                "`out[i]` = `ys[i] + ys[i - 2] + ys[i - 4] + ...` (every second element, going back from index `i` while the index stays `>= 0`)"
            }
            _ => "`out[i]` = the minimum of `ys[0..=i]` (running minimum)",
        };
        format!("Step 2: Build `out` with the same length as `ys`, where {body}.")
    };
    let step3 = if p.sig == 0 {
        step3_scalar(p)
    } else {
        step3_vec(p)
    };
    let edge = if p.sig == 0 {
        "Edge cases: if `ys` is empty, Step 2 uses the rule stated there (empty sums, lengths and maxima are `0`); Step 3 still applies."
    } else {
        "Edge cases: if `ys` is empty return an empty vec."
    };
    spec_text(&[
        "Input: a list of integers `xs` and a limit `cap`.".to_string(),
        step1,
        step1b,
        step2,
        step3,
        edge.to_string(),
    ])
}

const F06_COINS_CODE: &str = "    let mut coins: Vec<usize> = ys
        .iter()
        .filter(|&&y| y >= 1 && y <= cap as i64)
        .map(|&y| y as usize)
        .collect();
    coins.sort_unstable();
    coins.dedup();
";

fn f06_code(p: &Prog, f: &str) -> String {
    let t = p.t;
    let ys = match p.xform {
        0 => "xs.iter().copied().filter(|&x| x > 0).collect()".to_string(),
        1 => "xs.iter().map(|x| x.abs()).collect()".to_string(),
        2 => format!("xs.iter().map(|&x| x.clamp(0, {t})).collect()"),
        3 => format!("xs.iter().map(|&x| x.saturating_add({t})).collect()"),
        4 => "xs.iter().map(|&x| -x).collect()".to_string(),
        5 => "xs.iter().step_by(2).copied().collect()".to_string(),
        6 => format!("xs.iter().map(|&x| x.rem_euclid({t})).collect()"),
        _ => format!("xs.iter().copied().filter(|&x| x <= {t}).collect()"),
    };
    let mut s = format!(
        "{} {{\n    let ys: Vec<i64> = {ys};\n{}",
        f06_signature(f, p.sig),
        vec_step1b_code(p.xform2, t)
    );
    let pe = post_expr(p.post, p.c2);
    if p.sig == 0 {
        s.push_str(match p.core {
            0 => "    let (mut a, mut b) = (0i64, 0i64);\n    for &y in &ys {\n        let c = b.max(a + y);\n        a = b;\n        b = c;\n    }\n    let v = b;\n",
            1 => "    let mut pos: Vec<i64> = ys.iter().copied().filter(|&y| y > 0).collect();\n    pos.sort_unstable_by(|a, b| b.cmp(a));\n    let v: i64 = pos.iter().take(cap).sum();\n",
            2 => "    let mut ok = vec![false; cap + 1];\n    ok[0] = true;\n    for &y in &ys {\n        if y < 1 || y > cap as i64 {\n            continue;\n        }\n        let y = y as usize;\n        for s in (y..=cap).rev() {\n            if ok[s - y] {\n                ok[s] = true;\n            }\n        }\n    }\n    let v = (0..=cap).rev().find(|&s| ok[s]).unwrap_or(0) as i64;\n",
            3 => "    let mut lis = vec![1i64; ys.len()];\n    for i in 0..ys.len() {\n        for j in 0..i {\n            if ys[j] < ys[i] {\n                lis[i] = lis[i].max(lis[j] + 1);\n            }\n        }\n    }\n    let v: i64 = lis.iter().copied().max().unwrap_or(0);\n",
            4 => "    let v: i64 = match ys.split_first() {\n        None => 0,\n        Some((&first, rest)) => {\n            let (mut cur, mut best) = (first, first);\n            for &y in rest {\n                cur = y.max(cur + y);\n                best = best.max(cur);\n            }\n            best\n        }\n    };\n",
            5 => "    let (mut run, mut best) = (0i64, 0i64);\n    for i in 0..ys.len() {\n        run = if i > 0 && ys[i - 1] < ys[i] { run + 1 } else { 1 };\n        best = best.max(run);\n    }\n    let v = best;\n",
            6 => "__COINS__    let mut ways = vec![0i64; cap + 1];\n    ways[0] = 1;\n    for &c in &coins {\n        for s in c..=cap {\n            ways[s] += ways[s - c];\n        }\n    }\n    let v = ways[cap];\n",
            _ => "__COINS__    let mut best = vec![i64::MAX; cap + 1];\n    best[0] = 0;\n    for s in 1..=cap {\n        for &c in &coins {\n            if c <= s && best[s - c] != i64::MAX {\n                best[s] = best[s].min(best[s - c] + 1);\n            }\n        }\n    }\n    let v = if best[cap] == i64::MAX { -1 } else { best[cap] };\n",
        });
        s = s.replace("__COINS__", F06_COINS_CODE);
        s.push_str(&format!("    {pe}\n}}"));
    } else {
        s.push_str(match p.core {
            0 => "    let (mut a, mut b) = (0i64, 0i64);\n    let mut out: Vec<i64> = Vec::with_capacity(ys.len());\n    for &y in &ys {\n        let c = b.max(a + y);\n        a = b;\n        b = c;\n        out.push(b);\n    }\n",
            1 => "    let mut s = 0i64;\n    let mut best = i64::MIN;\n    let mut out: Vec<i64> = Vec::with_capacity(ys.len());\n    for &y in &ys {\n        s += y;\n        best = best.max(s);\n        out.push(best);\n    }\n",
            2 => "    let mut cnt = 0i64;\n    let mut out: Vec<i64> = Vec::with_capacity(ys.len());\n    for &y in &ys {\n        if y <= cap as i64 {\n            cnt += 1;\n        }\n        out.push(cnt);\n    }\n",
            3 => "    let mut out: Vec<i64> = vec![1i64; ys.len()];\n    for i in 0..ys.len() {\n        for j in 0..i {\n            if ys[j] < ys[i] {\n                out[i] = out[i].max(out[j] + 1);\n            }\n        }\n    }\n",
            4 => "    let mut m = i64::MIN;\n    let out: Vec<i64> = ys\n        .iter()\n        .map(|&y| {\n            m = m.max(y);\n            m\n        })\n        .collect();\n",
            5 => "    let mut out: Vec<i64> = Vec::with_capacity(ys.len());\n    for i in 0..ys.len() {\n        let run = if i > 0 && ys[i - 1] < ys[i] { out[i - 1] + 1 } else { 1 };\n        out.push(run);\n    }\n",
            6 => "    let mut out: Vec<i64> = Vec::with_capacity(ys.len());\n    for i in 0..ys.len() {\n        let prev = if i >= 2 { out[i - 2] } else { 0 };\n        out.push(prev + ys[i]);\n    }\n",
            _ => "    let mut m = i64::MAX;\n    let out: Vec<i64> = ys\n        .iter()\n        .map(|&y| {\n            m = m.min(y);\n            m\n        })\n        .collect();\n",
        });
        s.push_str(&final_vec_code(&pe));
    }
    s
}

const F06_DEF: FamDef<F06In> = FamDef {
    fam: W6Family::F06,
    t_range: (3, 12),
    sample_normal: f06_sample_normal,
    sample_edge: f06_sample_edge,
    eval: f06_eval,
    fmt_args: f06_fmt_args,
    lookup_cond: f06_lookup_cond,
    decode: f06_decode,
    signature: f06_signature,
    spec: f06_spec,
    code: f06_code,
};

pub fn gen_f06(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_family(&F06_DEF, split, key, slot_idx, rng)
}

// ===========================================================================
// F07: stack / queue / heap simulations
// ===========================================================================
//
// `core_id % 4` selects the container (stack, queue, max-heap, min-heap) and `core_id / 4` the
// observed quantity (sigA: sum popped / max popped; sigB: popped list / peeked list).

#[derive(Debug, Clone)]
struct F07In {
    ops: Vec<(u8, i64)>,
}

fn f07_sample_normal(rng: &mut TaskRng) -> F07In {
    let len = rng.usize_range(4, 11);
    let ops = (0..len)
        .map(|_| match rng.usize_range(0, 9) {
            0..=4 => (1u8, rng.i64_range(-9, 20)),
            5..=7 => (2u8, 0),
            _ => (3u8, 0),
        })
        .collect();
    F07In { ops }
}

fn f07_sample_edge(rng: &mut TaskRng, variant: usize) -> F07In {
    match variant {
        0 => F07In { ops: Vec::new() },
        1 => F07In {
            ops: vec![(2, 0), (3, 0), (2, 0)],
        },
        _ => F07In {
            ops: vec![(1, rng.i64_range(-9, 20)), (3, 0), (2, 0)],
        },
    }
}

enum Cont {
    Stack(Vec<i64>),
    Queue(VecDeque<i64>),
    MaxHeap(BinaryHeap<i64>),
    MinHeap(BinaryHeap<Reverse<i64>>),
}

impl Cont {
    fn new(kind: usize) -> Self {
        match kind {
            0 => Cont::Stack(Vec::new()),
            1 => Cont::Queue(VecDeque::new()),
            2 => Cont::MaxHeap(BinaryHeap::new()),
            _ => Cont::MinHeap(BinaryHeap::new()),
        }
    }
    fn push(&mut self, x: i64) {
        match self {
            Cont::Stack(c) => c.push(x),
            Cont::Queue(c) => c.push_back(x),
            Cont::MaxHeap(c) => c.push(x),
            Cont::MinHeap(c) => c.push(Reverse(x)),
        }
    }
    fn pop(&mut self) -> Option<i64> {
        match self {
            Cont::Stack(c) => c.pop(),
            Cont::Queue(c) => c.pop_front(),
            Cont::MaxHeap(c) => c.pop(),
            Cont::MinHeap(c) => c.pop().map(|r| r.0),
        }
    }
    fn peek(&self) -> Option<i64> {
        match self {
            Cont::Stack(c) => c.last().copied(),
            Cont::Queue(c) => c.front().copied(),
            Cont::MaxHeap(c) => c.peek().copied(),
            Cont::MinHeap(c) => c.peek().map(|r| r.0),
        }
    }
}

/// Step 1b: 1-line rewrite of the op list (applied before simulating).
fn f07_step1b(x2: usize, ops: &[(u8, i64)]) -> Vec<(u8, i64)> {
    match x2 {
        1 => ops.iter().rev().copied().collect(),
        2 => ops
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 2)
            .map(|(_, &o)| o)
            .collect(),
        3 => ops.iter().skip(1).copied().collect(),
        4 => ops.iter().chain(ops.iter()).copied().collect(),
        5 => ops
            .iter()
            .map(|&(op, val)| match op {
                2 => (3, val),
                3 => (2, val),
                _ => (op, val),
            })
            .collect(),
        6 => ops
            .iter()
            .filter(|o| o.0 == 1)
            .chain(ops.iter().filter(|o| o.0 != 1))
            .copied()
            .collect(),
        7 => ops
            .chunks(2)
            .flat_map(|c| c.iter().rev())
            .copied()
            .collect(),
        8 => ops[..ops.len().saturating_sub(1)].to_vec(),
        9 => ops.iter().step_by(2).copied().collect(),
        10 => ops.iter().skip(1).step_by(2).copied().collect(),
        11 => ops.iter().skip(2).copied().collect(),
        _ => ops.to_vec(),
    }
}

fn f07_eval(p: &Prog, inp: &F07In) -> Out {
    let t = p.t;
    let mut c = Cont::new(p.core % 4);
    let mut popped = Vec::new();
    let mut peeks = Vec::new();
    for &(op, val) in &f07_step1b(p.xform2, &inp.ops) {
        match op {
            1 => match p.xform {
                0 => c.push(val),
                1 => {
                    if val >= 0 {
                        c.push(val);
                    }
                }
                2 => c.push(val.max(-t).min(t)),
                3 => c.push(val.saturating_add(t)),
                4 => c.push(val.wrapping_abs()),
                5 => c.push(val.checked_rem_euclid(t).unwrap_or(0)),
                6 => {
                    if val <= t {
                        c.push(val);
                    }
                }
                _ => {
                    c.push(val);
                    c.push(val);
                }
            },
            2 => {
                if let Some(x) = c.pop() {
                    popped.push(x);
                }
            }
            3 => peeks.push(c.peek().unwrap_or(0)),
            _ => {}
        }
    }
    let second = p.core >= 4;
    if p.sig == 0 {
        let v = if second {
            popped.iter().copied().max().unwrap_or(0)
        } else {
            popped.iter().fold(0i64, |s, &x| s.wrapping_add(x))
        };
        Out::S(post_apply(p.post, p.c2, v))
    } else {
        let out = if second { peeks } else { popped };
        Out::V(map_out(out, |x| post_apply(p.post, p.c2, x)))
    }
}

fn f07_fmt_args(inp: &F07In) -> String {
    fmt_ops(&inp.ops)
}

fn f07_lookup_cond(inp: &F07In) -> String {
    slice_cond("ops", &fmt_ops(&inp.ops), inp.ops.is_empty())
}

fn f07_decode(tok: &[i64]) -> Option<F07In> {
    if !tok.len().is_multiple_of(2) {
        return None;
    }
    let mut ops = Vec::with_capacity(tok.len() / 2);
    for c in tok.chunks(2) {
        ops.push((u8::try_from(c[0]).ok()?, c[1]));
    }
    Some(F07In { ops })
}

fn f07_signature(f: &str, sig: usize) -> String {
    format!("pub fn {f}(ops: &[(u8, i64)]) -> {}", ret_ty(sig))
}

fn f07_spec(p: &Prog) -> String {
    let t = p.t;
    let step1 = match p.xform {
        0 => "Step 1a (push values): every push op pushes `val` exactly as given.".to_string(),
        1 => "Step 1a (push values): a push op whose `val` is negative is ignored (pushes nothing); other push ops push `val`.".to_string(),
        2 => format!("Step 1a (push values): every push op pushes `val` clamped into the range `[-{t}, {t}]`."),
        3 => format!("Step 1a (push values): every push op pushes `val + {t}` instead of `val`."),
        4 => "Step 1a (push values): every push op pushes the absolute value of `val`.".to_string(),
        5 => format!("Step 1a (push values): every push op pushes `val.rem_euclid({t})` (non-negative remainder) instead of `val`."),
        6 => format!("Step 1a (push values): a push op whose `val` is greater than `{t}` is ignored (pushes nothing); other push ops push `val`."),
        _ => "Step 1a (push values): every push op pushes `val` twice (two copies, one after the other).".to_string(),
    };
    let step1b = match p.xform2 {
        0 => "Step 1b (op order): simulate the ops exactly in the given order.",
        1 => "Step 1b (op order): simulate the ops in reverse order (last op first).",
        2 => "Step 1b (op order): skip every op whose index `i` in `ops` has `i % 3 == 2` (indices `2, 5, 8, ...`); simulate the other ops in order.",
        3 => "Step 1b (op order): skip the first op; simulate the other ops in order.",
        4 => "Step 1b (op order): simulate the whole `ops` list twice in a row on the same container (all ops in order, then all ops in order again).",
        5 => "Step 1b (op order): swap the meaning of op codes 2 and 3 (every `op == 2` peeks and every `op == 3` pops); simulate in order.",
        6 => "Step 1b (op order): first simulate all push ops (`op == 1`) in their original order, then all the other ops in their original order.",
        7 => "Step 1b (op order): swap every pair of neighbouring ops (`ops[0]` with `ops[1]`, `ops[2]` with `ops[3]`, ...; a final unpaired op stays last), then simulate in that order.",
        8 => "Step 1b (op order): skip the last op; simulate the other ops in order.",
        9 => "Step 1b (op order): keep only the ops at even indices `0, 2, 4, ...`; simulate them in order.",
        10 => "Step 1b (op order): keep only the ops at odd indices `1, 3, 5, ...`; simulate them in order.",
        _ => "Step 1b (op order): skip the first two ops; simulate the remaining ops in order.",
    }
    .to_string();
    let container = match p.core % 4 {
        0 => "a LIFO stack (pop/peek use the most recently pushed element)",
        1 => "a FIFO queue (pop/peek use the oldest element)",
        2 => "a max-heap (pop/peek use the largest element)",
        _ => "a min-heap (pop/peek use the smallest element)",
    };
    let measure = match (p.sig, p.core >= 4) {
        (0, false) => {
            "Let `r` = the sum of all successfully popped values (`0` if nothing was popped)."
        }
        (0, true) => "Let `r` = the largest value ever popped (`0` if nothing was popped).",
        (_, false) => "Let `out` = every successfully popped value, in pop order.",
        (_, true) => {
            "Let `out` = for each `op == 3`, the peeked value (`0` if the container is empty at that moment), in order."
        }
    };
    let step3 = if p.sig == 0 {
        step3_scalar(p)
    } else {
        step3_vec(p)
    };
    let edge = if p.sig == 0 {
        "Edge cases: if `ops` is empty then `r = 0` (Step 3 still applies)."
    } else {
        "Edge cases: if nothing is recorded, return an empty vec."
    };
    spec_text(&[
        "Input: a list of ops `(op, val)`: `op == 1` pushes a value; `op == 2` pops one element (no effect if the container is empty); `op == 3` peeks at the element that would be popped next without removing it; any other `op` is ignored. For pops and peeks `val` is unused.".to_string(),
        step1,
        step1b,
        format!("Step 2: Simulate the ops (in the order given by Step 1b) on {container}. {measure}"),
        step3,
        edge.to_string(),
    ])
}

fn f07_code(p: &Prog, f: &str) -> String {
    let t = p.t;
    let (init, push_tpl, pop, peek) = match p.core % 4 {
        0 => (
            "let mut c: Vec<i64> = Vec::new();",
            "c.push(X)",
            "c.pop()",
            "c.last().copied()",
        ),
        1 => (
            "let mut c: std::collections::VecDeque<i64> = std::collections::VecDeque::new();",
            "c.push_back(X)",
            "c.pop_front()",
            "c.front().copied()",
        ),
        2 => (
            "let mut c: std::collections::BinaryHeap<i64> = std::collections::BinaryHeap::new();",
            "c.push(X)",
            "c.pop()",
            "c.peek().copied()",
        ),
        _ => (
            "let mut c: std::collections::BinaryHeap<std::cmp::Reverse<i64>> =\n        std::collections::BinaryHeap::new();",
            "c.push(std::cmp::Reverse(X))",
            "c.pop().map(|r| r.0)",
            "c.peek().map(|r| r.0)",
        ),
    };
    let push = |x: &str| push_tpl.replace('X', x);
    let push_arm = match p.xform {
        0 => format!("1 => {},", push("val")),
        1 => format!(
            "1 => {{\n                if val >= 0 {{\n                    {};\n                }}\n            }}",
            push("val")
        ),
        2 => format!("1 => {},", push(&format!("val.clamp(-{t}, {t})"))),
        3 => format!("1 => {},", push(&format!("val.saturating_add({t})"))),
        4 => format!("1 => {},", push("val.abs()")),
        5 => format!("1 => {},", push(&format!("val.rem_euclid({t})"))),
        6 => format!(
            "1 => {{\n                if val <= {t} {{\n                    {};\n                }}\n            }}",
            push("val")
        ),
        _ => format!(
            "1 => {{\n                {};\n                {};\n            }}",
            push("val"),
            push("val")
        ),
    };
    let second = p.core >= 4;
    let (meas_init, pop_arm, peek_arm, fin) = match (p.sig, second) {
        (0, false) => (
            "    let mut v = 0i64;\n".to_string(),
            format!(
                "2 => {{\n                if let Some(x) = {pop} {{\n                    v += x;\n                }}\n            }}"
            ),
            String::new(),
            String::new(),
        ),
        (0, true) => (
            "    let mut best: Option<i64> = None;\n".to_string(),
            format!(
                "2 => {{\n                if let Some(x) = {pop} {{\n                    best = Some(best.map_or(x, |b| b.max(x)));\n                }}\n            }}"
            ),
            String::new(),
            "    let v = best.unwrap_or(0);\n".to_string(),
        ),
        (_, false) => (
            "    let mut out: Vec<i64> = Vec::new();\n".to_string(),
            format!(
                "2 => {{\n                if let Some(x) = {pop} {{\n                    out.push(x);\n                }}\n            }}"
            ),
            String::new(),
            String::new(),
        ),
        (_, true) => (
            "    let mut out: Vec<i64> = Vec::new();\n".to_string(),
            format!("2 => {{\n                let _ = {pop};\n            }}"),
            format!("            3 => out.push({peek}.unwrap_or(0)),\n"),
            String::new(),
        ),
    };
    let pe = post_expr(p.post, p.c2);
    let reorder = match p.xform2 {
        1 => "ops.iter().rev().copied().collect()",
        2 => {
            "ops\n        .iter()\n        .enumerate()\n        .filter(|(i, _)| i % 3 != 2)\n        .map(|(_, &o)| o)\n        .collect()"
        }
        3 => "ops.iter().skip(1).copied().collect()",
        4 => "ops.iter().chain(ops.iter()).copied().collect()",
        5 => {
            "ops\n        .iter()\n        .map(|&(op, val)| match op {\n            2 => (3, val),\n            3 => (2, val),\n            _ => (op, val),\n        })\n        .collect()"
        }
        6 => {
            "ops\n        .iter()\n        .filter(|o| o.0 == 1)\n        .chain(ops.iter().filter(|o| o.0 != 1))\n        .copied()\n        .collect()"
        }
        7 => "ops.chunks(2).flat_map(|c| c.iter().rev()).copied().collect()",
        8 => "ops[..ops.len().saturating_sub(1)].to_vec()",
        9 => "ops.iter().step_by(2).copied().collect()",
        10 => "ops.iter().skip(1).step_by(2).copied().collect()",
        11 => "ops.iter().skip(2).copied().collect()",
        _ => "",
    };
    let reorder = if reorder.is_empty() {
        String::new()
    } else {
        format!("    let ops: Vec<(u8, i64)> = {reorder};\n")
    };
    let mut s = format!(
        "{} {{\n{reorder}    {init}\n{meas_init}    for &(op, val) in ops.iter() {{\n        match op {{\n            {push_arm}\n            {pop_arm}\n{peek_arm}            _ => {{}}\n        }}\n    }}\n{fin}",
        f07_signature(f, p.sig)
    );
    if p.sig == 0 {
        s.push_str(&format!("    {pe}\n}}"));
    } else {
        s.push_str(&final_vec_code(&pe));
    }
    s
}

const F07_DEF: FamDef<F07In> = FamDef {
    fam: W6Family::F07,
    t_range: (3, 12),
    sample_normal: f07_sample_normal,
    sample_edge: f07_sample_edge,
    eval: f07_eval,
    fmt_args: f07_fmt_args,
    lookup_cond: f07_lookup_cond,
    decode: f07_decode,
    signature: f07_signature,
    spec: f07_spec,
    code: f07_code,
};

pub fn gen_f07(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_family(&F07_DEF, split, key, slot_idx, rng)
}

// ===========================================================================
// F08: number theory, polynomials & modular arithmetic
// ===========================================================================

#[derive(Debug, Clone)]
struct F08In {
    xs: Vec<i64>,
    m: i64,
}

fn f08_random_xs(rng: &mut TaskRng) -> Vec<i64> {
    let len = rng.usize_range(2, 7);
    (0..len).map(|_| rng.i64_range(-20, 40)).collect()
}

fn f08_sample_normal(rng: &mut TaskRng) -> F08In {
    let xs = f08_random_xs(rng);
    let m = rng.i64_range(2, 30);
    F08In { xs, m }
}

fn f08_sample_edge(rng: &mut TaskRng, variant: usize) -> F08In {
    match variant {
        0 => F08In {
            xs: f08_random_xs(rng),
            m: 0,
        },
        1 => F08In {
            xs: f08_random_xs(rng),
            m: -rng.i64_range(1, 5),
        },
        _ => F08In {
            xs: Vec::new(),
            m: rng.i64_range(2, 30),
        },
    }
}

fn gcd_i64(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.wrapping_abs(), b.wrapping_abs());
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn is_prime_i64(x: i64) -> bool {
    if x < 2 {
        return false;
    }
    let mut d = 2i64;
    while d * d <= x {
        if x % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

fn digit_sum(y: i64) -> i64 {
    let mut a = y.wrapping_abs();
    let mut d = 0i64;
    while a > 0 {
        d += a % 10;
        a /= 10;
    }
    d
}

fn divisor_count(y: i64) -> i64 {
    let a = y.wrapping_abs();
    if a <= 0 {
        return 0;
    }
    (1..=a).filter(|d| a % d == 0).count() as i64
}

fn f08_step1b(x2: usize, ys: Vec<i64>) -> Vec<i64> {
    match x2 {
        1 => ys.iter().step_by(2).copied().collect(),
        2 => ys.iter().skip(1).copied().collect(),
        3 => ys[..ys.len().saturating_sub(1)].to_vec(),
        4 => ys
            .iter()
            .enumerate()
            .map(|(i, &y)| y.wrapping_add(i as i64))
            .collect(),
        5 => ys.iter().map(|&y| y.rem_euclid(10)).collect(),
        6 => ys.iter().map(|&y| y / 2).collect(),
        7 => ys
            .iter()
            .enumerate()
            .map(|(i, &y)| y.wrapping_sub(i as i64))
            .collect(),
        8 => ys.iter().skip(1).step_by(2).copied().collect(),
        9 => ys
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 2)
            .map(|(_, &y)| y)
            .collect(),
        10 => ys
            .iter()
            .enumerate()
            .map(|(i, &y)| if i % 2 == 0 { y.wrapping_add(1) } else { y })
            .collect(),
        11 => ys
            .iter()
            .map(|&y| y.wrapping_mul(2).wrapping_add(1))
            .collect(),
        _ => ys,
    }
}

/// Emitted Step 1b line for `F08` (empty for `xform2 == 0`).
fn f08_step1b_code(x2: usize) -> String {
    let rhs = match x2 {
        1 => "ys.iter().step_by(2).copied().collect()",
        2 => "ys.iter().skip(1).copied().collect()",
        3 => "ys[..ys.len().saturating_sub(1)].to_vec()",
        4 => "ys.iter().enumerate().map(|(i, &y)| y + i as i64).collect()",
        5 => "ys.iter().map(|&y| y.rem_euclid(10)).collect()",
        6 => "ys.iter().map(|&y| y / 2).collect()",
        7 => "ys.iter().enumerate().map(|(i, &y)| y - i as i64).collect()",
        8 => "ys.iter().skip(1).step_by(2).copied().collect()",
        9 => "ys.iter().enumerate().filter(|(i, _)| i % 3 != 2).map(|(_, &y)| y).collect()",
        10 => "ys.iter().enumerate().map(|(i, &y)| if i % 2 == 0 { y + 1 } else { y }).collect()",
        11 => "ys.iter().map(|&y| y * 2 + 1).collect()",
        _ => return String::new(),
    };
    format!("    let ys: Vec<i64> = {rhs};\n")
}

fn f08_eval(p: &Prog, inp: &F08In) -> Out {
    let m = inp.m;
    if m <= 0 {
        return if p.sig == 0 {
            Out::S(0)
        } else {
            Out::V(Vec::new())
        };
    }
    let t = p.t;
    let ys: Vec<i64> = match p.xform {
        0 => inp.xs.iter().map(|x| x.wrapping_abs()).collect(),
        1 => inp.xs.iter().copied().filter(|&x| x > 0).collect(),
        2 => inp.xs.iter().copied().filter(|&x| x % 2 != 0).collect(),
        3 => inp.xs.iter().map(|&x| x.wrapping_add(t)).collect(),
        4 => inp.xs.iter().copied().filter(|&x| x % 2 == 0).collect(),
        5 => inp.xs.iter().map(|&x| x.wrapping_sub(t)).collect(),
        6 => inp.xs.iter().copied().filter(|&x| x >= t).collect(),
        _ => inp.xs.iter().map(|&x| x.min(t)).collect(),
    };
    let ys = f08_step1b(p.xform2, ys);
    if p.sig == 0 {
        let v = match p.core {
            0 => ys.iter().fold(0i64, |g, &y| gcd_i64(g, y)),
            1 => ys.iter().fold(0i64, |acc, &y| {
                acc.wrapping_mul(p.c2).wrapping_add(y).rem_euclid(m)
            }),
            2 => ys
                .iter()
                .fold(0i64, |s, &y| {
                    let r = y.rem_euclid(m);
                    s.wrapping_add(r.wrapping_mul(r))
                })
                .rem_euclid(m),
            3 => ys.iter().filter(|&&y| is_prime_i64(y)).count() as i64,
            4 => ys
                .iter()
                .fold(1i64, |acc, &y| acc.wrapping_mul(y).rem_euclid(m))
                .rem_euclid(m),
            5 => ys.iter().filter(|&&y| y.rem_euclid(m) == 0).count() as i64,
            6 => ys.iter().fold(0i64, |s, &y| s.wrapping_add(digit_sum(y))),
            _ => {
                let mut seen: Vec<i64> = ys.iter().map(|&y| y.rem_euclid(m)).collect();
                seen.sort_unstable();
                seen.dedup();
                seen.len() as i64
            }
        };
        Out::S(post_apply(p.post, p.c2, v))
    } else {
        let out: Vec<i64> = match p.core {
            0 => {
                let mut s = 0i64;
                ys.iter()
                    .map(|&y| {
                        s = s.wrapping_add(y).rem_euclid(m);
                        s
                    })
                    .collect()
            }
            1 => ys
                .iter()
                .map(|&y| y.wrapping_mul(y).rem_euclid(m))
                .collect(),
            2 => ys.iter().map(|&y| digit_sum(y)).collect(),
            3 => ys.iter().copied().filter(|&y| gcd_i64(y, m) == 1).collect(),
            4 => ys.iter().map(|&y| y.rem_euclid(m)).collect(),
            5 => ys.iter().map(|&y| gcd_i64(y, m)).collect(),
            6 => ys.iter().map(|&y| divisor_count(y)).collect(),
            _ => {
                let mut prod = 1i64;
                ys.iter()
                    .map(|&y| {
                        prod = prod.wrapping_mul(y).rem_euclid(m);
                        prod
                    })
                    .collect()
            }
        };
        Out::V(map_out(out, |x| post_apply(p.post, p.c2, x)))
    }
}

fn f08_fmt_args(inp: &F08In) -> String {
    format!("{}, {}i64", fmt_i64_slice(&inp.xs), inp.m)
}

fn f08_lookup_cond(inp: &F08In) -> String {
    format!(
        "{} && m == {}",
        slice_cond("xs", &fmt_i64_slice(&inp.xs), inp.xs.is_empty()),
        inp.m
    )
}

fn f08_decode(tok: &[i64]) -> Option<F08In> {
    let (&m, xs) = tok.split_last()?;
    Some(F08In { xs: xs.to_vec(), m })
}

fn f08_signature(f: &str, sig: usize) -> String {
    format!("pub fn {f}(xs: &[i64], m: i64) -> {}", ret_ty(sig))
}

fn f08_spec(p: &Prog) -> String {
    let t = p.t;
    let c = p.c2;
    let step1 = match p.xform {
        0 => "Step 1a: Let `ys` = `xs` with every element replaced by its absolute value.".to_string(),
        1 => "Step 1a: Let `ys` = the elements of `xs` that are `> 0`, in their original order.".to_string(),
        2 => "Step 1a: Let `ys` = the odd elements of `xs` (`x % 2 != 0`, including negative ones), in their original order.".to_string(),
        3 => format!("Step 1a: Let `ys` = `xs` with `{t}` added to every element."),
        4 => "Step 1a: Let `ys` = the even elements of `xs` (`x % 2 == 0`, including negative ones and `0`), in their original order.".to_string(),
        5 => format!("Step 1a: Let `ys` = `xs` with `{t}` subtracted from every element."),
        6 => format!("Step 1a: Let `ys` = the elements of `xs` that are `>= {t}`, in their original order."),
        _ => format!("Step 1a: Let `ys` = `xs` with every element `x` replaced by `min(x, {t})`."),
    };
    let step1b = match p.xform2 {
        0 => "Step 1b: Leave `ys` unchanged.",
        1 => "Step 1b: Keep only the elements of `ys` at even indices `0, 2, 4, ...`, in order.",
        2 => "Step 1b: Remove the first element of `ys` (an empty `ys` stays empty).",
        3 => "Step 1b: Remove the last element of `ys` (an empty `ys` stays empty).",
        4 => "Step 1b: Add its index to every element of `ys` (`ys[i]` becomes `ys[i] + i`).",
        5 => "Step 1b: Replace every element `y` of `ys` by `y.rem_euclid(10)` (its non-negative remainder mod 10).",
        6 => "Step 1b: Replace every element `y` of `ys` by `y / 2` (integer division truncating toward zero, so `-7 / 2 == -3`).",
        7 => "Step 1b: Subtract its index from every element of `ys` (`ys[i]` becomes `ys[i] - i`).",
        8 => "Step 1b: Keep only the elements of `ys` at odd indices `1, 3, 5, ...`, in order.",
        9 => "Step 1b: Remove every element of `ys` at an index `i` with `i % 3 == 2` (indices `2, 5, 8, ...`), keeping the rest in order.",
        10 => "Step 1b: Add `1` to every element of `ys` at an even index `0, 2, 4, ...`.",
        _ => "Step 1b: Replace every element `y` of `ys` by `y * 2 + 1`.",
    }
    .to_string();
    let step2 = if p.sig == 0 {
        match p.core {
            0 => "Step 2: Let `r` = the GCD of the absolute values of all elements of `ys` (`gcd(0, x) = x`, so `r = 0` when `ys` is empty or all zero).".to_string(),
            1 => format!("Step 2: Horner evaluation: start with `acc = 0`; for each `y` of `ys` in order set `acc = (acc * {c} + y).rem_euclid(m)`; let `r = acc`."),
            2 => "Step 2: Let `r` = (the sum over all `y` in `ys` of `y.rem_euclid(m) * y.rem_euclid(m)`), then reduced with `.rem_euclid(m)`.".to_string(),
            3 => "Step 2: Let `r` = how many elements of `ys` are prime (an integer `>= 2` whose only divisors are 1 and itself).".to_string(),
            4 => "Step 2: Product mod `m`: start with `acc = 1`; for each `y` of `ys` in order set `acc = (acc * y).rem_euclid(m)`; let `r = acc.rem_euclid(m)`.".to_string(),
            5 => "Step 2: Let `r` = how many elements `y` of `ys` are divisible by `m` (`y.rem_euclid(m) == 0`).".to_string(),
            6 => "Step 2: Let `r` = the total of the decimal digit sums of `|y|` over all elements `y` of `ys`.".to_string(),
            _ => "Step 2: Let `r` = the number of distinct values among `y.rem_euclid(m)` for `y` in `ys`.".to_string(),
        }
    } else {
        match p.core {
            0 => "Step 2: Running sums mod `m`: start with `s = 0`; for each `y` of `ys` in order set `s = (s + y).rem_euclid(m)` and append `s` to `out`.",
            1 => "Step 2: Let `out[i] = (ys[i] * ys[i]).rem_euclid(m)` for every index `i`.",
            2 => "Step 2: Let `out[i]` = the sum of the decimal digits of `|ys[i]|` for every index `i`.",
            3 => "Step 2: Let `out` = the elements `y` of `ys` (in order) with `gcd(|y|, m) == 1` (note `gcd(0, m) = m`).",
            4 => "Step 2: Let `out[i] = ys[i].rem_euclid(m)` for every index `i`.",
            5 => "Step 2: Let `out[i] = gcd(|ys[i]|, m)` for every index `i` (note `gcd(0, m) = m`).",
            6 => "Step 2: Let `out[i]` = the number of positive divisors of `|ys[i]|` for every index `i` (`0` when `ys[i] == 0`).",
            _ => "Step 2: Running products mod `m`: start with `p = 1`; for each `y` of `ys` in order set `p = (p * y).rem_euclid(m)` and append `p` to `out`.",
        }
        .to_string()
    };
    let step3 = if p.sig == 0 {
        step3_scalar(p)
    } else {
        step3_vec(p)
    };
    let edge = if p.sig == 0 {
        "Edge cases: if `m <= 0` return `0` immediately (skip all steps). If `ys` is empty, Step 2 uses the starting values stated there; Step 3 still applies."
    } else {
        "Edge cases: if `m <= 0` return an empty vec immediately. If `ys` is empty return an empty vec."
    };
    spec_text(&[
        "Input: a list of integers `xs` and a modulus `m`.".to_string(),
        step1,
        step1b,
        step2,
        step3,
        edge.to_string(),
    ])
}

const F08_GCD_CODE: &str = "    fn gcd(a: i64, b: i64) -> i64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
";

const F08_PRIME_CODE: &str = "    fn is_prime(x: i64) -> bool {
        if x < 2 {
            return false;
        }
        let mut d = 2;
        while d * d <= x {
            if x % d == 0 {
                return false;
            }
            d += 1;
        }
        true
    }
";

const F08_DIGITS_CODE: &str = "    fn digit_sum(y: i64) -> i64 {
        let mut a = y.abs();
        let mut d = 0;
        while a > 0 {
            d += a % 10;
            a /= 10;
        }
        d
    }
";

fn f08_code(p: &Prog, f: &str) -> String {
    let t = p.t;
    let c = p.c2;
    let mut s = format!("{} {{\n", f08_signature(f, p.sig));
    s.push_str(if p.sig == 0 {
        "    if m <= 0 {\n        return 0;\n    }\n"
    } else {
        "    if m <= 0 {\n        return Vec::new();\n    }\n"
    });
    let needs_gcd = (p.sig == 0 && p.core == 0) || (p.sig == 1 && (p.core == 3 || p.core == 5));
    if needs_gcd {
        s.push_str(F08_GCD_CODE);
    }
    if p.sig == 0 && p.core == 3 {
        s.push_str(F08_PRIME_CODE);
    }
    if (p.sig == 0 && p.core == 6) || (p.sig == 1 && p.core == 2) {
        s.push_str(F08_DIGITS_CODE);
    }
    let ys = match p.xform {
        0 => "xs.iter().map(|x| x.abs()).collect()".to_string(),
        1 => "xs.iter().copied().filter(|&x| x > 0).collect()".to_string(),
        2 => "xs.iter().copied().filter(|&x| x % 2 != 0).collect()".to_string(),
        3 => format!("xs.iter().map(|&x| x + {t}).collect()"),
        4 => "xs.iter().copied().filter(|&x| x % 2 == 0).collect()".to_string(),
        5 => format!("xs.iter().map(|&x| x - {t}).collect()"),
        6 => format!("xs.iter().copied().filter(|&x| x >= {t}).collect()"),
        _ => format!("xs.iter().map(|&x| x.min({t})).collect()"),
    };
    s.push_str(&format!("    let ys: Vec<i64> = {ys};\n"));
    s.push_str(&f08_step1b_code(p.xform2));
    let pe = post_expr(p.post, p.c2);
    if p.sig == 0 {
        s.push_str(&match p.core {
            0 => "    let v = ys.iter().fold(0i64, |g, &y| gcd(g, y.abs()));\n".to_string(),
            1 => format!("    let v = ys.iter().fold(0i64, |acc, &y| (acc * {c} + y).rem_euclid(m));\n"),
            2 => "    let v = ys\n        .iter()\n        .map(|&y| {\n            let r = y.rem_euclid(m);\n            r * r\n        })\n        .sum::<i64>()\n        .rem_euclid(m);\n".to_string(),
            3 => "    let v = ys.iter().filter(|&&y| is_prime(y)).count() as i64;\n".to_string(),
            4 => "    let v = ys\n        .iter()\n        .fold(1i64, |acc, &y| (acc * y).rem_euclid(m))\n        .rem_euclid(m);\n".to_string(),
            5 => "    let v = ys.iter().filter(|&&y| y.rem_euclid(m) == 0).count() as i64;\n".to_string(),
            6 => "    let v: i64 = ys.iter().map(|&y| digit_sum(y)).sum();\n".to_string(),
            _ => "    let mut seen: Vec<i64> = ys.iter().map(|&y| y.rem_euclid(m)).collect();\n    seen.sort_unstable();\n    seen.dedup();\n    let v = seen.len() as i64;\n".to_string(),
        });
        s.push_str(&format!("    {pe}\n}}"));
    } else {
        s.push_str(match p.core {
            0 => "    let mut s = 0i64;\n    let out: Vec<i64> = ys\n        .iter()\n        .map(|&y| {\n            s = (s + y).rem_euclid(m);\n            s\n        })\n        .collect();\n",
            1 => "    let out: Vec<i64> = ys.iter().map(|&y| (y * y).rem_euclid(m)).collect();\n",
            2 => "    let out: Vec<i64> = ys.iter().map(|&y| digit_sum(y)).collect();\n",
            3 => "    let out: Vec<i64> = ys.iter().copied().filter(|&y| gcd(y.abs(), m) == 1).collect();\n",
            4 => "    let out: Vec<i64> = ys.iter().map(|&y| y.rem_euclid(m)).collect();\n",
            5 => "    let out: Vec<i64> = ys.iter().map(|&y| gcd(y.abs(), m)).collect();\n",
            6 => "    let out: Vec<i64> = ys\n        .iter()\n        .map(|&y| {\n            let a = y.abs();\n            (1..=a).filter(|d| a % d == 0).count() as i64\n        })\n        .collect();\n",
            _ => "    let mut prod = 1i64;\n    let out: Vec<i64> = ys\n        .iter()\n        .map(|&y| {\n            prod = (prod * y).rem_euclid(m);\n            prod\n        })\n        .collect();\n",
        });
        s.push_str(&final_vec_code(&pe));
    }
    s
}

const F08_DEF: FamDef<F08In> = FamDef {
    fam: W6Family::F08,
    t_range: (2, 12),
    sample_normal: f08_sample_normal,
    sample_edge: f08_sample_edge,
    eval: f08_eval,
    fmt_args: f08_fmt_args,
    lookup_cond: f08_lookup_cond,
    decode: f08_decode,
    signature: f08_signature,
    spec: f08_spec,
    code: f08_code,
};

pub fn gen_f08(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_family(&F08_DEF, split, key, slot_idx, rng)
}

// ===========================================================================
// arm_0d: role-known, literal-bound, B-bounded enumerator
// ===========================================================================

/// Strict `arm_0d` kill-control. Uses only `(family, sig_class, prompt_literals, public examples)`
/// (never `struct_key`, `template_id`, or `reference_code`): binds the literals in role order
/// (`t = prompt_literals[0]`, `c2 = prompt_literals[1]`), walks the `7,680`
/// `(xform, xform2, core, post)` programs in a fixed pseudo-random permutation that depends only on
/// `(family, sig)`, tests at most `budget` candidates against all public examples, and returns the
/// emitted (unfenced) Rust of the first candidate that matches all of them.
pub fn arm_0d_select(task: &W7Task, budget: usize) -> Option<String> {
    match task.family {
        W6Family::F05 => arm_0d_family(&F05_DEF, task, budget),
        W6Family::F06 => arm_0d_family(&F06_DEF, task, budget),
        W6Family::F07 => arm_0d_family(&F07_DEF, task, budget),
        W6Family::F08 => arm_0d_family(&F08_DEF, task, budget),
        _ => None,
    }
}

/// Honest public-only white-box factorized `arm_0d` solver. Same inputs as [`arm_0d_select`]
/// (never `struct_key`, `template_id`, or `reference_code`). It charges `W7B_N_POST = 10` budget
/// units to identifying the finalizer jointly (each inner candidate is checked against all `10`
/// finalizers at once), then walks the first `budget - 10` of the `768` inner
/// `(xform, xform2, core)` programs in a fixed pseudo-random permutation that depends only on
/// `(family, sig)`, returning the emitted Rust of the first `(inner, post)` pair that matches every
/// public example. `B = 128` covers `118 / 768 = 15.4%` of the inner space.
pub fn arm_0d_fact_select(task: &W7Task, budget: usize) -> Option<String> {
    match task.family {
        W6Family::F05 => arm_0d_fact_family(&F05_DEF, task, budget),
        W6Family::F06 => arm_0d_fact_family(&F06_DEF, task, budget),
        W6Family::F07 => arm_0d_fact_family(&F07_DEF, task, budget),
        W6Family::F08 => arm_0d_fact_family(&F08_DEF, task, budget),
        _ => None,
    }
}

/// Integer tokens in `s`, skipping digits that are part of identifiers and swallowing literal
/// suffixes such as `i64` / `usize` / `u8`.
fn scan_ints(s: &str) -> Vec<i64> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let prev_ok = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        let starts =
            b[i].is_ascii_digit() || (b[i] == b'-' && i + 1 < b.len() && b[i + 1].is_ascii_digit());
        if prev_ok && starts {
            let start = i;
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(x) = s[start..i].parse::<i64>() {
                out.push(x);
            }
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Parse `N. \`call(args)\` == \`expected\`` lines into `(arg tokens, expected tokens)`.
fn parse_public_examples(text: &str) -> Vec<(Vec<i64>, Vec<i64>)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('`').collect();
        if parts.len() < 4 {
            continue;
        }
        let call = parts[1];
        let Some(open) = call.find('(') else {
            continue;
        };
        out.push((scan_ints(&call[open..]), scan_ints(parts[3])));
    }
    out
}

/// Fixed permutation of `0..len` seeded only by `(salt, family code, sig)`.
fn arm_0d_order(salt: u64, fam_code: &str, sig: usize, len: usize) -> Vec<usize> {
    let mut state: u64 = salt
        ^ fam_code
            .bytes()
            .fold(0u64, |h, b| h.wrapping_mul(131).wrapping_add(u64::from(b)))
        ^ ((sig as u64) << 32);
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..order.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

/// Seed salt of the flat `7,680`-program `arm_0d_select` permutation.
const ARM_0D_FLAT_SALT: u64 = 0x5717_0D00_0000_0000;
/// Seed salt of the `768`-inner-program `arm_0d_fact_select` permutation.
const ARM_0D_FACT_SALT: u64 = 0x5717_0DFA_C700_0000;

/// Parse `if CALL==EXPECTED{h+=1;}` hidden-test lines into `(arg tokens, expected tokens)`.
fn parse_hidden_tests(body: &str) -> Vec<(Vec<i64>, Vec<i64>)> {
    let mut out = Vec::new();
    for line in body.lines() {
        let Some(inner) = line
            .strip_prefix("if ")
            .and_then(|l| l.strip_suffix("{h+=1;}"))
        else {
            continue;
        };
        let Some((call, exp)) = inner.rsplit_once("==") else {
            continue;
        };
        let Some(open) = call.find('(') else {
            continue;
        };
        out.push((scan_ints(&call[open..]), scan_ints(exp)));
    }
    out
}

fn collect_cases<I: Clone>(
    d: &FamDef<I>,
    sig: usize,
    raw: Vec<(Vec<i64>, Vec<i64>)>,
) -> Option<Vec<(I, Out)>> {
    let mut cases: Vec<(I, Out)> = Vec::with_capacity(raw.len());
    for (args, exp) in raw {
        let inp = (d.decode)(&args)?;
        let out = if sig == 1 {
            Out::V(exp)
        } else if exp.len() == 1 {
            Out::S(exp[0])
        } else {
            return None;
        };
        cases.push((inp, out));
    }
    if cases.is_empty() { None } else { Some(cases) }
}

fn role_literals(task: &W7Task) -> Option<(i64, i64)> {
    match task.prompt_literals.as_slice() {
        [t, c2, ..] => Some((*t, *c2)),
        _ => None,
    }
}

fn role_bound_programs(task: &W7Task, sig: usize) -> Option<impl Iterator<Item = Prog>> {
    let (t, c2) = role_literals(task)?;
    Some(
        arm_0d_order(
            ARM_0D_FLAT_SALT,
            task.family.code(),
            sig,
            W7B_PROGRAMS_PER_SIG,
        )
        .into_iter()
        .map(move |code| Prog {
            sig,
            xform: code / (W7B_N_XFORM2 * W7B_N_CORE * W7B_N_POST),
            xform2: (code / (W7B_N_CORE * W7B_N_POST)) % W7B_N_XFORM2,
            core: (code / W7B_N_POST) % W7B_N_CORE,
            post: code % W7B_N_POST,
            t,
            c2,
        }),
    )
}

/// Inner `(xform, xform2, core)` programs (with `post = 0`) in the fixed factorized order.
fn role_bound_inner(task: &W7Task, sig: usize) -> Option<impl Iterator<Item = Prog>> {
    let (t, c2) = role_literals(task)?;
    Some(
        arm_0d_order(ARM_0D_FACT_SALT, task.family.code(), sig, W7B_INNER_PER_SIG)
            .into_iter()
            .map(move |code| Prog {
                sig,
                xform: code / (W7B_N_XFORM2 * W7B_N_CORE),
                xform2: (code / W7B_N_CORE) % W7B_N_XFORM2,
                core: code % W7B_N_CORE,
                post: 0,
                t,
                c2,
            }),
    )
}

fn task_sig(task: &W7Task) -> usize {
    if task.sig_class.ends_with("sigB") {
        1
    } else {
        0
    }
}

fn arm_0d_family<I: Clone>(d: &FamDef<I>, task: &W7Task, budget: usize) -> Option<String> {
    let sig = task_sig(task);
    let cases = collect_cases(d, sig, parse_public_examples(&task.public_examples_text))?;
    role_bound_programs(task, sig)?
        .take(budget)
        .find(|p| cases.iter().all(|(i, o)| (d.eval)(p, i) == *o))
        .map(|p| (d.code)(&p, &task.fn_name))
}

fn arm_0d_fact_family<I: Clone>(d: &FamDef<I>, task: &W7Task, budget: usize) -> Option<String> {
    let sig = task_sig(task);
    let cases = collect_cases(d, sig, parse_public_examples(&task.public_examples_text))?;
    role_bound_inner(task, sig)?
        .take(budget.saturating_sub(W7B_N_POST))
        .flat_map(|inner| (0..W7B_N_POST).map(move |post| Prog { post, ..inner }))
        .find(|p| cases.iter().all(|(i, o)| (d.eval)(p, i) == *o))
        .map(|p| (d.code)(&p, &task.fn_name))
}

fn consistent_count_family<I: Clone>(
    d: &FamDef<I>,
    task: &W7Task,
    include_hidden: bool,
) -> Option<usize> {
    let sig = task_sig(task);
    let mut raw = parse_public_examples(&task.public_examples_text);
    if include_hidden {
        raw.extend(parse_hidden_tests(&task.hidden_test_body));
    }
    let cases = collect_cases(d, sig, raw)?;
    Some(
        role_bound_programs(task, sig)?
            .filter(|p| cases.iter().all(|(i, o)| (d.eval)(p, i) == *o))
            .count(),
    )
}

/// Diagnostic for kill-control audits: how many of the `7,680` role-bound
/// `(xform, xform2, core, post)` programs agree with every public example (and, with
/// `include_hidden`, every hidden test too). A value of `k` means a uniformly ordered `B = 128`
/// flat enumerator succeeds with probability about `1 - (1 - 128 / 7680)^k`.
pub fn w7b_consistent_program_count(task: &W7Task, include_hidden: bool) -> Option<usize> {
    match task.family {
        W6Family::F05 => consistent_count_family(&F05_DEF, task, include_hidden),
        W6Family::F06 => consistent_count_family(&F06_DEF, task, include_hidden),
        W6Family::F07 => consistent_count_family(&F07_DEF, task, include_hidden),
        W6Family::F08 => consistent_count_family(&F08_DEF, task, include_hidden),
        _ => None,
    }
}

fn consistent_inner_family<I: Clone>(
    d: &FamDef<I>,
    task: &W7Task,
    include_hidden: bool,
) -> Option<usize> {
    let sig = task_sig(task);
    let mut raw = parse_public_examples(&task.public_examples_text);
    if include_hidden {
        raw.extend(parse_hidden_tests(&task.hidden_test_body));
    }
    let cases = collect_cases(d, sig, raw)?;
    Some(
        role_bound_inner(task, sig)?
            .filter(|inner| {
                (0..W7B_N_POST).any(|post| {
                    let p = Prog { post, ..*inner };
                    cases.iter().all(|(i, o)| (d.eval)(&p, i) == *o)
                })
            })
            .count(),
    )
}

/// Diagnostic for the factorized kill-control: how many of the `768` inner
/// `(xform, xform2, core)` programs agree with every public example (and, with `include_hidden`,
/// every hidden test) for at least one of the `10` finalizers. A value of `k` means
/// `arm_0d_fact_select(B = 128)` succeeds with probability about `1 - (1 - 118 / 768)^k`.
pub fn w7b_consistent_inner_count(task: &W7Task, include_hidden: bool) -> Option<usize> {
    match task.family {
        W6Family::F05 => consistent_inner_family(&F05_DEF, task, include_hidden),
        W6Family::F06 => consistent_inner_family(&F06_DEF, task, include_hidden),
        W6Family::F07 => consistent_inner_family(&F07_DEF, task, include_hidden),
        W6Family::F08 => consistent_inner_family(&F08_DEF, task, include_hidden),
        _ => None,
    }
}
