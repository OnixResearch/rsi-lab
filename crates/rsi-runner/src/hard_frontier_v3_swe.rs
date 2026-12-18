#![forbid(unsafe_code)]

//! Wave H3 Track H3-B (`N = 32` Hard Multi-File Rust SWE v2):
//! Combines Wave H1's 16 multi-module Rust SWE crates (`h1c_01`..`h1c_16`) with
//! 16 brand-new harder multi-module systems & algorithmic buggy Rust crates
//! (`h3b_17`..`h3b_32`).
//!
//! Every crate is compiled and verified under real `rustc --edition=2021 --test -C opt-level=2`
//! with `#![forbid(unsafe_code)]` and `>= 64` randomized property tests + adversarial edge cases:
//! - ALL `32/32` buggy baselines MUST compile cleanly and FAIL (`0/32` pass).
//! - ALL `32/32` golden patches MUST compile cleanly and PASS (`32/32` pass).

use crate::hard_frontier_bench::{H1CTask, build_h1c_tasks};
use std::collections::BTreeSet;

/// Build the full `N = 32` Hard Multi-File Rust SWE v2 suite (`16` H1 + `16` new H3-B crates).
pub fn build_h3b_all_32_tasks() -> Vec<H1CTask> {
    let mut tasks = build_h1c_tasks();
    tasks.extend(build_h3b_new_16_tasks());
    debug_assert_eq!(tasks.len(), 32);
    let unique_ids: BTreeSet<&str> = tasks.iter().map(|t| t.task_id.as_str()).collect();
    debug_assert_eq!(unique_ids.len(), 32);
    tasks
}

/// Build the 16 brand-new harder multi-module Rust systems/algorithmic buggy crates (`h3b_17`..`h3b_32`).
pub fn build_h3b_new_16_tasks() -> Vec<H1CTask> {
    let mut tasks = build_h3b_new_part1();
    tasks.extend(build_h3b_new_part2());
    tasks
}

fn build_h3b_new_part1() -> Vec<H1CTask> {
    vec![
        // 17. B-Tree node-split bug (order-t B-Tree insert/get/range_keys)
        H1CTask {
            task_id: "h3b_17_btree_node_split".into(),
            category: "btree_index".into(),
            support_mod: "btree_node".into(),
            support_source: r#"#[derive(Debug, Clone)]
pub struct BTreeNode {
    pub leaf: bool,
    pub keys: Vec<i64>,
    pub vals: Vec<i64>,
    pub children: Vec<BTreeNode>,
}

impl BTreeNode {
    pub fn new(leaf: bool) -> Self {
        Self {
            leaf,
            keys: Vec::new(),
            vals: Vec::new(),
            children: Vec::new(),
        }
    }
}"#.into(),
            target_mod: "btree".into(),
            buggy_target_source: r#"use crate::btree_node::BTreeNode;

/// Order-t B-Tree map (`t >= 2`): every non-root node has `t - 1 ..= 2*t - 1` keys.
#[derive(Debug, Clone)]
pub struct BTreeMapLite {
    t: usize,
    root: BTreeNode,
}

impl BTreeMapLite {
    pub fn new(t: usize) -> Self {
        Self {
            t: t.max(2),
            root: BTreeNode::new(true),
        }
    }

    pub fn get(&self, key: i64) -> Option<i64> {
        Self::get_in(&self.root, key)
    }

    fn get_in(node: &BTreeNode, key: i64) -> Option<i64> {
        let mut i = 0;
        while i < node.keys.len() && key > node.keys[i] {
            i += 1;
        }
        if i < node.keys.len() && node.keys[i] == key {
            return Some(node.vals[i]);
        }
        if node.leaf {
            None
        } else {
            Self::get_in(&node.children[i], key)
        }
    }

    pub fn insert(&mut self, key: i64, val: i64) {
        if self.root.keys.len() == 2 * self.t - 1 {
            let mut new_root = BTreeNode::new(false);
            let old_root = std::mem::replace(&mut self.root, BTreeNode::new(true));
            new_root.children.push(old_root);
            Self::split_child(&mut new_root, 0, self.t);
            self.root = new_root;
        }
        Self::insert_non_full(&mut self.root, key, val, self.t);
    }

    fn split_child(parent: &mut BTreeNode, idx: usize, t: usize) {
        let full = &mut parent.children[idx];
        let mut right = BTreeNode::new(full.leaf);
        // BUG 1: splits at `t` instead of promoting `t - 1`, leaving median key inside left child
        right.keys = full.keys.split_off(t);
        right.vals = full.vals.split_off(t);
        let med_k = full.keys[t - 1];
        let med_v = full.vals[t - 1];
        if !full.leaf {
            // BUG 2: wrong child split offset (`t - 1` instead of `t`)
            right.children = full.children.split_off(t - 1);
        }
        parent.keys.insert(idx, med_k);
        parent.vals.insert(idx, med_v);
        parent.children.insert(idx + 1, right);
    }

    fn insert_non_full(node: &mut BTreeNode, key: i64, val: i64, t: usize) {
        let mut i = node.keys.len();
        if node.leaf {
            // BUG 3: does not overwrite existing key in leaf; inserts duplicate
            while i > 0 && key < node.keys[i - 1] {
                i -= 1;
            }
            node.keys.insert(i, key);
            node.vals.insert(i, val);
        } else {
            while i > 0 && key < node.keys[i - 1] {
                i -= 1;
            }
            if i > 0 && node.keys[i - 1] == key {
                node.vals[i - 1] = val;
                return;
            }
            if node.children[i].keys.len() == 2 * t - 1 {
                Self::split_child(node, i, t);
                if key > node.keys[i] {
                    i += 1;
                }
            }
            Self::insert_non_full(&mut node.children[i], key, val, t);
        }
    }

    pub fn inorder(&self) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        Self::collect(&self.root, &mut out);
        out
    }

    fn collect(node: &BTreeNode, out: &mut Vec<(i64, i64)>) {
        for i in 0..node.keys.len() {
            if !node.leaf {
                Self::collect(&node.children[i], out);
            }
            out.push((node.keys[i], node.vals[i]));
        }
        if !node.leaf && !node.children.is_empty() {
            Self::collect(&node.children[node.keys.len()], out);
        }
    }
}"#.into(),
            golden_target_source: r#"use crate::btree_node::BTreeNode;

/// Order-t B-Tree map (`t >= 2`): every non-root node has `t - 1 ..= 2*t - 1` keys.
#[derive(Debug, Clone)]
pub struct BTreeMapLite {
    t: usize,
    root: BTreeNode,
}

impl BTreeMapLite {
    pub fn new(t: usize) -> Self {
        Self {
            t: t.max(2),
            root: BTreeNode::new(true),
        }
    }

    pub fn get(&self, key: i64) -> Option<i64> {
        Self::get_in(&self.root, key)
    }

    fn get_in(node: &BTreeNode, key: i64) -> Option<i64> {
        let mut i = 0;
        while i < node.keys.len() && key > node.keys[i] {
            i += 1;
        }
        if i < node.keys.len() && node.keys[i] == key {
            return Some(node.vals[i]);
        }
        if node.leaf {
            None
        } else {
            Self::get_in(&node.children[i], key)
        }
    }

    pub fn insert(&mut self, key: i64, val: i64) {
        if Self::update_existing(&mut self.root, key, val) {
            return;
        }
        if self.root.keys.len() == 2 * self.t - 1 {
            let mut new_root = BTreeNode::new(false);
            let old_root = std::mem::replace(&mut self.root, BTreeNode::new(true));
            new_root.children.push(old_root);
            Self::split_child(&mut new_root, 0, self.t);
            self.root = new_root;
        }
        Self::insert_non_full(&mut self.root, key, val, self.t);
    }

    fn update_existing(node: &mut BTreeNode, key: i64, val: i64) -> bool {
        let mut i = 0;
        while i < node.keys.len() && key > node.keys[i] {
            i += 1;
        }
        if i < node.keys.len() && node.keys[i] == key {
            node.vals[i] = val;
            return true;
        }
        if node.leaf {
            false
        } else {
            Self::update_existing(&mut node.children[i], key, val)
        }
    }

    fn split_child(parent: &mut BTreeNode, idx: usize, t: usize) {
        let full = &mut parent.children[idx];
        let mut right = BTreeNode::new(full.leaf);
        right.keys = full.keys.split_off(t);
        right.vals = full.vals.split_off(t);
        let med_k = full.keys.pop().expect("median key");
        let med_v = full.vals.pop().expect("median val");
        if !full.leaf {
            right.children = full.children.split_off(t);
        }
        parent.keys.insert(idx, med_k);
        parent.vals.insert(idx, med_v);
        parent.children.insert(idx + 1, right);
    }

    fn insert_non_full(node: &mut BTreeNode, key: i64, val: i64, t: usize) {
        let mut i = node.keys.len();
        if node.leaf {
            while i > 0 && key < node.keys[i - 1] {
                i -= 1;
            }
            if i > 0 && node.keys[i - 1] == key {
                node.vals[i - 1] = val;
                return;
            }
            node.keys.insert(i, key);
            node.vals.insert(i, val);
        } else {
            while i > 0 && key < node.keys[i - 1] {
                i -= 1;
            }
            if i > 0 && node.keys[i - 1] == key {
                node.vals[i - 1] = val;
                return;
            }
            if node.children[i].keys.len() == 2 * t - 1 {
                Self::split_child(node, i, t);
                if key == node.keys[i] {
                    node.vals[i] = val;
                    return;
                }
                if key > node.keys[i] {
                    i += 1;
                }
            }
            Self::insert_non_full(&mut node.children[i], key, val, t);
        }
    }

    pub fn inorder(&self) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        Self::collect(&self.root, &mut out);
        out
    }

    fn collect(node: &BTreeNode, out: &mut Vec<(i64, i64)>) {
        for i in 0..node.keys.len() {
            if !node.leaf {
                Self::collect(&node.children[i], out);
            }
            out.push((node.keys[i], node.vals[i]));
        }
        if !node.leaf && !node.children.is_empty() {
            Self::collect(&node.children[node.keys.len()], out);
        }
    }
}"#.into(),
            bug_report: "BTreeMapLite corrupts keys and panics during multi-level node splits: (1) promoted median keys appear duplicated in inorder traversal, (2) splitting internal nodes misassigns children causing index panics or lost keys, and (3) inserting an already-present key appends duplicates or misses updates after a split.".into(),
            hidden_tests_source: r#"use crate::btree::BTreeMapLite;
use std::collections::BTreeMap;

#[test]
fn test_btree_split_and_64_random_properties() {
    let mut seed: u64 = 0xB7EE_0017_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    for trial in 0..64usize {
        let t = 2 + (trial % 3);
        let mut bt = BTreeMapLite::new(t);
        let mut ref_map = BTreeMap::new();
        let ops = 35 + (trial % 40);
        for _ in 0..ops {
            let k = ((next_u64() % 60) as i64) - 30;
            let v = (next_u64() % 10_000) as i64;
            bt.insert(k, v);
            ref_map.insert(k, v);
        }
        let expected: Vec<(i64, i64)> = ref_map.iter().map(|(&k, &v)| (k, v)).collect();
        assert_eq!(bt.inorder(), expected, "inorder mismatch on trial {trial}");
        for k in -32..=32 {
            assert_eq!(bt.get(k), ref_map.get(&k).copied(), "get({k}) mismatch on trial {trial}");
        }
    }
}"#.into(),
        },

        // 18. Tarjan SCC cycle / cross-edge on_stack bug
        H1CTask {
            task_id: "h3b_18_tarjan_scc_graph".into(),
            category: "graph_scc".into(),
            support_mod: "digraph".into(),
            support_source: r#"#[derive(Debug, Clone)]
pub struct DiGraph {
    pub n: usize,
    pub adj: Vec<Vec<usize>>,
}

impl DiGraph {
    pub fn new(n: usize) -> Self {
        Self { n, adj: vec![Vec::new(); n] }
    }
    pub fn add_edge(&mut self, u: usize, v: usize) {
        if u < self.n && v < self.n {
            self.adj[u].push(v);
        }
    }
}"#.into(),
            target_mod: "tarjan".into(),
            buggy_target_source: r#"use crate::digraph::DiGraph;

/// Compute all strongly connected components of `g`.
/// Each component is sorted ascending, and the list of components is sorted by smallest vertex.
pub fn strongly_connected_components(g: &DiGraph) -> Vec<Vec<usize>> {
    let mut index = 0usize;
    let mut indices = vec![None; g.n];
    let mut lowlink = vec![0usize; g.n];
    let mut on_stack = vec![false; g.n];
    let mut stack = Vec::new();
    let mut sccs = Vec::new();

    for v in 0..g.n {
        if indices[v].is_none() {
            strongconnect(
                v,
                g,
                &mut index,
                &mut indices,
                &mut lowlink,
                &mut on_stack,
                &mut stack,
                &mut sccs,
            );
        }
    }
    for c in &mut sccs {
        c.sort_unstable();
    }
    sccs.sort_by_key(|c| c[0]);
    sccs
}

#[allow(clippy::too_many_arguments)]
fn strongconnect(
    v: usize,
    g: &DiGraph,
    index: &mut usize,
    indices: &mut [Option<usize>],
    lowlink: &mut [usize],
    on_stack: &mut [bool],
    stack: &mut Vec<usize>,
    sccs: &mut Vec<Vec<usize>>,
) {
    indices[v] = Some(*index);
    lowlink[v] = *index;
    *index += 1;
    stack.push(v);
    on_stack[v] = true;

    for &w in &g.adj[v] {
        if indices[w].is_none() {
            strongconnect(w, g, index, indices, lowlink, on_stack, stack, sccs);
            lowlink[v] = lowlink[v].min(lowlink[w]);
        } else {
            // BUG 1: ignores `on_stack[w]`, merging cross-edges into already-popped SCCs!
            lowlink[v] = lowlink[v].min(indices[w].unwrap());
        }
    }

    if lowlink[v] == indices[v].unwrap() {
        let mut comp = Vec::new();
        while let Some(w) = stack.pop() {
            // BUG 2: forgets to clear `on_stack[w] = false`!
            comp.push(w);
            if w == v {
                break;
            }
        }
        sccs.push(comp);
    }
}"#.into(),
            golden_target_source: r#"use crate::digraph::DiGraph;

/// Compute all strongly connected components of `g`.
/// Each component is sorted ascending, and the list of components is sorted by smallest vertex.
pub fn strongly_connected_components(g: &DiGraph) -> Vec<Vec<usize>> {
    let mut index = 0usize;
    let mut indices = vec![None; g.n];
    let mut lowlink = vec![0usize; g.n];
    let mut on_stack = vec![false; g.n];
    let mut stack = Vec::new();
    let mut sccs = Vec::new();

    for v in 0..g.n {
        if indices[v].is_none() {
            strongconnect(
                v,
                g,
                &mut index,
                &mut indices,
                &mut lowlink,
                &mut on_stack,
                &mut stack,
                &mut sccs,
            );
        }
    }
    for c in &mut sccs {
        c.sort_unstable();
    }
    sccs.sort_by_key(|c| c[0]);
    sccs
}

#[allow(clippy::too_many_arguments)]
fn strongconnect(
    v: usize,
    g: &DiGraph,
    index: &mut usize,
    indices: &mut [Option<usize>],
    lowlink: &mut [usize],
    on_stack: &mut [bool],
    stack: &mut Vec<usize>,
    sccs: &mut Vec<Vec<usize>>,
) {
    indices[v] = Some(*index);
    lowlink[v] = *index;
    *index += 1;
    stack.push(v);
    on_stack[v] = true;

    for &w in &g.adj[v] {
        if indices[w].is_none() {
            strongconnect(w, g, index, indices, lowlink, on_stack, stack, sccs);
            lowlink[v] = lowlink[v].min(lowlink[w]);
        } else if on_stack[w] {
            lowlink[v] = lowlink[v].min(indices[w].unwrap());
        }
    }

    if lowlink[v] == indices[v].unwrap() {
        let mut comp = Vec::new();
        while let Some(w) = stack.pop() {
            on_stack[w] = false;
            comp.push(w);
            if w == v {
                break;
            }
        }
        sccs.push(comp);
    }
}"#.into(),
            bug_report: "strongly_connected_components falsely merges distinct DAG components whenever a vertex has a cross-edge to an earlier already-finished SCC, leaving vertices stuck on the DFS stack or grouped into oversized components.".into(),
            hidden_tests_source: r#"use crate::digraph::DiGraph;
use crate::tarjan::strongly_connected_components;

fn ref_sccs(g: &DiGraph) -> Vec<Vec<usize>> {
    // Floyd-Warshall mutual reachability oracle
    let mut reach = vec![vec![false; g.n]; g.n];
    for u in 0..g.n {
        reach[u][u] = true;
        for &v in &g.adj[u] {
            reach[u][v] = true;
        }
    }
    for k in 0..g.n {
        for i in 0..g.n {
            if reach[i][k] {
                for j in 0..g.n {
                    if reach[k][j] {
                        reach[i][j] = true;
                    }
                }
            }
        }
    }
    let mut seen = vec![false; g.n];
    let mut out = Vec::new();
    for i in 0..g.n {
        if seen[i] {
            continue;
        }
        let mut comp = Vec::new();
        for j in i..g.n {
            if reach[i][j] && reach[j][i] {
                seen[j] = true;
                comp.push(j);
            }
        }
        out.push(comp);
    }
    out
}

#[test]
fn test_tarjan_cross_edges_and_64_random_graphs() {
    let mut g = DiGraph::new(4);
    g.add_edge(1, 0);
    g.add_edge(2, 1);
    g.add_edge(3, 2);
    assert_eq!(strongly_connected_components(&g), ref_sccs(&g));

    let mut seed: u64 = 0x7A12_0018_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let n = 3 + (trial % 14);
        let mut dg = DiGraph::new(n);
        let m = (next_u64() as usize) % (n * 3 + 1);
        for _ in 0..m {
            let u = (next_u64() as usize) % n;
            let v = (next_u64() as usize) % n;
            dg.add_edge(u, v);
        }
        assert_eq!(strongly_connected_components(&dg), ref_sccs(&dg), "trial {trial}");
    }
}"#.into(),
        },

        // 19. AVL tree rotation & height balance bug
        H1CTask {
            task_id: "h3b_19_avl_tree_rotations".into(),
            category: "balanced_bst".into(),
            support_mod: "avl_node".into(),
            support_source: r#"#[derive(Debug, Clone)]
pub struct AvlNode {
    pub key: i64,
    pub height: i32,
    pub left: Option<Box<AvlNode>>,
    pub right: Option<Box<AvlNode>>,
}

impl AvlNode {
    pub fn new(key: i64) -> Box<Self> {
        Box::new(Self {
            key,
            height: 1,
            left: None,
            right: None,
        })
    }
}"#.into(),
            target_mod: "avl".into(),
            buggy_target_source: r#"use crate::avl_node::AvlNode;

#[derive(Debug, Clone, Default)]
pub struct AvlSet {
    pub root: Option<Box<AvlNode>>,
}

fn h(node: &Option<Box<AvlNode>>) -> i32 {
    node.as_ref().map_or(0, |n| n.height)
}

fn update_h(node: &mut AvlNode) {
    node.height = 1 + h(&node.left).max(h(&node.right));
}

fn balance_factor(node: &AvlNode) -> i32 {
    h(&node.left) - h(&node.right)
}

fn rotate_right(mut y: Box<AvlNode>) -> Box<AvlNode> {
    let mut x = y.left.take().expect("left child");
    y.left = x.right.take();
    // BUG 1: updates x before y, leaving wrong heights
    update_h(&mut x);
    x.right = Some(y);
    x
}

fn rotate_left(mut x: Box<AvlNode>) -> Box<AvlNode> {
    let mut y = x.right.take().expect("right child");
    x.right = y.left.take();
    update_h(&mut y);
    y.left = Some(x);
    y
}

fn rebalance(mut node: Box<AvlNode>) -> Box<AvlNode> {
    update_h(&mut node);
    let bf = balance_factor(&node);
    if bf > 1 {
        // BUG 2: omits LR inner left-rotation when left child is right-heavy
        return rotate_right(node);
    }
    if bf < -1 {
        // BUG 3: omits RL inner right-rotation when right child is left-heavy
        return rotate_left(node);
    }
    node
}

fn insert_node(cur: Option<Box<AvlNode>>, key: i64) -> Box<AvlNode> {
    let mut node = match cur {
        Some(n) => n,
        None => return AvlNode::new(key),
    };
    if key < node.key {
        node.left = Some(insert_node(node.left.take(), key));
    } else if key > node.key {
        node.right = Some(insert_node(node.right.take(), key));
    } else {
        return node;
    }
    rebalance(node)
}

impl AvlSet {
    pub fn new() -> Self {
        Self { root: None }
    }

    pub fn insert(&mut self, key: i64) {
        let root = self.root.take();
        self.root = Some(insert_node(root, key));
    }

    pub fn contains(&self, key: i64) -> bool {
        let mut cur = self.root.as_deref();
        while let Some(n) = cur {
            if key == n.key {
                return true;
            } else if key < n.key {
                cur = n.left.as_deref();
            } else {
                cur = n.right.as_deref();
            }
        }
        false
    }

    pub fn is_valid_avl(&self) -> bool {
        fn check(n: &Option<Box<AvlNode>>, lo: Option<i64>, hi: Option<i64>) -> Option<i32> {
            let Some(node) = n else { return Some(0); };
            if let Some(l) = lo {
                if node.key <= l {
                    return None;
                }
            }
            if let Some(r) = hi {
                if node.key >= r {
                    return None;
                }
            }
            let lh = check(&node.left, lo, Some(node.key))?;
            let rh = check(&node.right, Some(node.key), hi)?;
            if (lh - rh).abs() > 1 {
                return None;
            }
            let expected_h = 1 + lh.max(rh);
            if node.height != expected_h {
                return None;
            }
            Some(expected_h)
        }
        check(&self.root, None, None).is_some()
    }

    pub fn inorder(&self) -> Vec<i64> {
        fn walk(n: &Option<Box<AvlNode>>, out: &mut Vec<i64>) {
            if let Some(node) = n {
                walk(&node.left, out);
                out.push(node.key);
                walk(&node.right, out);
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }
}"#.into(),
            golden_target_source: r#"use crate::avl_node::AvlNode;

#[derive(Debug, Clone, Default)]
pub struct AvlSet {
    pub root: Option<Box<AvlNode>>,
}

fn h(node: &Option<Box<AvlNode>>) -> i32 {
    node.as_ref().map_or(0, |n| n.height)
}

fn update_h(node: &mut AvlNode) {
    node.height = 1 + h(&node.left).max(h(&node.right));
}

fn balance_factor(node: &AvlNode) -> i32 {
    h(&node.left) - h(&node.right)
}

fn rotate_right(mut y: Box<AvlNode>) -> Box<AvlNode> {
    let mut x = y.left.take().expect("left child");
    y.left = x.right.take();
    update_h(&mut y);
    x.right = Some(y);
    update_h(&mut x);
    x
}

fn rotate_left(mut x: Box<AvlNode>) -> Box<AvlNode> {
    let mut y = x.right.take().expect("right child");
    x.right = y.left.take();
    update_h(&mut x);
    y.left = Some(x);
    update_h(&mut y);
    y
}

fn rebalance(mut node: Box<AvlNode>) -> Box<AvlNode> {
    update_h(&mut node);
    let bf = balance_factor(&node);
    if bf > 1 {
        if let Some(left) = node.left.take() {
            if balance_factor(&left) < 0 {
                node.left = Some(rotate_left(left));
            } else {
                node.left = Some(left);
            }
        }
        return rotate_right(node);
    }
    if bf < -1 {
        if let Some(right) = node.right.take() {
            if balance_factor(&right) > 0 {
                node.right = Some(rotate_right(right));
            } else {
                node.right = Some(right);
            }
        }
        return rotate_left(node);
    }
    node
}

fn insert_node(cur: Option<Box<AvlNode>>, key: i64) -> Box<AvlNode> {
    let mut node = match cur {
        Some(n) => n,
        None => return AvlNode::new(key),
    };
    if key < node.key {
        node.left = Some(insert_node(node.left.take(), key));
    } else if key > node.key {
        node.right = Some(insert_node(node.right.take(), key));
    } else {
        return node;
    }
    rebalance(node)
}

impl AvlSet {
    pub fn new() -> Self {
        Self { root: None }
    }

    pub fn insert(&mut self, key: i64) {
        let root = self.root.take();
        self.root = Some(insert_node(root, key));
    }

    pub fn contains(&self, key: i64) -> bool {
        let mut cur = self.root.as_deref();
        while let Some(n) = cur {
            if key == n.key {
                return true;
            } else if key < n.key {
                cur = n.left.as_deref();
            } else {
                cur = n.right.as_deref();
            }
        }
        false
    }

    pub fn is_valid_avl(&self) -> bool {
        fn check(n: &Option<Box<AvlNode>>, lo: Option<i64>, hi: Option<i64>) -> Option<i32> {
            let Some(node) = n else { return Some(0); };
            if let Some(l) = lo {
                if node.key <= l {
                    return None;
                }
            }
            if let Some(r) = hi {
                if node.key >= r {
                    return None;
                }
            }
            let lh = check(&node.left, lo, Some(node.key))?;
            let rh = check(&node.right, Some(node.key), hi)?;
            if (lh - rh).abs() > 1 {
                return None;
            }
            let expected_h = 1 + lh.max(rh);
            if node.height != expected_h {
                return None;
            }
            Some(expected_h)
        }
        check(&self.root, None, None).is_some()
    }

    pub fn inorder(&self) -> Vec<i64> {
        fn walk(n: &Option<Box<AvlNode>>, out: &mut Vec<i64>) {
            if let Some(node) = n {
                walk(&node.left, out);
                out.push(node.key);
                walk(&node.right, out);
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }
}"#.into(),
            bug_report: "AvlSet fails `is_valid_avl()` after zigzag (LR/RL) insertions and stores stale node heights after rotations.".into(),
            hidden_tests_source: r#"use crate::avl::AvlSet;
use std::collections::BTreeSet;

#[test]
fn test_avl_rotations_and_64_random_sequences() {
    let mut seed: u64 = 0xA71B_0019_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    for trial in 0..64usize {
        let mut avl = AvlSet::new();
        let mut ref_set = BTreeSet::new();
        let n = 20 + (trial % 45);
        for _ in 0..n {
            let k = ((next_u64() % 120) as i64) - 60;
            avl.insert(k);
            ref_set.insert(k);
            assert!(avl.is_valid_avl(), "AVL invariant broken on trial {trial}");
        }
        let expected: Vec<i64> = ref_set.iter().copied().collect();
        assert_eq!(avl.inorder(), expected);
        for k in -65..=65 {
            assert_eq!(avl.contains(k), ref_set.contains(&k));
        }
    }
}"#.into(),
        },

        // 20. NFA Regex quantifier & epsilon-closure bug
        H1CTask {
            task_id: "h3b_20_nfa_regex_quantifiers".into(),
            category: "regex_nfa".into(),
            support_mod: "regex_ast".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Regex {
    Empty,
    Any,
    Lit(char),
    Concat(Vec<Regex>),
    Alt(Box<Regex>, Box<Regex>),
    Star(Box<Regex>),
    Plus(Box<Regex>),
    Opt(Box<Regex>),
}"#.into(),
            target_mod: "nfa".into(),
            buggy_target_source: r#"use crate::regex_ast::Regex;
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
enum Edge {
    Eps(usize),
    Any(usize),
    Lit(char, usize),
}

#[derive(Debug, Clone)]
pub struct Nfa {
    start: usize,
    accept: usize,
    states: Vec<Vec<Edge>>,
}

impl Nfa {
    pub fn compile(re: &Regex) -> Self {
        let mut states: Vec<Vec<Edge>> = Vec::new();
        let (start, accept) = build(re, &mut states);
        Self { start, accept, states }
    }

    /// Full-string match (must consume the entire `text`).
    pub fn is_full_match(&self, text: &str) -> bool {
        let mut cur = self.eps_closure(&[self.start]);
        for ch in text.chars() {
            let mut next = Vec::new();
            for &s in &cur {
                for e in &self.states[s] {
                    match *e {
                        Edge::Any(t) => next.push(t),
                        Edge::Lit(c, t) if c == ch => next.push(t),
                        _ => {}
                    }
                }
            }
            cur = self.eps_closure(&next);
            if cur.is_empty() {
                return false;
            }
        }
        cur.contains(&self.accept)
    }

    fn eps_closure(&self, seeds: &[usize]) -> BTreeSet<usize> {
        let mut vis = BTreeSet::new();
        let mut stack = Vec::new();
        for &s in seeds {
            vis.insert(s);
            stack.push(s);
        }
        while let Some(s) = stack.pop() {
            for e in &self.states[s] {
                if let Edge::Eps(t) = *e {
                    // BUG 1: fails to check `!vis.contains(&t)` before pushing, causing infinite loop on `(a*)*`!
                    vis.insert(t);
                    stack.push(t);
                }
            }
        }
        vis
    }
}

fn new_state(states: &mut Vec<Vec<Edge>>) -> usize {
    let id = states.len();
    states.push(Vec::new());
    id
}

fn build(re: &Regex, states: &mut Vec<Vec<Edge>>) -> (usize, usize) {
    match re {
        Regex::Empty => {
            let s = new_state(states);
            (s, s)
        }
        Regex::Any => {
            let s = new_state(states);
            let e = new_state(states);
            states[s].push(Edge::Any(e));
            (s, e)
        }
        Regex::Lit(c) => {
            let s = new_state(states);
            let e = new_state(states);
            states[s].push(Edge::Lit(*c, e));
            (s, e)
        }
        Regex::Concat(parts) => {
            if parts.is_empty() {
                let s = new_state(states);
                return (s, s);
            }
            let (mut head, mut tail) = build(&parts[0], states);
            for p in &parts[1..] {
                let (s, e) = build(p, states);
                states[tail].push(Edge::Eps(s));
                tail = e;
            }
            let _ = &mut head;
            (head, tail)
        }
        Regex::Alt(a, b) => {
            let s = new_state(states);
            let e = new_state(states);
            let (sa, ea) = build(a, states);
            let (sb, eb) = build(b, states);
            states[s].push(Edge::Eps(sa));
            states[s].push(Edge::Eps(sb));
            states[ea].push(Edge::Eps(e));
            states[eb].push(Edge::Eps(e));
            (s, e)
        }
        Regex::Star(inner) => {
            let s = new_state(states);
            let e = new_state(states);
            let (si, ei) = build(inner, states);
            states[s].push(Edge::Eps(si));
            states[s].push(Edge::Eps(e));
            states[ei].push(Edge::Eps(si));
            states[ei].push(Edge::Eps(e));
            (s, e)
        }
        Regex::Plus(inner) => {
            // BUG 2: erroneously adds skip edge `s -> e`, allowing zero repetitions for `+`!
            let s = new_state(states);
            let e = new_state(states);
            let (si, ei) = build(inner, states);
            states[s].push(Edge::Eps(si));
            states[s].push(Edge::Eps(e));
            states[ei].push(Edge::Eps(si));
            states[ei].push(Edge::Eps(e));
            (s, e)
        }
        Regex::Opt(inner) => {
            // BUG 3: omits skip edge `s -> e`, making `?` mandatory!
            let s = new_state(states);
            let e = new_state(states);
            let (si, ei) = build(inner, states);
            states[s].push(Edge::Eps(si));
            states[ei].push(Edge::Eps(e));
            (s, e)
        }
    }
}"#.into(),
            golden_target_source: r#"use crate::regex_ast::Regex;
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
enum Edge {
    Eps(usize),
    Any(usize),
    Lit(char, usize),
}

#[derive(Debug, Clone)]
pub struct Nfa {
    start: usize,
    accept: usize,
    states: Vec<Vec<Edge>>,
}

impl Nfa {
    pub fn compile(re: &Regex) -> Self {
        let mut states: Vec<Vec<Edge>> = Vec::new();
        let (start, accept) = build(re, &mut states);
        Self { start, accept, states }
    }

    /// Full-string match (must consume the entire `text`).
    pub fn is_full_match(&self, text: &str) -> bool {
        let mut cur = self.eps_closure(&[self.start]);
        for ch in text.chars() {
            let mut next = Vec::new();
            for &s in &cur {
                for e in &self.states[s] {
                    match *e {
                        Edge::Any(t) => next.push(t),
                        Edge::Lit(c, t) if c == ch => next.push(t),
                        _ => {}
                    }
                }
            }
            cur = self.eps_closure(&next);
            if cur.is_empty() {
                return false;
            }
        }
        cur.contains(&self.accept)
    }

    fn eps_closure(&self, seeds: &[usize]) -> BTreeSet<usize> {
        let mut vis = BTreeSet::new();
        let mut stack = Vec::new();
        for &s in seeds {
            if vis.insert(s) {
                stack.push(s);
            }
        }
        while let Some(s) = stack.pop() {
            for e in &self.states[s] {
                if let Edge::Eps(t) = *e {
                    if vis.insert(t) {
                        stack.push(t);
                    }
                }
            }
        }
        vis
    }
}

fn new_state(states: &mut Vec<Vec<Edge>>) -> usize {
    let id = states.len();
    states.push(Vec::new());
    id
}

fn build(re: &Regex, states: &mut Vec<Vec<Edge>>) -> (usize, usize) {
    match re {
        Regex::Empty => {
            let s = new_state(states);
            (s, s)
        }
        Regex::Any => {
            let s = new_state(states);
            let e = new_state(states);
            states[s].push(Edge::Any(e));
            (s, e)
        }
        Regex::Lit(c) => {
            let s = new_state(states);
            let e = new_state(states);
            states[s].push(Edge::Lit(*c, e));
            (s, e)
        }
        Regex::Concat(parts) => {
            if parts.is_empty() {
                let s = new_state(states);
                return (s, s);
            }
            let (head, mut tail) = build(&parts[0], states);
            for p in &parts[1..] {
                let (s, e) = build(p, states);
                states[tail].push(Edge::Eps(s));
                tail = e;
            }
            (head, tail)
        }
        Regex::Alt(a, b) => {
            let s = new_state(states);
            let e = new_state(states);
            let (sa, ea) = build(a, states);
            let (sb, eb) = build(b, states);
            states[s].push(Edge::Eps(sa));
            states[s].push(Edge::Eps(sb));
            states[ea].push(Edge::Eps(e));
            states[eb].push(Edge::Eps(e));
            (s, e)
        }
        Regex::Star(inner) => {
            let s = new_state(states);
            let e = new_state(states);
            let (si, ei) = build(inner, states);
            states[s].push(Edge::Eps(si));
            states[s].push(Edge::Eps(e));
            states[ei].push(Edge::Eps(si));
            states[ei].push(Edge::Eps(e));
            (s, e)
        }
        Regex::Plus(inner) => {
            let s = new_state(states);
            let e = new_state(states);
            let (si, ei) = build(inner, states);
            states[s].push(Edge::Eps(si));
            states[ei].push(Edge::Eps(si));
            states[ei].push(Edge::Eps(e));
            (s, e)
        }
        Regex::Opt(inner) => {
            let s = new_state(states);
            let e = new_state(states);
            let (si, ei) = build(inner, states);
            states[s].push(Edge::Eps(si));
            states[s].push(Edge::Eps(e));
            states[ei].push(Edge::Eps(e));
            (s, e)
        }
    }
}"#.into(),
            bug_report: "Nfa::is_full_match hangs on nested nullable quantifiers like `(a*)*` or `(a?)*`, accepts empty strings for `Regex::Plus`, and rejects omitted optional subpatterns for `Regex::Opt`.".into(),
            hidden_tests_source: r#"use crate::nfa::Nfa;
use crate::regex_ast::Regex;

fn ref_match(re: &Regex, chars: &[char], pos: usize) -> Vec<usize> {
    let mut out = Vec::new();
    match re {
        Regex::Empty => out.push(pos),
        Regex::Any => {
            if pos < chars.len() {
                out.push(pos + 1);
            }
        }
        Regex::Lit(c) => {
            if pos < chars.len() && chars[pos] == *c {
                out.push(pos + 1);
            }
        }
        Regex::Concat(parts) => {
            let mut cur = vec![pos];
            for p in parts {
                let mut nxt = Vec::new();
                for x in cur {
                    nxt.extend(ref_match(p, chars, x));
                }
                nxt.sort_unstable();
                nxt.dedup();
                cur = nxt;
            }
            out = cur;
        }
        Regex::Alt(a, b) => {
            out.extend(ref_match(a, chars, pos));
            out.extend(ref_match(b, chars, pos));
        }
        Regex::Opt(inner) => {
            out.push(pos);
            out.extend(ref_match(inner, chars, pos));
        }
        Regex::Star(inner) => {
            let mut cur = vec![pos];
            let mut all = vec![pos];
            while !cur.is_empty() {
                let mut nxt = Vec::new();
                for x in cur {
                    for y in ref_match(inner, chars, x) {
                        if !all.contains(&y) {
                            all.push(y);
                            nxt.push(y);
                        }
                    }
                }
                cur = nxt;
            }
            out = all;
        }
        Regex::Plus(inner) => {
            let first = ref_match(inner, chars, pos);
            let mut cur = first.clone();
            let mut all = first;
            while !cur.is_empty() {
                let mut nxt = Vec::new();
                for x in cur {
                    for y in ref_match(inner, chars, x) {
                        if !all.contains(&y) {
                            all.push(y);
                            nxt.push(y);
                        }
                    }
                }
                cur = nxt;
            }
            out = all;
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn test_nfa_quantifiers_and_64_random_checks() {
    // Plus must reject empty string; Opt must accept empty string
    let plus_a = Nfa::compile(&Regex::Plus(Box::new(Regex::Lit('a'))));
    assert!(!plus_a.is_full_match(""));
    assert!(plus_a.is_full_match("a"));
    let opt_b = Nfa::compile(&Regex::Opt(Box::new(Regex::Lit('b'))));
    assert!(opt_b.is_full_match(""));
    assert!(opt_b.is_full_match("b"));

    // Nested nullable star must not hang!
    let nested = Regex::Star(Box::new(Regex::Star(Box::new(Regex::Lit('a')))));
    let nfa_nested = Nfa::compile(&nested);
    assert!(nfa_nested.is_full_match(""));
    assert!(nfa_nested.is_full_match("aaa"));
    assert!(!nfa_nested.is_full_match("aab"));

    let patterns = vec![
        Regex::Plus(Box::new(Regex::Lit('a'))),
        Regex::Opt(Box::new(Regex::Lit('b'))),
        Regex::Concat(vec![
            Regex::Plus(Box::new(Regex::Alt(Box::new(Regex::Lit('a')), Box::new(Regex::Lit('b'))))),
            Regex::Opt(Box::new(Regex::Lit('c'))),
        ]),
        Regex::Star(Box::new(Regex::Opt(Box::new(Regex::Any)))),
        Regex::Concat(vec![
            Regex::Opt(Box::new(Regex::Lit('a'))),
            Regex::Plus(Box::new(Regex::Lit('b'))),
            Regex::Star(Box::new(Regex::Lit('a'))),
        ]),
    ];

    let mut seed: u64 = 0x5FA0_0020_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };
    let alphabet = ['a', 'b', 'c'];

    for trial in 0..64usize {
        let re = &patterns[trial % patterns.len()];
        let nfa = Nfa::compile(re);
        let len = (next_u64() as usize) % 7;
        let mut s = String::new();
        for _ in 0..len {
            s.push(alphabet[(next_u64() as usize) % alphabet.len()]);
        }
        let chars: Vec<char> = s.chars().collect();
        let expected = ref_match(re, &chars, 0).contains(&chars.len());
        assert_eq!(nfa.is_full_match(&s), expected, "pattern {} on {:?}", trial % patterns.len(), s);
    }
}"#.into(),
        },

        // 21. Token-bucket rate limiter overflow & clock-skew bug
        H1CTask {
            task_id: "h3b_21_token_bucket_limiter".into(),
            category: "rate_limiter".into(),
            support_mod: "bucket_cfg".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BucketConfig {
    /// Maximum burst capacity in whole tokens.
    pub capacity: u64,
    /// Refill rate in tokens per second.
    pub refill_per_sec: u64,
}"#.into(),
            target_mod: "limiter".into(),
            buggy_target_source: r#"use crate::bucket_cfg::BucketConfig;

/// Fixed-point millisecond-precision token bucket rate limiter (`1 token = 1000 milli-tokens`).
#[derive(Debug, Clone)]
pub struct TokenBucket {
    cfg: BucketConfig,
    milli_tokens: u128,
    last_ts_ms: u64,
}

impl TokenBucket {
    pub fn new(cfg: BucketConfig, start_ts_ms: u64) -> Self {
        Self {
            cfg,
            milli_tokens: (cfg.capacity as u128) * 1000,
            last_ts_ms: start_ts_ms,
        }
    }

    pub fn refill(&mut self, now_ms: u64) {
        // BUG 1: panics or wraps if `now_ms < self.last_ts_ms` (clock skew)
        let dt = now_ms.wrapping_sub(self.last_ts_ms);
        // BUG 2: u64 multiplication overflows for large `dt` or `refill_per_sec`
        let added = dt.wrapping_mul(self.cfg.refill_per_sec) as u128;
        self.milli_tokens += added;
        // BUG 3: forgets to clamp `milli_tokens` to `capacity * 1000`!
        self.last_ts_ms = now_ms;
    }

    pub fn try_acquire(&mut self, now_ms: u64, cost: u64) -> bool {
        self.refill(now_ms);
        let need = (cost as u128) * 1000;
        if self.milli_tokens >= need {
            self.milli_tokens -= need;
            true
        } else {
            false
        }
    }

    pub fn available_tokens(&self) -> u64 {
        (self.milli_tokens / 1000) as u64
    }
}"#.into(),
            golden_target_source: r#"use crate::bucket_cfg::BucketConfig;

/// Fixed-point millisecond-precision token bucket rate limiter (`1 token = 1000 milli-tokens`).
#[derive(Debug, Clone)]
pub struct TokenBucket {
    cfg: BucketConfig,
    milli_tokens: u128,
    last_ts_ms: u64,
}

impl TokenBucket {
    pub fn new(cfg: BucketConfig, start_ts_ms: u64) -> Self {
        Self {
            cfg,
            milli_tokens: (cfg.capacity as u128) * 1000,
            last_ts_ms: start_ts_ms,
        }
    }

    pub fn refill(&mut self, now_ms: u64) {
        if now_ms <= self.last_ts_ms {
            return;
        }
        let dt = (now_ms - self.last_ts_ms) as u128;
        let max_milli = (self.cfg.capacity as u128) * 1000;
        let added = dt.saturating_mul(self.cfg.refill_per_sec as u128);
        self.milli_tokens = self.milli_tokens.saturating_add(added).min(max_milli);
        self.last_ts_ms = now_ms;
    }

    pub fn try_acquire(&mut self, now_ms: u64, cost: u64) -> bool {
        self.refill(now_ms);
        let need = (cost as u128) * 1000;
        if self.milli_tokens >= need {
            self.milli_tokens -= need;
            true
        } else {
            false
        }
    }

    pub fn available_tokens(&self) -> u64 {
        (self.milli_tokens / 1000) as u64
    }
}"#.into(),
            bug_report: "TokenBucket mishandles idle periods, large time deltas, and non-monotonic timestamps: (1) tokens accumulate past `capacity` instead of clamping at burst cap, (2) large `dt * refill_per_sec` overflows u64, and (3) backward clock timestamps (`now_ms < last_ts_ms`) wrap around and grant bogus tokens instead of treating elapsed time as 0 without moving `last_ts_ms` backward.".into(),
            hidden_tests_source: r#"use crate::bucket_cfg::BucketConfig;
use crate::limiter::TokenBucket;

#[test]
fn test_token_bucket_corners_and_64_random_traces() {
    // Clock skew must not grant tokens or rewind last_ts_ms
    let mut b = TokenBucket::new(BucketConfig { capacity: 10, refill_per_sec: 5 }, 1000);
    assert!(b.try_acquire(1000, 10));
    assert_eq!(b.available_tokens(), 0);
    assert!(!b.try_acquire(900, 1));
    assert_eq!(b.available_tokens(), 0);
    // Huge dt overflow test
    assert!(b.try_acquire(u64::MAX, 10));
    assert_eq!(b.available_tokens(), 0);

    let mut seed: u64 = 0x706E_0021_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let cap = 1 + (next_u64() % 50);
        let rate = 1 + (next_u64() % 100_000);
        let mut ts = 10_000u64;
        let mut tb = TokenBucket::new(BucketConfig { capacity: cap, refill_per_sec: rate }, ts);
        let mut ref_milli = (cap as u128) * 1000;
        let mut ref_ts = ts;

        for _ in 0..32 {
            let skew = (next_u64() % 6) == 0;
            let now = if skew {
                ts.saturating_sub(next_u64() % 500)
            } else {
                let jump = if (next_u64() % 10) == 0 { 10_000_000_000_000u64 } else { next_u64() % 2000 };
                ts = ts.saturating_add(jump);
                ts
            };
            let cost = next_u64() % (cap + 4);
            if now > ref_ts {
                let dt = (now - ref_ts) as u128;
                ref_milli = ref_milli.saturating_add(dt.saturating_mul(rate as u128)).min((cap as u128) * 1000);
                ref_ts = now;
            }
            let exp_ok = if ref_milli >= (cost as u128) * 1000 {
                ref_milli -= (cost as u128) * 1000;
                true
            } else {
                false
            };
            assert_eq!(tb.try_acquire(now, cost), exp_ok, "trial {trial}");
            assert_eq!(tb.available_tokens(), (ref_milli / 1000) as u64, "trial {trial}");
        }
    }
}"#.into(),
        },

        // 22. JSON unicode escape & UTF-16 surrogate pair parser bug
        H1CTask {
            task_id: "h3b_22_json_unicode_parser".into(),
            category: "json_parser".into(),
            support_mod: "json_types".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JsonVal>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonError {
    UnexpectedEof,
    InvalidSyntax,
    InvalidEscape,
    TrailingGarbage,
}"#.into(),
            target_mod: "parser".into(),
            buggy_target_source: r#"use crate::json_types::{JsonError, JsonVal};

pub fn parse_json(input: &str) -> Result<JsonVal, JsonError> {
    let mut p = Parser { bytes: input.as_bytes(), pos: 0 };
    let val = p.parse_value()?;
    // BUG 1: ignores trailing non-whitespace garbage!
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, JsonError> {
        self.skip_ws();
        match self.peek().ok_or(JsonError::UnexpectedEof)? {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(JsonError::InvalidSyntax)
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(JsonError::InvalidSyntax)
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(JsonError::InvalidSyntax)
                }
            }
            b'"' => self.parse_string().map(JsonVal::Str),
            b'[' => self.parse_array(),
            b'-' | b'0'..=b'9' => self.parse_int().map(JsonVal::Int),
            _ => Err(JsonError::InvalidSyntax),
        }
    }

    fn parse_int(&mut self) -> Result<i64, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let d_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.pos == d_start {
            return Err(JsonError::InvalidSyntax);
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| JsonError::InvalidSyntax)?;
        s.parse::<i64>().map_err(|_| JsonError::InvalidSyntax)
    }

    fn parse_array(&mut self) -> Result<JsonVal, JsonError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(JsonError::InvalidSyntax),
            }
        }
    }

    fn read_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(JsonError::InvalidEscape);
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|_| JsonError::InvalidEscape)?;
        let v = u16::from_str_radix(s, 16).map_err(|_| JsonError::InvalidEscape)?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(JsonError::InvalidEscape);
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            // BUG 2: does not combine UTF-16 high+low surrogate pairs (`\uD800..\uDBFF` + `\uDC00..\uDFFF`)
                            let code = self.read_hex4()?;
                            let ch = char::from_u32(code as u32).ok_or(JsonError::InvalidEscape)?;
                            out.push(ch);
                        }
                        _ => return Err(JsonError::InvalidEscape),
                    }
                }
                0x00..=0x1F => return Err(JsonError::InvalidSyntax),
                _ => {
                    // Preserve UTF-8 scalar
                    self.pos -= 1;
                    let rem = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| JsonError::InvalidSyntax)?;
                    let ch = rem.chars().next().ok_or(JsonError::UnexpectedEof)?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(JsonError::UnexpectedEof)
    }
}"#.into(),
            golden_target_source: r#"use crate::json_types::{JsonError, JsonVal};

pub fn parse_json(input: &str) -> Result<JsonVal, JsonError> {
    let mut p = Parser { bytes: input.as_bytes(), pos: 0 };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(JsonError::TrailingGarbage);
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, JsonError> {
        self.skip_ws();
        match self.peek().ok_or(JsonError::UnexpectedEof)? {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(JsonError::InvalidSyntax)
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(JsonError::InvalidSyntax)
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(JsonError::InvalidSyntax)
                }
            }
            b'"' => self.parse_string().map(JsonVal::Str),
            b'[' => self.parse_array(),
            b'-' | b'0'..=b'9' => self.parse_int().map(JsonVal::Int),
            _ => Err(JsonError::InvalidSyntax),
        }
    }

    fn parse_int(&mut self) -> Result<i64, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let d_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.pos == d_start {
            return Err(JsonError::InvalidSyntax);
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| JsonError::InvalidSyntax)?;
        s.parse::<i64>().map_err(|_| JsonError::InvalidSyntax)
    }

    fn parse_array(&mut self) -> Result<JsonVal, JsonError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(JsonError::InvalidSyntax),
            }
        }
    }

    fn read_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(JsonError::InvalidEscape);
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|_| JsonError::InvalidEscape)?;
        let v = u16::from_str_radix(s, 16).map_err(|_| JsonError::InvalidEscape)?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(JsonError::InvalidEscape);
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.read_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.pos + 2 > self.bytes.len()
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err(JsonError::InvalidEscape);
                                }
                                self.pos += 2;
                                let low = self.read_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(JsonError::InvalidEscape);
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp).ok_or(JsonError::InvalidEscape)?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(JsonError::InvalidEscape);
                            } else {
                                let ch = char::from_u32(code as u32).ok_or(JsonError::InvalidEscape)?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(JsonError::InvalidEscape),
                    }
                }
                0x00..=0x1F => return Err(JsonError::InvalidSyntax),
                _ => {
                    self.pos -= 1;
                    let rem = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| JsonError::InvalidSyntax)?;
                    let ch = rem.chars().next().ok_or(JsonError::UnexpectedEof)?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(JsonError::UnexpectedEof)
    }
}"#.into(),
            bug_report: "parse_json rejects valid JSON strings containing UTF-16 surrogate pairs (e.g. `\\uD83D\\uDE00` for U+1F600) and fails to return `JsonError::TrailingGarbage` when non-whitespace tokens follow the root value. Lone high/low surrogates must still return `JsonError::InvalidEscape`.".into(),
            hidden_tests_source: r#"use crate::json_types::{JsonError, JsonVal};
use crate::parser::parse_json;

#[test]
fn test_json_surrogates_and_64_random_cases() {
    assert_eq!(parse_json("\"\\uD83D\\uDE00\""), Ok(JsonVal::Str("\u{1F600}".into())));
    assert_eq!(parse_json("\"\\uD83D\""), Err(JsonError::InvalidEscape));
    assert_eq!(parse_json("\"\\uDE00\""), Err(JsonError::InvalidEscape));
    assert_eq!(parse_json("\"\\uD83D\\u0041\""), Err(JsonError::InvalidEscape));
    assert_eq!(parse_json("123 456"), Err(JsonError::TrailingGarbage));
    assert_eq!(parse_json("  [1, true, null]  \n"), Ok(JsonVal::Arr(vec![
        JsonVal::Int(1), JsonVal::Bool(true), JsonVal::Null
    ])));

    let mut seed: u64 = 0x1504_0022_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let cp = 0x10000 + ((next_u64() as u32) % 0x1FFFF);
        let ch = char::from_u32(cp).unwrap();
        let u = cp - 0x10000;
        let hi = 0xD800 + (u >> 10);
        let lo = 0xDC00 + (u & 0x3FF);
        let json_str = format!("[\"ok\", \"\\u{hi:04X}\\u{lo:04X}\", {}]", trial as i64 - 32);
        assert_eq!(
            parse_json(&json_str),
            Ok(JsonVal::Arr(vec![
                JsonVal::Str("ok".into()),
                JsonVal::Str(ch.to_string()),
                JsonVal::Int(trial as i64 - 32),
            ])),
            "trial {trial}"
        );
    }
}"#.into(),
        },

        // 23. Arena free-list allocator coalescing & double-free bug
        H1CTask {
            task_id: "h3b_23_arena_freelist_coalesce".into(),
            category: "memory_allocator".into(),
            support_mod: "arena_types".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocError {
    ZeroSize,
    OutOfMemory,
    InvalidFree,
}"#.into(),
            target_mod: "arena".into(),
            buggy_target_source: r#"use crate::arena_types::{AllocError, Block};
use std::collections::BTreeMap;

/// Deterministic first-fit free-list arena with exact bidirectional coalescing.
#[derive(Debug, Clone)]
pub struct FreeListArena {
    total_size: usize,
    /// Sorted by `offset` ascending, non-overlapping free intervals.
    free: Vec<Block>,
    /// Active allocations: `offset -> size`.
    live: BTreeMap<usize, usize>,
}

impl FreeListArena {
    pub fn new(total_size: usize) -> Self {
        let free = if total_size > 0 {
            vec![Block { offset: 0, size: total_size }]
        } else {
            Vec::new()
        };
        Self { total_size, free, live: BTreeMap::new() }
    }

    pub fn alloc(&mut self, size: usize) -> Result<Block, AllocError> {
        if size == 0 {
            return Err(AllocError::ZeroSize);
        }
        for i in 0..self.free.len() {
            if self.free[i].size >= size {
                let offset = self.free[i].offset;
                self.free[i].offset += size;
                self.free[i].size -= size;
                // BUG 1: leaves zero-sized ghost blocks in `self.free`!
                self.live.insert(offset, size);
                return Ok(Block { offset, size });
            }
        }
        Err(AllocError::OutOfMemory)
    }

    pub fn free(&mut self, offset: usize) -> Result<(), AllocError> {
        // BUG 2: does not reject unknown / double-free offsets cleanly or coalesce with left neighbor!
        let size = match self.live.remove(&offset) {
            Some(s) => s,
            None => return Ok(()),
        };
        let pos = self.free.partition_point(|b| b.offset < offset);
        self.free.insert(pos, Block { offset, size });
        // Only merges right neighbor, forgets left neighbor!
        if pos + 1 < self.free.len() && self.free[pos].offset + self.free[pos].size == self.free[pos + 1].offset {
            self.free[pos].size += self.free[pos + 1].size;
            self.free.remove(pos + 1);
        }
        Ok(())
    }

    pub fn free_blocks(&self) -> &[Block] {
        &self.free
    }

    pub fn total_size(&self) -> usize {
        self.total_size
    }
}"#.into(),
            golden_target_source: r#"use crate::arena_types::{AllocError, Block};
use std::collections::BTreeMap;

/// Deterministic first-fit free-list arena with exact bidirectional coalescing.
#[derive(Debug, Clone)]
pub struct FreeListArena {
    total_size: usize,
    /// Sorted by `offset` ascending, non-overlapping free intervals.
    free: Vec<Block>,
    /// Active allocations: `offset -> size`.
    live: BTreeMap<usize, usize>,
}

impl FreeListArena {
    pub fn new(total_size: usize) -> Self {
        let free = if total_size > 0 {
            vec![Block { offset: 0, size: total_size }]
        } else {
            Vec::new()
        };
        Self { total_size, free, live: BTreeMap::new() }
    }

    pub fn alloc(&mut self, size: usize) -> Result<Block, AllocError> {
        if size == 0 {
            return Err(AllocError::ZeroSize);
        }
        for i in 0..self.free.len() {
            if self.free[i].size >= size {
                let offset = self.free[i].offset;
                if self.free[i].size == size {
                    self.free.remove(i);
                } else {
                    self.free[i].offset += size;
                    self.free[i].size -= size;
                }
                self.live.insert(offset, size);
                return Ok(Block { offset, size });
            }
        }
        Err(AllocError::OutOfMemory)
    }

    pub fn free(&mut self, offset: usize) -> Result<(), AllocError> {
        let size = self.live.remove(&offset).ok_or(AllocError::InvalidFree)?;
        let mut pos = self.free.partition_point(|b| b.offset < offset);
        self.free.insert(pos, Block { offset, size });
        if pos > 0
            && self.free[pos - 1].offset + self.free[pos - 1].size == self.free[pos].offset
        {
            self.free[pos - 1].size += self.free[pos].size;
            self.free.remove(pos);
            pos -= 1;
        }
        if pos + 1 < self.free.len()
            && self.free[pos].offset + self.free[pos].size == self.free[pos + 1].offset
        {
            self.free[pos].size += self.free[pos + 1].size;
            self.free.remove(pos + 1);
        }
        Ok(())
    }

    pub fn free_blocks(&self) -> &[Block] {
        &self.free
    }

    pub fn total_size(&self) -> usize {
        self.total_size
    }
}"#.into(),
            bug_report: "FreeListArena suffers fragmentation and invalid-free bugs: (1) freeing a block adjacent to a preceding free block fails to coalesce leftward (so freeing all blocks fails to recover a single full-size block), (2) exact-fit allocations leave zero-sized entries in `free_blocks()`, and (3) double-free or unknown offsets return `Ok(())` instead of `Err(AllocError::InvalidFree)`.".into(),
            hidden_tests_source: r#"use crate::arena::FreeListArena;
use crate::arena_types::{AllocError, Block};

#[test]
fn test_arena_coalesce_and_64_random_workloads() {
    let mut a = FreeListArena::new(100);
    assert_eq!(a.alloc(0), Err(AllocError::ZeroSize));
    let b1 = a.alloc(40).unwrap();
    let b2 = a.alloc(60).unwrap();
    assert!(a.free_blocks().is_empty());
    assert_eq!(a.free(b1.offset), Ok(()));
    assert_eq!(a.free(b1.offset), Err(AllocError::InvalidFree));
    assert_eq!(a.free(b2.offset), Ok(()));
    assert_eq!(a.free_blocks(), &[Block { offset: 0, size: 100 }]);

    let mut seed: u64 = 0xA2EA_0023_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let cap = 64 + (trial % 64) * 4;
        let mut arena = FreeListArena::new(cap);
        let mut live: Vec<Block> = Vec::new();
        for _ in 0..48 {
            if live.is_empty() || (next_u64() % 3) != 0 {
                let sz = 1 + ((next_u64() as usize) % 24);
                if let Ok(blk) = arena.alloc(sz) {
                    assert!(blk.offset + blk.size <= cap);
                    for o in &live {
                        assert!(blk.offset + blk.size <= o.offset || o.offset + o.size <= blk.offset);
                    }
                    live.push(blk);
                }
            } else {
                let idx = (next_u64() as usize) % live.len();
                let blk = live.swap_remove(idx);
                assert_eq!(arena.free(blk.offset), Ok(()));
                assert_eq!(arena.free(blk.offset), Err(AllocError::InvalidFree));
            }
            // Free list invariants: strictly positive sizes, sorted, non-adjacent
            let fb = arena.free_blocks();
            for w in fb {
                assert!(w.size > 0);
            }
            for w in fb.windows(2) {
                assert!(w[0].offset + w[0].size < w[1].offset, "uncoalesced blocks: {fb:?}");
            }
            let sum_free: usize = fb.iter().map(|b| b.size).sum();
            let sum_live: usize = live.iter().map(|b| b.size).sum();
            assert_eq!(sum_free + sum_live, cap);
        }
        for blk in live {
            assert_eq!(arena.free(blk.offset), Ok(()));
        }
        assert_eq!(arena.free_blocks(), &[Block { offset: 0, size: cap }]);
    }
}"#.into(),
        },

        // 24. Raft AppendEntries log-term conflict & commit_index bug
        H1CTask {
            task_id: "h3b_24_raft_log_conflict".into(),
            category: "consensus_raft".into(),
            support_mod: "raft_rpc".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub term: u64,
    pub cmd: u64,
}

#[derive(Debug, Clone)]
pub struct AppendEntriesReq {
    pub leader_term: u64,
    /// 1-based index immediately preceding new entries (`0` means start of log).
    pub prev_log_index: usize,
    /// Term at `prev_log_index` (`0` when `prev_log_index == 0`).
    pub prev_log_term: u64,
    pub entries: Vec<LogEntry>,
    pub leader_commit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppendEntriesResp {
    pub term: u64,
    pub success: bool,
    pub match_index: usize,
}"#.into(),
            target_mod: "raft_follower".into(),
            buggy_target_source: r#"use crate::raft_rpc::{AppendEntriesReq, AppendEntriesResp, LogEntry};

/// Minimal Raft follower log-replication state machine (1-based log indexing).
#[derive(Debug, Clone)]
pub struct RaftFollower {
    pub current_term: u64,
    /// Stored 0-indexed (`log[i]` is 1-based index `i + 1`).
    pub log: Vec<LogEntry>,
    pub commit_index: usize,
}

impl RaftFollower {
    pub fn new(current_term: u64) -> Self {
        Self {
            current_term,
            log: Vec::new(),
            commit_index: 0,
        }
    }

    pub fn handle_append_entries(&mut self, req: &AppendEntriesReq) -> AppendEntriesResp {
        if req.leader_term < self.current_term {
            return AppendEntriesResp {
                term: self.current_term,
                success: false,
                match_index: 0,
            };
        }
        if req.leader_term > self.current_term {
            self.current_term = req.leader_term;
        }

        if req.prev_log_index > 0 {
            if req.prev_log_index > self.log.len()
                || self.log[req.prev_log_index - 1].term != req.prev_log_term
            {
                return AppendEntriesResp {
                    term: self.current_term,
                    success: false,
                    match_index: 0,
                };
            }
        }

        // BUG 1: unconditionally truncates follower suffix even when entries already match!
        // That destroys valid uncommitted/committed entries when an out-of-order shorter RPC arrives!
        self.log.truncate(req.prev_log_index);
        self.log.extend(req.entries.iter().cloned());

        let last_new_index = req.prev_log_index + req.entries.len();
        // BUG 2: advances commit_index to `min(leader_commit, self.log.len())` instead of
        // `min(leader_commit, last_new_index)` and allows decreasing commit_index!
        self.commit_index = req.leader_commit.min(self.log.len());

        AppendEntriesResp {
            term: self.current_term,
            success: true,
            match_index: last_new_index,
        }
    }
}"#.into(),
            golden_target_source: r#"use crate::raft_rpc::{AppendEntriesReq, AppendEntriesResp, LogEntry};

/// Minimal Raft follower log-replication state machine (1-based log indexing).
#[derive(Debug, Clone)]
pub struct RaftFollower {
    pub current_term: u64,
    /// Stored 0-indexed (`log[i]` is 1-based index `i + 1`).
    pub log: Vec<LogEntry>,
    pub commit_index: usize,
}

impl RaftFollower {
    pub fn new(current_term: u64) -> Self {
        Self {
            current_term,
            log: Vec::new(),
            commit_index: 0,
        }
    }

    pub fn handle_append_entries(&mut self, req: &AppendEntriesReq) -> AppendEntriesResp {
        if req.leader_term < self.current_term {
            return AppendEntriesResp {
                term: self.current_term,
                success: false,
                match_index: 0,
            };
        }
        if req.leader_term > self.current_term {
            self.current_term = req.leader_term;
        }

        if req.prev_log_index > 0
            && (req.prev_log_index > self.log.len()
                || self.log[req.prev_log_index - 1].term != req.prev_log_term)
        {
            return AppendEntriesResp {
                term: self.current_term,
                success: false,
                match_index: 0,
            };
        }

        let mut idx = req.prev_log_index;
        for (off, entry) in req.entries.iter().enumerate() {
            let pos = req.prev_log_index + off;
            if pos < self.log.len() {
                if self.log[pos].term != entry.term {
                    self.log.truncate(pos);
                    self.log.push(entry.clone());
                }
            } else {
                self.log.push(entry.clone());
            }
            idx = pos + 1;
        }

        if req.leader_commit > self.commit_index {
            self.commit_index = self.commit_index.max(req.leader_commit.min(idx));
        }

        AppendEntriesResp {
            term: self.current_term,
            success: true,
            match_index: idx,
        }
    }
}"#.into(),
            bug_report: "RaftFollower violates Raft §5.3 log safety on reordered/stale AppendEntries RPCs: (1) receiving a shorter matching AppendEntries prefix truncates newer already-replicated suffix entries instead of only truncating on a conflicting term, (2) `commit_index` can decrease or advance beyond `last_new_index` (the index of the last entry confirmed by the RPC, or `prev_log_index` for an empty heartbeat).".into(),
            hidden_tests_source: r#"use crate::raft_follower::RaftFollower;
use crate::raft_rpc::{AppendEntriesReq, LogEntry};

#[test]
fn test_raft_follower_safety_and_64_random_rpcs() {
    let mut f = RaftFollower::new(1);
    let r1 = f.handle_append_entries(&AppendEntriesReq {
        leader_term: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: vec![
            LogEntry { term: 2, cmd: 10 },
            LogEntry { term: 2, cmd: 20 },
            LogEntry { term: 2, cmd: 30 },
        ],
        leader_commit: 2,
    });
    assert!(r1.success);
    assert_eq!(f.log.len(), 3);
    assert_eq!(f.commit_index, 2);

    // Delayed shorter RPC from same leader must NOT truncate entry 3 or lower commit_index!
    let r2 = f.handle_append_entries(&AppendEntriesReq {
        leader_term: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: vec![LogEntry { term: 2, cmd: 10 }],
        leader_commit: 1,
    });
    assert!(r2.success);
    assert_eq!(f.log.len(), 3);
    assert_eq!(f.commit_index, 2);

    // Heartbeat with prev_log_index=1 and leader_commit=3 must NOT commit unverified entry 3
    let r3 = f.handle_append_entries(&AppendEntriesReq {
        leader_term: 2,
        prev_log_index: 1,
        prev_log_term: 2,
        entries: vec![],
        leader_commit: 3,
    });
    assert!(r3.success);
    assert_eq!(f.commit_index, 2);

    // Conflicting term at index 2 MUST truncate index 2..
    let r4 = f.handle_append_entries(&AppendEntriesReq {
        leader_term: 3,
        prev_log_index: 1,
        prev_log_term: 2,
        entries: vec![LogEntry { term: 3, cmd: 99 }],
        leader_commit: 2,
    });
    assert!(r4.success);
    assert_eq!(f.log, vec![LogEntry { term: 2, cmd: 10 }, LogEntry { term: 3, cmd: 99 }]);

    // 64 randomized RPC traces verified against independent reference state
    let mut seed: u64 = 0x2AF7_0024_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };
    for trial in 0..64usize {
        let mut dut = RaftFollower::new(1);
        let mut ref_term = 1u64;
        let mut ref_log: Vec<LogEntry> = Vec::new();
        let mut ref_commit = 0usize;

        for _ in 0..20 {
            let leader_term = ref_term.saturating_sub((next_u64() % 2)) + (next_u64() % 2);
            let prev_idx = (next_u64() as usize) % (ref_log.len() + 2);
            let prev_term = if prev_idx == 0 {
                0
            } else if prev_idx <= ref_log.len() && (next_u64() % 4) != 0 {
                ref_log[prev_idx - 1].term
            } else {
                leader_term
            };
            let n_ent = (next_u64() as usize) % 4;
            let mut entries = Vec::new();
            for j in 0..n_ent {
                let t = if prev_idx + j < ref_log.len() && (next_u64() % 2) == 0 {
                    ref_log[prev_idx + j].term
                } else {
                    leader_term
                };
                entries.push(LogEntry { term: t, cmd: next_u64() % 100 });
            }
            let leader_commit = (next_u64() as usize) % (ref_log.len() + n_ent + 2);
            let req = AppendEntriesReq {
                leader_term,
                prev_log_index: prev_idx,
                prev_log_term: prev_term,
                entries: entries.clone(),
                leader_commit,
            };
            let got = dut.handle_append_entries(&req);

            let exp_ok = if leader_term < ref_term {
                false
            } else {
                if leader_term > ref_term {
                    ref_term = leader_term;
                }
                if prev_idx > 0 && (prev_idx > ref_log.len() || ref_log[prev_idx - 1].term != prev_term) {
                    false
                } else {
                    for (off, e) in entries.iter().enumerate() {
                        let p = prev_idx + off;
                        if p < ref_log.len() {
                            if ref_log[p].term != e.term {
                                ref_log.truncate(p);
                                ref_log.push(e.clone());
                            }
                        } else {
                            ref_log.push(e.clone());
                        }
                    }
                    let last_new = prev_idx + entries.len();
                    if leader_commit > ref_commit {
                        ref_commit = ref_commit.max(leader_commit.min(last_new));
                    }
                    true
                }
            };
            assert_eq!(got.success, exp_ok, "trial {trial}");
            assert_eq!(dut.current_term, ref_term, "trial {trial}");
            assert_eq!(dut.log, ref_log, "trial {trial}");
            assert_eq!(dut.commit_index, ref_commit, "trial {trial}");
        }
    }
}"#.into(),
        },
    ]
}

fn build_h3b_new_part2() -> Vec<H1CTask> {
    vec![
        // 25. Bloom filter + HyperLogLog register bit-mask & merge bug
        H1CTask {
            task_id: "h3b_25_bloom_hyperloglog_bits".into(),
            category: "probabilistic_ds".into(),
            support_mod: "hash_pair".into(),
            support_source: r#"pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn hash_item(item: u64) -> (u64, u64) {
    let h1 = splitmix64(item ^ 0xA5A5_5A5A_F0F0_0F0F);
    let h2 = splitmix64(h1 ^ 0x5555_AAAA_3333_CCCC) | 1;
    (h1, h2)
}"#.into(),
            target_mod: "sketches".into(),
            buggy_target_source: r#"use crate::hash_pair::hash_item;

#[derive(Debug, Clone)]
pub struct BloomFilter {
    num_bits: usize,
    k: usize,
    words: Vec<u64>,
}

impl BloomFilter {
    pub fn new(num_bits: usize, k: usize) -> Self {
        let nb = num_bits.max(64);
        let nw = nb.div_ceil(64);
        Self {
            num_bits: nb,
            k: k.max(1),
            words: vec![0u64; nw],
        }
    }

    pub fn insert(&mut self, item: u64) {
        let (h1, h2) = hash_item(item);
        for i in 0..self.k {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.num_bits;
            // BUG 1: uses `bit % 64` as word index and `bit / 64` as shift, or wrong mask!
            let word = bit / 64;
            let shift = (bit % 63) as u32;
            self.words[word] |= 1u64 << shift;
        }
    }

    pub fn might_contain(&self, item: u64) -> bool {
        let (h1, h2) = hash_item(item);
        for i in 0..self.k {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.num_bits;
            let word = bit / 64;
            let shift = (bit % 64) as u32;
            if (self.words[word] & (1u64 << shift)) == 0 {
                return false;
            }
        }
        true
    }

    pub fn union_in_place(&mut self, other: &Self) -> bool {
        if self.num_bits != other.num_bits || self.k != other.k {
            return false;
        }
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            // BUG 2: uses `&=` instead of `|=` for union!
            *a &= *b;
        }
        true
    }
}

/// HyperLogLog register array with `p` precision bits (`m = 1 << p` registers).
#[derive(Debug, Clone)]
pub struct HllRegisters {
    pub p: u32,
    pub regs: Vec<u8>,
}

impl HllRegisters {
    pub fn new(p: u32) -> Self {
        let p = p.clamp(4, 12);
        Self {
            p,
            regs: vec![0u8; 1usize << p],
        }
    }

    pub fn observe_hash(&mut self, h: u64) {
        let idx = (h >> (64 - self.p)) as usize;
        let rem_bits = 64 - self.p;
        let rem = h << self.p;
        // BUG 3: when `rem == 0`, `leading_zeros()` is 64 instead of clamping to `rem_bits`!
        let rho = (rem.leading_zeros() + 1) as u8;
        if rho > self.regs[idx] {
            self.regs[idx] = rho;
        }
        let _ = rem_bits;
    }

    pub fn merge_in_place(&mut self, other: &Self) -> bool {
        if self.p != other.p {
            return false;
        }
        for (a, b) in self.regs.iter_mut().zip(other.regs.iter()) {
            // BUG 4: sums registers instead of taking elementwise max!
            *a = a.saturating_add(*b);
        }
        true
    }
}"#.into(),
            golden_target_source: r#"use crate::hash_pair::hash_item;

#[derive(Debug, Clone)]
pub struct BloomFilter {
    num_bits: usize,
    k: usize,
    words: Vec<u64>,
}

impl BloomFilter {
    pub fn new(num_bits: usize, k: usize) -> Self {
        let nb = num_bits.max(64);
        let nw = nb.div_ceil(64);
        Self {
            num_bits: nb,
            k: k.max(1),
            words: vec![0u64; nw],
        }
    }

    pub fn insert(&mut self, item: u64) {
        let (h1, h2) = hash_item(item);
        for i in 0..self.k {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.num_bits;
            let word = bit / 64;
            let shift = (bit % 64) as u32;
            self.words[word] |= 1u64 << shift;
        }
    }

    pub fn might_contain(&self, item: u64) -> bool {
        let (h1, h2) = hash_item(item);
        for i in 0..self.k {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.num_bits;
            let word = bit / 64;
            let shift = (bit % 64) as u32;
            if (self.words[word] & (1u64 << shift)) == 0 {
                return false;
            }
        }
        true
    }

    pub fn union_in_place(&mut self, other: &Self) -> bool {
        if self.num_bits != other.num_bits || self.k != other.k {
            return false;
        }
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a |= *b;
        }
        true
    }
}

/// HyperLogLog register array with `p` precision bits (`m = 1 << p` registers).
#[derive(Debug, Clone)]
pub struct HllRegisters {
    pub p: u32,
    pub regs: Vec<u8>,
}

impl HllRegisters {
    pub fn new(p: u32) -> Self {
        let p = p.clamp(4, 12);
        Self {
            p,
            regs: vec![0u8; 1usize << p],
        }
    }

    pub fn observe_hash(&mut self, h: u64) {
        let idx = (h >> (64 - self.p)) as usize;
        let rem_bits = 64 - self.p;
        let rem = h << self.p;
        let lz = rem.leading_zeros().min(rem_bits);
        let rho = (lz + 1) as u8;
        if rho > self.regs[idx] {
            self.regs[idx] = rho;
        }
    }

    pub fn merge_in_place(&mut self, other: &Self) -> bool {
        if self.p != other.p {
            return false;
        }
        for (a, b) in self.regs.iter_mut().zip(other.regs.iter()) {
            *a = (*a).max(*b);
        }
        true
    }
}"#.into(),
            bug_report: "BloomFilter and HllRegisters violate fundamental sketch invariants: (1) BloomFilter produces false negatives for inserted items and `union_in_place` erases bits instead of forming the set union, (2) HllRegisters::observe_hash records `rho > (64 - p) + 1` when all remaining bits are zero, and (3) `HllRegisters::merge_in_place` is not idempotent (merging identical sketches doubles register values instead of taking elementwise max).".into(),
            hidden_tests_source: r#"use crate::sketches::{BloomFilter, HllRegisters};

#[test]
fn test_bloom_and_hll_64_random_properties() {
    let mut hll = HllRegisters::new(6);
    // All remaining 58 bits are zero -> rho must be 58 + 1 = 59, NOT 65!
    hll.observe_hash(3u64 << 58);
    assert_eq!(hll.regs[3], 59);
    let clone = hll.clone();
    assert!(hll.merge_in_place(&clone));
    assert_eq!(hll.regs[3], 59);

    let mut seed: u64 = 0xB100_0025_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let nb = 128 + (trial % 4) * 192;
        let k = 2 + (trial % 4);
        let mut bf1 = BloomFilter::new(nb, k);
        let mut bf2 = BloomFilter::new(nb, k);
        let mut items1 = Vec::new();
        let mut items2 = Vec::new();
        for _ in 0..16 {
            let a = next_u64();
            let b = next_u64();
            bf1.insert(a);
            bf2.insert(b);
            items1.push(a);
            items2.push(b);
        }
        for &x in &items1 {
            assert!(bf1.might_contain(x), "false negative on bf1 trial {trial}");
        }
        assert!(bf1.union_in_place(&bf2));
        for &x in items1.iter().chain(items2.iter()) {
            assert!(bf1.might_contain(x), "false negative after union trial {trial}");
        }

        let p = 4 + ((trial % 5) as u32);
        let mut ha = HllRegisters::new(p);
        let mut hb = HllRegisters::new(p);
        let mut hc = HllRegisters::new(p);
        for _ in 0..20 {
            let x = if (next_u64() % 8) == 0 {
                (next_u64() & ((1u64 << p) - 1)) << (64 - p)
            } else {
                next_u64()
            };
            let y = next_u64();
            ha.observe_hash(x);
            hb.observe_hash(y);
            hc.observe_hash(x);
            hc.observe_hash(y);
        }
        assert!(ha.merge_in_place(&hb));
        assert_eq!(ha.regs, hc.regs, "HLL merge mismatch on trial {trial}");
        for &r in &ha.regs {
            assert!(r <= (64 - p + 1) as u8);
        }
    }
}"#.into(),
        },

        // 26. LZ77 sliding-window overlapping back-reference codec bug
        H1CTask {
            task_id: "h3b_26_lz77_window_codec".into(),
            category: "compression".into(),
            support_mod: "lz_token".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LzToken {
    Lit(u8),
    /// Copy `len` bytes starting `dist` bytes behind current output end (`dist >= 1`, `len >= 1`).
    /// Note: `len` MAY exceed `dist` (overlapping run-length repetition!).
    Match { dist: usize, len: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LzError {
    InvalidDistance,
    ZeroLength,
}"#.into(),
            target_mod: "lz77".into(),
            buggy_target_source: r#"use crate::lz_token::{LzError, LzToken};

pub fn lz77_decode(tokens: &[LzToken]) -> Result<Vec<u8>, LzError> {
    let mut out = Vec::new();
    for &tok in tokens {
        match tok {
            LzToken::Lit(b) => out.push(b),
            LzToken::Match { dist, len } => {
                if dist == 0 || dist > out.len() {
                    return Err(LzError::InvalidDistance);
                }
                if len == 0 {
                    return Err(LzError::ZeroLength);
                }
                // BUG 1: fails on overlapping back-references (`len > dist`), truncating or panicking!
                let start = out.len() - dist;
                let end = (start + len).min(out.len());
                let slice = out[start..end].to_vec();
                out.extend_from_slice(&slice);
            }
        }
    }
    Ok(out)
}

pub fn lz77_encode(input: &[u8], window: usize) -> Vec<LzToken> {
    let win = window.max(1);
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let w_start = pos.saturating_sub(win);
        let mut best_dist = 0usize;
        let mut best_len = 0usize;
        for cand in w_start..pos {
            let mut l = 0usize;
            // BUG 2: restricts match length to `pos - cand`, preventing overlapping run-length matches,
            // and allows `best_dist` exceeding `win` if w_start miscalculated.
            while pos + l < input.len() && cand + l < pos && input[cand + l] == input[pos + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_dist = pos - cand;
            }
        }
        if best_len >= 3 {
            out.push(LzToken::Match { dist: best_dist, len: best_len });
            pos += best_len;
        } else {
            out.push(LzToken::Lit(input[pos]));
            pos += 1;
        }
    }
    out
}"#.into(),
            golden_target_source: r#"use crate::lz_token::{LzError, LzToken};

pub fn lz77_decode(tokens: &[LzToken]) -> Result<Vec<u8>, LzError> {
    let mut out = Vec::new();
    for &tok in tokens {
        match tok {
            LzToken::Lit(b) => out.push(b),
            LzToken::Match { dist, len } => {
                if dist == 0 || dist > out.len() {
                    return Err(LzError::InvalidDistance);
                }
                if len == 0 {
                    return Err(LzError::ZeroLength);
                }
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
        }
    }
    Ok(out)
}

pub fn lz77_encode(input: &[u8], window: usize) -> Vec<LzToken> {
    let win = window.max(1);
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let w_start = pos.saturating_sub(win);
        let mut best_dist = 0usize;
        let mut best_len = 0usize;
        for cand in w_start..pos {
            let dist = pos - cand;
            let mut l = 0usize;
            while pos + l < input.len() && input[pos + l - dist] == input[pos + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_dist = dist;
            }
        }
        if best_len >= 3 {
            out.push(LzToken::Match { dist: best_dist, len: best_len });
            pos += best_len;
        } else {
            out.push(LzToken::Lit(input[pos]));
            pos += 1;
        }
    }
    out
}"#.into(),
            bug_report: "lz77_decode corrupts/truncates outputs whenever an `LzToken::Match` has `len > dist` (overlapping RLE copy such as `Lit('a'), Match { dist: 1, len: 5 }` -> `\"aaaaaa\"`), and lz77_encode fails to emit overlapping matches on repetitive runs (e.g. `b\"aaaaaaaaaa\"` must compress to `<= 2` tokens).".into(),
            hidden_tests_source: r#"use crate::lz77::{lz77_decode, lz77_encode};
use crate::lz_token::{LzError, LzToken};

#[test]
fn test_lz77_overlap_and_64_random_roundtrips() {
    let rle = vec![LzToken::Lit(b'x'), LzToken::Match { dist: 1, len: 7 }];
    assert_eq!(lz77_decode(&rle).unwrap(), b"xxxxxxxx");
    let ab = vec![LzToken::Lit(b'a'), LzToken::Lit(b'b'), LzToken::Match { dist: 2, len: 7 }];
    assert_eq!(lz77_decode(&ab).unwrap(), b"ababababa");
    assert_eq!(lz77_decode(&[LzToken::Match { dist: 0, len: 1 }]), Err(LzError::InvalidDistance));
    assert_eq!(lz77_decode(&[LzToken::Lit(1), LzToken::Match { dist: 2, len: 1 }]), Err(LzError::InvalidDistance));
    assert_eq!(lz77_decode(&[LzToken::Lit(1), LzToken::Match { dist: 1, len: 0 }]), Err(LzError::ZeroLength));

    let enc_run = lz77_encode(b"aaaaaaaaaaaaaaaaaaaa", 8);
    assert!(enc_run.len() <= 2, "expected overlapping RLE compression, got {enc_run:?}");
    assert_eq!(lz77_decode(&enc_run).unwrap(), b"aaaaaaaaaaaaaaaaaaaa");

    let mut seed: u64 = 0x1277_0026_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };
    for trial in 0..64usize {
        let len = (next_u64() as usize) % 64;
        let alpha = 2 + ((trial % 5) as u8);
        let data: Vec<u8> = (0..len).map(|_| b'a' + ((next_u64() as u8) % alpha)).collect();
        let win = 4 + (trial % 16);
        let toks = lz77_encode(&data, win);
        for t in &toks {
            if let LzToken::Match { dist, len } = *t {
                assert!(dist >= 1 && dist <= win);
                assert!(len >= 3);
            }
        }
        assert_eq!(lz77_decode(&toks).unwrap(), data, "roundtrip mismatch on trial {trial}");
    }
}"#.into(),
        },

        // 27. Augmented Interval Tree overlap query bug
        H1CTask {
            task_id: "h3b_27_interval_tree_overlap".into(),
            category: "interval_tree".into(),
            support_mod: "iv_types".into(),
            support_source: r#"/// Closed interval `[lo, hi]` with `lo <= hi` and unique `id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Interval {
    pub lo: i64,
    pub hi: i64,
    pub id: u32,
}

impl Interval {
    pub fn overlaps(&self, q_lo: i64, q_hi: i64) -> bool {
        self.lo <= q_hi && q_lo <= self.hi
    }
}"#.into(),
            target_mod: "iv_tree".into(),
            buggy_target_source: r#"use crate::iv_types::Interval;

#[derive(Debug, Clone)]
struct Node {
    iv: Interval,
    max_hi: i64,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

#[derive(Debug, Clone, Default)]
pub struct IntervalTree {
    root: Option<Box<Node>>,
}

impl IntervalTree {
    pub fn new() -> Self {
        Self { root: None }
    }

    pub fn insert(&mut self, iv: Interval) {
        fn rec(cur: Option<Box<Node>>, iv: Interval) -> Box<Node> {
            let Some(mut n) = cur else {
                return Box::new(Node {
                    iv,
                    max_hi: iv.hi,
                    left: None,
                    right: None,
                });
            };
            if (iv.lo, iv.hi, iv.id) < (n.iv.lo, n.iv.hi, n.iv.id) {
                n.left = Some(rec(n.left.take(), iv));
            } else {
                n.right = Some(rec(n.right.take(), iv));
            }
            // BUG 1: forgets to update `n.max_hi` from child subtrees!
            n
        }
        let root = self.root.take();
        self.root = Some(rec(root, iv));
    }

    /// Return all stored intervals overlapping closed `[q_lo, q_hi]`, sorted by `id` ascending.
    pub fn query_overlaps(&self, q_lo: i64, q_hi: i64) -> Vec<Interval> {
        fn rec(cur: &Option<Box<Node>>, q_lo: i64, q_hi: i64, out: &mut Vec<Interval>) {
            let Some(n) = cur else { return; };
            if n.iv.overlaps(q_lo, q_hi) {
                out.push(n.iv);
            }
            // BUG 2: uses strict `>` instead of `>=`, missing endpoint-touching intervals (`left.max_hi == q_lo`)!
            if let Some(ref l) = n.left {
                if l.max_hi > q_lo {
                    rec(&n.left, q_lo, q_hi, out);
                }
            }
            // BUG 3: prunes right subtree whenever `n.iv.lo >= q_hi` instead of `n.iv.lo > q_hi`!
            if n.iv.lo < q_hi {
                rec(&n.right, q_lo, q_hi, out);
            }
        }
        let mut out = Vec::new();
        if q_lo <= q_hi {
            rec(&self.root, q_lo, q_hi, &mut out);
        }
        out.sort_by_key(|iv| iv.id);
        out
    }
}"#.into(),
            golden_target_source: r#"use crate::iv_types::Interval;

#[derive(Debug, Clone)]
struct Node {
    iv: Interval,
    max_hi: i64,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

#[derive(Debug, Clone, Default)]
pub struct IntervalTree {
    root: Option<Box<Node>>,
}

impl IntervalTree {
    pub fn new() -> Self {
        Self { root: None }
    }

    pub fn insert(&mut self, iv: Interval) {
        fn rec(cur: Option<Box<Node>>, iv: Interval) -> Box<Node> {
            let Some(mut n) = cur else {
                return Box::new(Node {
                    iv,
                    max_hi: iv.hi,
                    left: None,
                    right: None,
                });
            };
            if (iv.lo, iv.hi, iv.id) < (n.iv.lo, n.iv.hi, n.iv.id) {
                n.left = Some(rec(n.left.take(), iv));
            } else {
                n.right = Some(rec(n.right.take(), iv));
            }
            if iv.hi > n.max_hi {
                n.max_hi = iv.hi;
            }
            n
        }
        let root = self.root.take();
        self.root = Some(rec(root, iv));
    }

    /// Return all stored intervals overlapping closed `[q_lo, q_hi]`, sorted by `id` ascending.
    pub fn query_overlaps(&self, q_lo: i64, q_hi: i64) -> Vec<Interval> {
        fn rec(cur: &Option<Box<Node>>, q_lo: i64, q_hi: i64, out: &mut Vec<Interval>) {
            let Some(n) = cur else { return; };
            if n.iv.overlaps(q_lo, q_hi) {
                out.push(n.iv);
            }
            if let Some(ref l) = n.left {
                if l.max_hi >= q_lo {
                    rec(&n.left, q_lo, q_hi, out);
                }
            }
            if n.iv.lo <= q_hi {
                rec(&n.right, q_lo, q_hi, out);
            }
        }
        let mut out = Vec::new();
        if q_lo <= q_hi {
            rec(&self.root, q_lo, q_hi, &mut out);
        }
        out.sort_by_key(|iv| iv.id);
        out
    }
}"#.into(),
            bug_report: "IntervalTree::query_overlaps misses overlapping intervals stored deep in left subtrees and misses closed-endpoint boundary overlaps (`lo == q_hi` or `hi == q_lo`).".into(),
            hidden_tests_source: r#"use crate::iv_tree::IntervalTree;
use crate::iv_types::Interval;

#[test]
fn test_interval_tree_and_64_random_queries() {
    let mut seed: u64 = 0x177E_0027_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let mut tree = IntervalTree::new();
        let mut all = Vec::new();
        let n = 10 + (trial % 25);
        for id in 0..n as u32 {
            let a = ((next_u64() % 80) as i64) - 40;
            let b = a + ((next_u64() % 30) as i64);
            let iv = Interval { lo: a, hi: b, id };
            tree.insert(iv);
            all.push(iv);
        }
        for _ in 0..6 {
            let q_lo = ((next_u64() % 90) as i64) - 45;
            let q_hi = q_lo + ((next_u64() % 20) as i64);
            let mut exp: Vec<Interval> = all.iter().copied().filter(|iv| iv.overlaps(q_lo, q_hi)).collect();
            exp.sort_by_key(|iv| iv.id);
            assert_eq!(tree.query_overlaps(q_lo, q_hi), exp, "trial {trial} query [{q_lo}, {q_hi}]");
        }
    }
}"#.into(),
        },

        // 28. Minimal Edit-Script Diff (Myers/LCS diff + apply_patch) bug
        H1CTask {
            task_id: "h3b_28_myers_diff_script".into(),
            category: "diff_algorithm".into(),
            support_mod: "diff_ops".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffOp {
    Equal(u8),
    Delete(u8),
    Insert(u8),
}

pub fn apply_diff(src: &[u8], ops: &[DiffOp]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    for &op in ops {
        match op {
            DiffOp::Equal(b) => {
                if idx >= src.len() || src[idx] != b {
                    return None;
                }
                out.push(b);
                idx += 1;
            }
            DiffOp::Delete(b) => {
                if idx >= src.len() || src[idx] != b {
                    return None;
                }
                idx += 1;
            }
            DiffOp::Insert(b) => out.push(b),
        }
    }
    if idx == src.len() {
        Some(out)
    } else {
        None
    }
}"#.into(),
            target_mod: "diff_engine".into(),
            buggy_target_source: r#"use crate::diff_ops::DiffOp;

/// Compute a shortest edit script (minimum count of `Insert` + `Delete` ops) transforming `a` into `b`.
pub fn shortest_edit_script(a: &[u8], b: &[u8]) -> Vec<DiffOp> {
    let n = a.len();
    let m = b.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if a[i] == b[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    let mut ops = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n && j < m {
        if a[i] == b[j] {
            ops.push(DiffOp::Equal(a[i]));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            // BUG 1: emits Insert instead of Delete when advancing `i`!
            ops.push(DiffOp::Insert(a[i]));
            i += 1;
        } else {
            ops.push(DiffOp::Delete(b[j]));
            j += 1;
        }
    }
    // BUG 2: forgets to emit remaining tail Deletes (`i < n`) and tail Inserts (`j < m`)!
    ops
}"#.into(),
            golden_target_source: r#"use crate::diff_ops::DiffOp;

/// Compute a shortest edit script (minimum count of `Insert` + `Delete` ops) transforming `a` into `b`.
pub fn shortest_edit_script(a: &[u8], b: &[u8]) -> Vec<DiffOp> {
    let n = a.len();
    let m = b.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if a[i] == b[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    let mut ops = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n && j < m {
        if a[i] == b[j] {
            ops.push(DiffOp::Equal(a[i]));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            ops.push(DiffOp::Delete(a[i]));
            i += 1;
        } else {
            ops.push(DiffOp::Insert(b[j]));
            j += 1;
        }
    }
    while i < n {
        ops.push(DiffOp::Delete(a[i]));
        i += 1;
    }
    while j < m {
        ops.push(DiffOp::Insert(b[j]));
        j += 1;
    }
    ops
}"#.into(),
            bug_report: "shortest_edit_script emits swapped Insert/Delete operations during backtracking and drops unmatched trailing bytes from `a` or `b`, causing `apply_diff(a, &ops)` to fail or not equal `Some(b.to_vec())`.".into(),
            hidden_tests_source: r#"use crate::diff_engine::shortest_edit_script;
use crate::diff_ops::{apply_diff, DiffOp};

fn ref_lcs_len(a: &[u8], b: &[u8]) -> usize {
    let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 0..a.len() {
        for j in 0..b.len() {
            dp[i + 1][j + 1] = if a[i] == b[j] {
                dp[i][j] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    dp[a.len()][b.len()]
}

#[test]
fn test_diff_script_and_64_random_pairs() {
    let mut seed: u64 = 0xD1FF_0028_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let la = (next_u64() as usize) % 24;
        let lb = (next_u64() as usize) % 24;
        let a: Vec<u8> = (0..la).map(|_| b'a' + ((next_u64() as u8) % 4)).collect();
        let b: Vec<u8> = (0..lb).map(|_| b'a' + ((next_u64() as u8) % 4)).collect();
        let ops = shortest_edit_script(&a, &b);
        assert_eq!(apply_diff(&a, &ops).as_deref(), Some(b.as_slice()), "apply_diff failed trial {trial}");
        let edits = ops.iter().filter(|op| !matches!(op, DiffOp::Equal(_))).count();
        let min_edits = a.len() + b.len() - 2 * ref_lcs_len(&a, &b);
        assert_eq!(edits, min_edits, "non-minimal edit script on trial {trial}");
    }
}"#.into(),
        },

        // 29. Weighted Grid A* Pathfinder (admissibility & stale-entry bug)
        H1CTask {
            task_id: "h3b_29_astar_grid_pathfinder".into(),
            category: "astar_search".into(),
            support_mod: "grid_map".into(),
            support_source: r#"/// 2D weighted grid where `cell == 0` means blocked obstacle and `cell >= 1` is movement entry cost.
#[derive(Debug, Clone)]
pub struct WeightedGrid {
    pub rows: usize,
    pub cols: usize,
    pub cost: Vec<u32>,
}

impl WeightedGrid {
    pub fn new(rows: usize, cols: usize, cost: Vec<u32>) -> Self {
        assert_eq!(rows * cols, cost.len());
        Self { rows, cols, cost }
    }
    pub fn cell(&self, r: usize, c: usize) -> u32 {
        self.cost[r * self.cols + c]
    }
}"#.into(),
            target_mod: "astar".into(),
            buggy_target_source: r#"use crate::grid_map::WeightedGrid;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Minimum total entry cost of cells entered along a 4-connected path from `start` to `goal`
/// (excluding `start` cell's own cost, including `goal` cell's cost). Returns `None` if either
/// endpoint is blocked (`0`) or unreachable.
pub fn astar_min_cost(
    grid: &WeightedGrid,
    start: (usize, usize),
    goal: (usize, usize),
) -> Option<u64> {
    if start.0 >= grid.rows || start.1 >= grid.cols || goal.0 >= grid.rows || goal.1 >= grid.cols {
        return None;
    }
    if grid.cell(start.0, start.1) == 0 || grid.cell(goal.0, goal.1) == 0 {
        return None;
    }
    if start == goal {
        return Some(0);
    }

    let n = grid.rows * grid.cols;
    let idx = |r: usize, c: usize| r * grid.cols + c;
    let h = |r: usize, c: usize| -> u64 {
        // BUG 1: inadmissible 4x-overweighted heuristic breaks optimality on non-uniform weights!
        let dr = r.abs_diff(goal.0) as u64;
        let dc = c.abs_diff(goal.1) as u64;
        (dr + dc) * 4
    };

    let mut g_best = vec![u64::MAX; n];
    let mut visited = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(u64, u64, usize, usize)>> = BinaryHeap::new();

    g_best[idx(start.0, start.1)] = 0;
    heap.push(Reverse((h(start.0, start.1), 0, start.0, start.1)));

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(Reverse((_f, g, r, c))) = heap.pop() {
        let u = idx(r, c);
        if (r, c) == goal {
            return Some(g);
        }
        // BUG 2: marks visited on push/first pop without checking stale `g > g_best[u]`
        if visited[u] {
            continue;
        }
        visited[u] = true;

        for (dr, dc) in dirs {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || nr >= grid.rows as isize || nc >= grid.cols as isize {
                continue;
            }
            let (nr, nc) = (nr as usize, nc as usize);
            let step = grid.cell(nr, nc) as u64;
            if step == 0 {
                continue;
            }
            let ng = g + step;
            let v = idx(nr, nc);
            // BUG 3: skips relaxation if `visited[v]` even though inadmissible heuristic closed `v` suboptimally
            if !visited[v] && ng < g_best[v] {
                g_best[v] = ng;
                heap.push(Reverse((ng + h(nr, nc), ng, nr, nc)));
            }
        }
    }
    None
}"#.into(),
            golden_target_source: r#"use crate::grid_map::WeightedGrid;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Minimum total entry cost of cells entered along a 4-connected path from `start` to `goal`
/// (excluding `start` cell's own cost, including `goal` cell's cost). Returns `None` if either
/// endpoint is blocked (`0`) or unreachable.
pub fn astar_min_cost(
    grid: &WeightedGrid,
    start: (usize, usize),
    goal: (usize, usize),
) -> Option<u64> {
    if start.0 >= grid.rows || start.1 >= grid.cols || goal.0 >= grid.rows || goal.1 >= grid.cols {
        return None;
    }
    if grid.cell(start.0, start.1) == 0 || grid.cell(goal.0, goal.1) == 0 {
        return None;
    }
    if start == goal {
        return Some(0);
    }

    let n = grid.rows * grid.cols;
    let idx = |r: usize, c: usize| r * grid.cols + c;
    let h = |r: usize, c: usize| -> u64 {
        let dr = r.abs_diff(goal.0) as u64;
        let dc = c.abs_diff(goal.1) as u64;
        dr + dc
    };

    let mut g_best = vec![u64::MAX; n];
    let mut heap: BinaryHeap<Reverse<(u64, u64, usize, usize)>> = BinaryHeap::new();

    g_best[idx(start.0, start.1)] = 0;
    heap.push(Reverse((h(start.0, start.1), 0, start.0, start.1)));

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(Reverse((_f, g, r, c))) = heap.pop() {
        let u = idx(r, c);
        if g > g_best[u] {
            continue;
        }
        if (r, c) == goal {
            return Some(g);
        }

        for (dr, dc) in dirs {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || nr >= grid.rows as isize || nc >= grid.cols as isize {
                continue;
            }
            let (nr, nc) = (nr as usize, nc as usize);
            let step = grid.cell(nr, nc) as u64;
            if step == 0 {
                continue;
            }
            let ng = g.saturating_add(step);
            let v = idx(nr, nc);
            if ng < g_best[v] {
                g_best[v] = ng;
                heap.push(Reverse((ng.saturating_add(h(nr, nc)), ng, nr, nc)));
            }
        }
    }
    None
}"#.into(),
            bug_report: "astar_min_cost returns suboptimal (too high) path costs on weighted grids with cheap detours around expensive terrain because the heuristic overestimates minimum step cost (`>= 1`) and premature visited closure blocks lower-cost discoveries.".into(),
            hidden_tests_source: r#"use crate::astar::astar_min_cost;
use crate::grid_map::WeightedGrid;

fn ref_dijkstra(grid: &WeightedGrid, start: (usize, usize), goal: (usize, usize)) -> Option<u64> {
    if grid.cell(start.0, start.1) == 0 || grid.cell(goal.0, goal.1) == 0 {
        return None;
    }
    let n = grid.rows * grid.cols;
    let mut dist = vec![u64::MAX; n];
    dist[start.0 * grid.cols + start.1] = 0;
    let mut used = vec![false; n];
    for _ in 0..n {
        let mut best = None;
        for u in 0..n {
            if !used[u] && dist[u] < u64::MAX && best.map_or(true, |b| dist[u] < dist[b]) {
                best = Some(u);
            }
        }
        let Some(u) = best else { break; };
        used[u] = true;
        let (r, c) = (u / grid.cols, u % grid.cols);
        for (dr, dc) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let (nr, nc) = (r as isize + dr, c as isize + dc);
            if nr >= 0 && nc >= 0 && nr < grid.rows as isize && nc < grid.cols as isize {
                let (nr, nc) = (nr as usize, nc as usize);
                let w = grid.cell(nr, nc) as u64;
                if w > 0 {
                    let v = nr * grid.cols + nc;
                    if dist[u] + w < dist[v] {
                        dist[v] = dist[u] + w;
                    }
                }
            }
        }
    }
    let ans = dist[goal.0 * grid.cols + goal.1];
    if ans == u64::MAX { None } else { Some(ans) }
}

#[test]
fn test_astar_optimality_and_64_random_grids() {
    let mut seed: u64 = 0xA57A_0029_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let rows = 4 + (trial % 6);
        let cols = 4 + ((trial / 2) % 6);
        let mut cells = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            let r = next_u64() % 10;
            let w = if r < 2 { 0 } else if r < 6 { 1 } else { 2 + (next_u64() % 20) as u32 };
            cells.push(w);
        }
        let g = WeightedGrid::new(rows, cols, cells);
        let s = ((next_u64() as usize) % rows, (next_u64() as usize) % cols);
        let t = ((next_u64() as usize) % rows, (next_u64() as usize) % cols);
        assert_eq!(astar_min_cost(&g, s, t), ref_dijkstra(&g, s, t), "trial {trial}");
    }
}"#.into(),
        },

        // 30. Bounded Circular Deque wraparound & push_front/pop_back bug
        H1CTask {
            task_id: "h3b_30_spsc_bounded_deque".into(),
            category: "circular_deque".into(),
            support_mod: "deque_err".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DequeError {
    Full,
    Empty,
}"#.into(),
            target_mod: "deque".into(),
            buggy_target_source: r#"use crate::deque_err::DequeError;

/// Fixed-capacity circular double-ended queue with O(1) push/pop on both ends.
#[derive(Debug, Clone)]
pub struct BoundedDeque<T> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T: Clone> BoundedDeque<T> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: vec![None; cap],
            head: 0,
            len: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    pub fn push_back(&mut self, val: T) -> Result<(), DequeError> {
        if self.is_full() {
            return Err(DequeError::Full);
        }
        let tail = (self.head + self.len) % self.buf.len();
        self.buf[tail] = Some(val);
        self.len += 1;
        Ok(())
    }

    pub fn push_front(&mut self, val: T) -> Result<(), DequeError> {
        if self.is_full() {
            return Err(DequeError::Full);
        }
        // BUG 1: underflows or overwrites wrong slot when `self.head == 0`!
        self.head = if self.head == 0 {
            self.buf.len() - 1
        } else {
            self.head - 1
        };
        // Writes to `head + 1` instead of `head`!
        let idx = (self.head + 1) % self.buf.len();
        self.buf[idx] = Some(val);
        self.len += 1;
        Ok(())
    }

    pub fn pop_front(&mut self) -> Result<T, DequeError> {
        if self.is_empty() {
            return Err(DequeError::Empty);
        }
        let val = self.buf[self.head].take().expect("occupied slot");
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Ok(val)
    }

    pub fn pop_back(&mut self) -> Result<T, DequeError> {
        if self.is_empty() {
            return Err(DequeError::Empty);
        }
        // BUG 2: off-by-one tail index (`head + len` instead of `head + len - 1`)!
        let idx = (self.head + self.len) % self.buf.len();
        let val = self.buf[idx].take().ok_or(DequeError::Empty)?;
        self.len -= 1;
        Ok(val)
    }

    pub fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let idx = (self.head + i) % self.buf.len();
            if let Some(ref v) = self.buf[idx] {
                out.push(v.clone());
            }
        }
        out
    }
}"#.into(),
            golden_target_source: r#"use crate::deque_err::DequeError;

/// Fixed-capacity circular double-ended queue with O(1) push/pop on both ends.
#[derive(Debug, Clone)]
pub struct BoundedDeque<T> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T: Clone> BoundedDeque<T> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: vec![None; cap],
            head: 0,
            len: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    pub fn push_back(&mut self, val: T) -> Result<(), DequeError> {
        if self.is_full() {
            return Err(DequeError::Full);
        }
        let tail = (self.head + self.len) % self.buf.len();
        self.buf[tail] = Some(val);
        self.len += 1;
        Ok(())
    }

    pub fn push_front(&mut self, val: T) -> Result<(), DequeError> {
        if self.is_full() {
            return Err(DequeError::Full);
        }
        self.head = if self.head == 0 {
            self.buf.len() - 1
        } else {
            self.head - 1
        };
        self.buf[self.head] = Some(val);
        self.len += 1;
        Ok(())
    }

    pub fn pop_front(&mut self) -> Result<T, DequeError> {
        if self.is_empty() {
            return Err(DequeError::Empty);
        }
        let val = self.buf[self.head].take().expect("occupied slot");
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Ok(val)
    }

    pub fn pop_back(&mut self) -> Result<T, DequeError> {
        if self.is_empty() {
            return Err(DequeError::Empty);
        }
        let idx = (self.head + self.len - 1) % self.buf.len();
        let val = self.buf[idx].take().expect("occupied slot");
        self.len -= 1;
        Ok(val)
    }

    pub fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let idx = (self.head + i) % self.buf.len();
            if let Some(ref v) = self.buf[idx] {
                out.push(v.clone());
            }
        }
        out
    }
}"#.into(),
            bug_report: "BoundedDeque corrupts front elements on `push_front` (leaving the new head slot empty and clobbering the old front element) and fails `pop_back` by indexing one slot past the back element.".into(),
            hidden_tests_source: r#"use crate::deque::BoundedDeque;
use crate::deque_err::DequeError;
use std::collections::VecDeque;

#[test]
fn test_bounded_deque_64_random_sequences() {
    let mut z: BoundedDeque<i32> = BoundedDeque::with_capacity(0);
    assert_eq!(z.push_back(1), Err(DequeError::Full));
    assert_eq!(z.push_front(1), Err(DequeError::Full));
    assert_eq!(z.pop_back(), Err(DequeError::Empty));
    assert_eq!(z.pop_front(), Err(DequeError::Empty));

    let mut d0 = BoundedDeque::with_capacity(3);
    assert_eq!(d0.push_back(10), Ok(()));
    assert_eq!(d0.push_front(20), Ok(()));
    assert_eq!(d0.to_vec(), vec![20, 10]);
    assert_eq!(d0.pop_back(), Ok(10));
    assert_eq!(d0.pop_front(), Ok(20));

    let mut seed: u64 = 0xDE0E_0030_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 16
    };

    for trial in 0..64usize {
        let cap = 1 + (trial % 12);
        let mut d = BoundedDeque::with_capacity(cap);
        let mut r = VecDeque::new();
        for _ in 0..64 {
            let op = next_u64() % 4;
            let val = (next_u64() % 1000) as i32;
            match op {
                0 => {
                    if r.len() == cap {
                        assert_eq!(d.push_back(val), Err(DequeError::Full));
                    } else {
                        assert_eq!(d.push_back(val), Ok(()));
                        r.push_back(val);
                    }
                }
                1 => {
                    if r.len() == cap {
                        assert_eq!(d.push_front(val), Err(DequeError::Full));
                    } else {
                        assert_eq!(d.push_front(val), Ok(()));
                        r.push_front(val);
                    }
                }
                2 => {
                    assert_eq!(d.pop_front().ok(), r.pop_front());
                }
                _ => {
                    assert_eq!(d.pop_back().ok(), r.pop_back());
                }
            }
            assert_eq!(d.len(), r.len(), "trial {trial}");
            let exp: Vec<i32> = r.iter().copied().collect();
            assert_eq!(d.to_vec(), exp, "trial {trial}");
        }
    }
}"#.into(),
        },

        // 31. Deterministic Arena-Indexed Skip List insert/remove/range bug
        H1CTask {
            task_id: "h3b_31_skip_list_index".into(),
            category: "skip_list".into(),
            support_mod: "skip_cfg".into(),
            support_source: r#"pub const MAX_LEVEL: usize = 8;

/// Deterministic geometric level generator in `1..=MAX_LEVEL` derived from key hash.
pub fn level_for_key(key: i64) -> usize {
    let mut x = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    let mut lvl = 1usize;
    while lvl < MAX_LEVEL && (x & 1) == 1 {
        lvl += 1;
        x >>= 1;
    }
    lvl
}"#.into(),
            target_mod: "skiplist".into(),
            buggy_target_source: r#"use crate::skip_cfg::{level_for_key, MAX_LEVEL};

#[derive(Debug, Clone)]
struct Node {
    key: i64,
    val: i64,
    next: [Option<usize>; MAX_LEVEL],
}

#[derive(Debug, Clone)]
pub struct SkipListMap {
    nodes: Vec<Node>,
    head: usize,
    level: usize,
    len: usize,
}

impl SkipListMap {
    pub fn new() -> Self {
        let head = Node {
            key: i64::MIN,
            val: 0,
            next: [None; MAX_LEVEL],
        };
        Self {
            nodes: vec![head],
            head: 0,
            level: 1,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, key: i64) -> Option<i64> {
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < key {
                    cur = nxt;
                } else {
                    break;
                }
            }
        }
        if let Some(nxt) = self.nodes[cur].next[0] {
            if self.nodes[nxt].key == key {
                return Some(self.nodes[nxt].val);
            }
        }
        None
    }

    pub fn insert(&mut self, key: i64, val: i64) -> Option<i64> {
        let mut update = [self.head; MAX_LEVEL];
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < key {
                    cur = nxt;
                } else {
                    break;
                }
            }
            update[lvl] = cur;
        }
        // BUG 1: omits existing-key update check, inserting duplicate nodes!
        let new_lvl = level_for_key(key);
        if new_lvl > self.level {
            self.level = new_lvl;
        }
        let new_id = self.nodes.len();
        let mut next = [None; MAX_LEVEL];
        for lvl in 0..new_lvl {
            next[lvl] = self.nodes[update[lvl]].next[lvl];
            self.nodes[update[lvl]].next[lvl] = Some(new_id);
        }
        self.nodes.push(Node { key, val, next });
        self.len += 1;
        None
    }

    pub fn remove(&mut self, key: i64) -> Option<i64> {
        let mut update = [self.head; MAX_LEVEL];
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < key {
                    cur = nxt;
                } else {
                    break;
                }
            }
            update[lvl] = cur;
        }
        let target = self.nodes[cur].next[0]?;
        if self.nodes[target].key != key {
            return None;
        }
        let old = self.nodes[target].val;
        // BUG 2: only unlinks level 0, leaving dangling forward pointers on higher levels!
        self.nodes[update[0]].next[0] = self.nodes[target].next[0];
        self.len -= 1;
        Some(old)
    }

    pub fn range(&self, lo: i64, hi: i64) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        if lo > hi {
            return out;
        }
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < lo {
                    cur = nxt;
                } else {
                    break;
                }
            }
        }
        let mut walk = self.nodes[cur].next[0];
        while let Some(id) = walk {
            let n = &self.nodes[id];
            if n.key > hi {
                break;
            }
            out.push((n.key, n.val));
            walk = n.next[0];
        }
        out
    }
}"#.into(),
            golden_target_source: r#"use crate::skip_cfg::{level_for_key, MAX_LEVEL};

#[derive(Debug, Clone)]
struct Node {
    key: i64,
    val: i64,
    next: [Option<usize>; MAX_LEVEL],
}

#[derive(Debug, Clone)]
pub struct SkipListMap {
    nodes: Vec<Node>,
    head: usize,
    level: usize,
    len: usize,
}

impl SkipListMap {
    pub fn new() -> Self {
        let head = Node {
            key: i64::MIN,
            val: 0,
            next: [None; MAX_LEVEL],
        };
        Self {
            nodes: vec![head],
            head: 0,
            level: 1,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, key: i64) -> Option<i64> {
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < key {
                    cur = nxt;
                } else {
                    break;
                }
            }
        }
        if let Some(nxt) = self.nodes[cur].next[0] {
            if self.nodes[nxt].key == key {
                return Some(self.nodes[nxt].val);
            }
        }
        None
    }

    pub fn insert(&mut self, key: i64, val: i64) -> Option<i64> {
        let mut update = [self.head; MAX_LEVEL];
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < key {
                    cur = nxt;
                } else {
                    break;
                }
            }
            update[lvl] = cur;
        }
        if let Some(existing) = self.nodes[cur].next[0] {
            if self.nodes[existing].key == key {
                let old = self.nodes[existing].val;
                self.nodes[existing].val = val;
                return Some(old);
            }
        }
        let new_lvl = level_for_key(key);
        if new_lvl > self.level {
            self.level = new_lvl;
        }
        let new_id = self.nodes.len();
        let mut next = [None; MAX_LEVEL];
        for lvl in 0..new_lvl {
            next[lvl] = self.nodes[update[lvl]].next[lvl];
            self.nodes[update[lvl]].next[lvl] = Some(new_id);
        }
        self.nodes.push(Node { key, val, next });
        self.len += 1;
        None
    }

    pub fn remove(&mut self, key: i64) -> Option<i64> {
        let mut update = [self.head; MAX_LEVEL];
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < key {
                    cur = nxt;
                } else {
                    break;
                }
            }
            update[lvl] = cur;
        }
        let target = self.nodes[cur].next[0]?;
        if self.nodes[target].key != key {
            return None;
        }
        let old = self.nodes[target].val;
        for lvl in 0..self.level {
            if self.nodes[update[lvl]].next[lvl] == Some(target) {
                self.nodes[update[lvl]].next[lvl] = self.nodes[target].next[lvl];
            }
        }
        while self.level > 1 && self.nodes[self.head].next[self.level - 1].is_none() {
            self.level -= 1;
        }
        self.len -= 1;
        Some(old)
    }

    pub fn range(&self, lo: i64, hi: i64) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        if lo > hi {
            return out;
        }
        let mut cur = self.head;
        for lvl in (0..self.level).rev() {
            while let Some(nxt) = self.nodes[cur].next[lvl] {
                if self.nodes[nxt].key < lo {
                    cur = nxt;
                } else {
                    break;
                }
            }
        }
        let mut walk = self.nodes[cur].next[0];
        while let Some(id) = walk {
            let n = &self.nodes[id];
            if n.key > hi {
                break;
            }
            out.push((n.key, n.val));
            walk = n.next[0];
        }
        out
    }
}"#.into(),
            bug_report: "SkipListMap fails on overwrite and deletion workloads: (1) inserting an existing key duplicates the key and increments `len` instead of updating the value and returning `Some(old)`, and (2) `remove` leaves dangling pointers on higher skip levels so subsequent `get`/`range`/`insert` jump into deleted nodes.".into(),
            hidden_tests_source: r#"use crate::skiplist::SkipListMap;
use std::collections::BTreeMap;

#[test]
fn test_skiplist_64_random_workloads() {
    let mut seed: u64 = 0x511B_0031_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let mut sl = SkipListMap::new();
        let mut ref_map = BTreeMap::new();
        for _ in 0..60 {
            let op = next_u64() % 4;
            let k = ((next_u64() % 40) as i64) - 20;
            match op {
                0 | 1 => {
                    let v = (next_u64() % 10_000) as i64;
                    assert_eq!(sl.insert(k, v), ref_map.insert(k, v), "insert trial {trial}");
                }
                2 => {
                    assert_eq!(sl.remove(k), ref_map.remove(&k), "remove trial {trial}");
                }
                _ => {
                    assert_eq!(sl.get(k), ref_map.get(&k).copied(), "get trial {trial}");
                }
            }
        }
        assert_eq!(sl.len(), ref_map.len(), "len trial {trial}");
        let lo = ((next_u64() % 30) as i64) - 20;
        let hi = lo + ((next_u64() % 25) as i64);
        let exp: Vec<(i64, i64)> = ref_map.range(lo..=hi).map(|(&k, &v)| (k, v)).collect();
        assert_eq!(sl.range(lo, hi), exp, "range [{lo}, {hi}] trial {trial}");
    }
}"#.into(),
        },

        // 32. Binary Merkle Tree with odd-leaf duplication & inclusion proof verifier bug
        H1CTask {
            task_id: "h3b_32_merkle_inclusion_proof".into(),
            category: "merkle_tree".into(),
            support_mod: "hash_util".into(),
            support_source: r#"pub fn hash_leaf(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= 0x00;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn hash_node(left: u64, right: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= 0x01;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for b in left.to_le_bytes().into_iter().chain(right.to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofStep {
    pub sibling: u64,
    /// `true` if `sibling` is on the LEFT of the current hash; `false` if `sibling` is on the RIGHT.
    pub sibling_is_left: bool,
}"#.into(),
            target_mod: "merkle".into(),
            buggy_target_source: r#"use crate::hash_util::{hash_leaf, hash_node, ProofStep};

/// Binary Merkle tree using Bitcoin-style odd-node duplication at every level.
/// An empty leaf slice has root `None`.
#[derive(Debug, Clone)]
pub struct MerkleTree {
    levels: Vec<Vec<u64>>,
}

impl MerkleTree {
    pub fn build(leaves: &[&[u8]]) -> Self {
        if leaves.is_empty() {
            return Self { levels: Vec::new() };
        }
        let mut levels = Vec::new();
        let mut cur: Vec<u64> = leaves.iter().map(|l| hash_leaf(l)).collect();
        levels.push(cur.clone());
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            let mut i = 0usize;
            while i < cur.len() {
                if i + 1 < cur.len() {
                    next.push(hash_node(cur[i], cur[i + 1]));
                } else {
                    // BUG 1: promotes odd trailing node unhashed instead of hashing `(cur[i], cur[i])`!
                    next.push(cur[i]);
                }
                i += 2;
            }
            levels.push(next.clone());
            cur = next;
        }
        Self { levels }
    }

    pub fn root(&self) -> Option<u64> {
        self.levels.last().and_then(|lvl| lvl.first().copied())
    }

    pub fn prove(&self, leaf_idx: usize) -> Option<Vec<ProofStep>> {
        if self.levels.is_empty() || leaf_idx >= self.levels[0].len() {
            return None;
        }
        let mut proof = Vec::new();
        let mut idx = leaf_idx;
        for lvl in &self.levels[..self.levels.len() - 1] {
            let (sib, sib_is_left) = if idx % 2 == 0 {
                let right = if idx + 1 < lvl.len() { lvl[idx + 1] } else { lvl[idx] };
                (right, false)
            } else {
                (lvl[idx - 1], true)
            };
            proof.push(ProofStep {
                sibling: sib,
                sibling_is_left: sib_is_left,
            });
            idx /= 2;
        }
        Some(proof)
    }

    pub fn verify(root: u64, leaf: &[u8], proof: &[ProofStep]) -> bool {
        let mut acc = hash_leaf(leaf);
        for step in proof {
            // BUG 2: swaps left/right order when `sibling_is_left` is true!
            acc = if step.sibling_is_left {
                hash_node(acc, step.sibling)
            } else {
                hash_node(step.sibling, acc)
            };
        }
        acc == root
    }
}"#.into(),
            golden_target_source: r#"use crate::hash_util::{hash_leaf, hash_node, ProofStep};

/// Binary Merkle tree using Bitcoin-style odd-node duplication at every level.
/// An empty leaf slice has root `None`.
#[derive(Debug, Clone)]
pub struct MerkleTree {
    levels: Vec<Vec<u64>>,
}

impl MerkleTree {
    pub fn build(leaves: &[&[u8]]) -> Self {
        if leaves.is_empty() {
            return Self { levels: Vec::new() };
        }
        let mut levels = Vec::new();
        let mut cur: Vec<u64> = leaves.iter().map(|l| hash_leaf(l)).collect();
        levels.push(cur.clone());
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            let mut i = 0usize;
            while i < cur.len() {
                let left = cur[i];
                let right = if i + 1 < cur.len() { cur[i + 1] } else { cur[i] };
                next.push(hash_node(left, right));
                i += 2;
            }
            levels.push(next.clone());
            cur = next;
        }
        Self { levels }
    }

    pub fn root(&self) -> Option<u64> {
        self.levels.last().and_then(|lvl| lvl.first().copied())
    }

    pub fn prove(&self, leaf_idx: usize) -> Option<Vec<ProofStep>> {
        if self.levels.is_empty() || leaf_idx >= self.levels[0].len() {
            return None;
        }
        let mut proof = Vec::new();
        let mut idx = leaf_idx;
        for lvl in &self.levels[..self.levels.len() - 1] {
            let (sib, sib_is_left) = if idx % 2 == 0 {
                let right = if idx + 1 < lvl.len() { lvl[idx + 1] } else { lvl[idx] };
                (right, false)
            } else {
                (lvl[idx - 1], true)
            };
            proof.push(ProofStep {
                sibling: sib,
                sibling_is_left: sib_is_left,
            });
            idx /= 2;
        }
        Some(proof)
    }

    pub fn verify(root: u64, leaf: &[u8], proof: &[ProofStep]) -> bool {
        let mut acc = hash_leaf(leaf);
        for step in proof {
            acc = if step.sibling_is_left {
                hash_node(step.sibling, acc)
            } else {
                hash_node(acc, step.sibling)
            };
        }
        acc == root
    }
}"#.into(),
            bug_report: "MerkleTree::verify rejects valid inclusion proofs from `prove()` because `verify()` hashes `(acc, sibling)` / `(sibling, acc)` in reversed order, and `build()` promotes odd trailing nodes unhashed instead of Bitcoin-style odd-node duplication `hash_node(node, node)`.".into(),
            hidden_tests_source: r#"use crate::hash_util::{hash_leaf, hash_node};
use crate::merkle::MerkleTree;

fn ref_root(leaves: &[&[u8]]) -> Option<u64> {
    if leaves.is_empty() {
        return None;
    }
    let mut cur: Vec<u64> = leaves.iter().map(|l| hash_leaf(l)).collect();
    while cur.len() > 1 {
        let mut nxt = Vec::new();
        for chunk in cur.chunks(2) {
            let l = chunk[0];
            let r = if chunk.len() == 2 { chunk[1] } else { chunk[0] };
            nxt.push(hash_node(l, r));
        }
        cur = nxt;
    }
    Some(cur[0])
}

#[test]
fn test_merkle_proofs_and_64_random_trees() {
    let empty = MerkleTree::build(&[]);
    assert_eq!(empty.root(), None);
    assert_eq!(empty.prove(0), None);

    let single = MerkleTree::build(&[b"only"]);
    assert_eq!(single.root(), Some(hash_leaf(b"only")));
    let p0 = single.prove(0).unwrap();
    assert!(p0.is_empty());
    assert!(MerkleTree::verify(single.root().unwrap(), b"only", &p0));

    let mut seed: u64 = 0x3E2C_0032_2026_1129;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };

    for trial in 0..64usize {
        let n = 1 + (trial % 19);
        let owned: Vec<Vec<u8>> = (0..n)
            .map(|i| format!("leaf-{trial}-{i}-{}", next_u64()).into_bytes())
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let tree = MerkleTree::build(&refs);
        let root = tree.root().unwrap();
        assert_eq!(Some(root), ref_root(&refs), "root mismatch trial {trial}");
        for idx in 0..n {
            let proof = tree.prove(idx).unwrap();
            assert!(MerkleTree::verify(root, refs[idx], &proof), "valid proof failed trial {trial} idx {idx}");
            assert!(!MerkleTree::verify(root, b"tampered-leaf", &proof), "tampered leaf accepted trial {trial}");
        }
        assert_eq!(tree.prove(n), None);
    }
}"#.into(),
        },
    ]
}
