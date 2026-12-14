"""MINE-1 main evaluation (v12, weighted multi-field embeddings).

Purpose:
    Primary MINE-1 benchmark evaluation. Performs induced-subgraph retrieval over
    each method's knowledge graph and scores answers across five methods
    (TRACE-KG plus baselines KGGen/KG-Gen, GraphRAG, OpenIE, AutoSchemaKG),
    using weighted multi-field embeddings for retrieval and a GPT judge for
    answer correctness.

Inputs (files read):
    - The MINE-1 evaluation dataset JSON (with the "autoschemakg" key injected),
      TRACE-KG snapshots, and baseline KGs under the repo root.

Outputs (files written):
    - Per-method / per-essay evaluation results and aggregate score tables.

External tools / baselines used:
    - Baselines: TRACE-KG, KGGen (KG-Gen), GraphRAG, OpenIE, AutoSchemaKG.
    - OpenAI API (gpt-5.1) for embeddings and the GPT judge (requires OPENAI_API_KEY).

Environment:
    Set TRACE_KG_ROOT to the TRACE-KG repo root (defaults to the current directory).
"""
#region:#?      AutoSchemaKG as 5th Method

# ═══════════════════════════════════════════════════════════════════════
# Part 2: Add AutoSchemaKG as 5th Method in MINE-1 Evaluation
# ═══════════════════════════════════════════════════════════════════════
#
# This cell extends V11 (induced subgraph retrieval + strict GPT judge)
# to include AutoSchemaKG alongside kggen, graphrag, openie, tracekg.
#
# PREREQUISITES:
#   - Part 1 completed: mine_evaluation_dataset_with_autoschemakg.json exists
#   - TRACE KG snapshots exist under KGs_from_Essays_KFE_test/
#   - export OPENAI_API_KEY="your-key"
#
# Run from the TRACE-KG repo root.
# ═══════════════════════════════════════════════════════════════════════

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set, Any

import numpy as np
import pandas as pd
import networkx as nx

import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

from openai import OpenAI

# ============================================================
# 0. Global config
# ============================================================

ENT_WEIGHTS = {
    "name": 0.40,
    "desc": 0.25,
    "ctx": 0.35,
}

REL_EMB_WEIGHTS = {
    "name": 0.25,
    "desc+Q": 0.15,
    "head_tail": 0.20,
    "ctx": 0.40,
}

ENT_EMBED_MODEL = "BAAI/bge-large-en-v1.5"
REL_EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OPENAI_MODEL_JUDGE = "gpt-5.1"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

# ── Paths ──
# KEY CHANGE: point to the enriched dataset that includes "autoschemakg"
DATASET_JSON_PATH = Path("Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json")
KG_SNAPSHOTS_ROOT = Path("Experiments/MYNE/Ex1/KGs_from_Essays_KFE")
OUTPUT_ROOT = "Experiments/MYNE/Ex1/RES/tracekg_mine_results_weighted_openai_v12_with_autoschemakg"

MAX_SNAPSHOTS: Optional[int] = None  # None = all

# Explicit list of essay IDs to evaluate (the single source of truth)
EVAL_ESSAY_IDS: List[int] =  [4,6,14,28,30,33,44,46,68,70,76,82]   # [1, 2, 10, 15, 24, 47, 52, 53, 67, 88, 91] #  [ 1, 2,10,15,24,47,52,53,64,67,88,91]   # [1, 2  ] #, 10, 15, 24, 47, 52, 53, 64, 67, 88, 91]

# Retrieval params
TOP_K_NODES = 8
HOPS = 2

MAX_CONTEXT_NODES = 250
MAX_CONTEXT_EDGES = 300

LOG_VERBATIM_FACT_IN_CONTEXT = True


# ============================================================
# 1. Env helper
# ============================================================

def _load_openai_key(
    envvar: str = OPENAI_API_KEY_ENV,
    fallback_path: str = ".env",
):
    key = os.getenv(envvar, None)
    if key:
        return key
    if Path(fallback_path).exists():
        txt = Path(fallback_path).read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


# ============================================================
# 2. HF Embedder
# ============================================================

def mean_pool(token_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(token_embeds.size()).float()
    masked = token_embeds * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class HFEmbedder:
    def __init__(self, model_name: str, device: str = DEVICE):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def encode_batch(self, texts: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=1024,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            token_embeds = out.last_hidden_state
            pooled = mean_pool(token_embeds, attention_mask)
            pooled = pooled.cpu().numpy()
            embs.append(pooled)
        embs = np.vstack(embs)
        embs = normalize(embs, axis=1)
        return embs


# ============================================================
# 3. SimpleGraph  (used by kggen, graphrag, openie, AND autoschemakg)
# ============================================================

@dataclass
class SimpleGraph:
    entities: Set[str]
    relations: Set[Tuple[str, str, str]]

    @staticmethod
    def from_kggen_dict(d: Dict) -> "SimpleGraph":
        entities = set(d.get("entities", []))
        rels_raw = d.get("relations", [])
        relations = set()
        for r in rels_raw:
            if isinstance(r, (list, tuple)) and len(r) == 3:
                s, rel, t = r
                relations.add((str(s), str(rel), str(t)))
        return SimpleGraph(entities=entities, relations=relations)

    def to_nx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for e in self.entities:
            g.add_node(e, text=str(e))
        for s, rel, t in self.relations:
            g.add_edge(s, t, relation=str(rel))
        return g


# ============================================================
# 4. TRACE-KG utilities
# ============================================================

def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x)


def build_tracekg_entity_texts(nodes_df: pd.DataFrame) -> Tuple[List[str], List[str], List[str], List[str]]:
    ids, names, descs, ctxs = [], [], [], []
    for _, row in nodes_df.iterrows():
        ent_id = safe_str(row["entity_id"])
        ids.append(ent_id)
        name_txt = safe_str(row.get("entity_name", ""))
        desc_txt = safe_str(row.get("entity_description", ""))
        cls_label = safe_str(row.get("class_label", ""))
        cls_group = safe_str(row.get("class_group", ""))
        node_props = safe_str(row.get("node_properties", ""))
        ctx_parts = []
        if cls_label:
            ctx_parts.append(f"[CLASS:{cls_label}]")
        if cls_group:
            ctx_parts.append(f"[GROUP:{cls_group}]")
        if node_props:
            ctx_parts.append(f"[PROPS:{node_props}]")
        ctx_txt = " ; ".join(ctx_parts)
        names.append(name_txt)
        descs.append(desc_txt)
        ctxs.append(ctx_txt)
    return ids, names, descs, ctxs


def compute_weighted_entity_embeddings(
    embedder: HFEmbedder,
    nodes_df: pd.DataFrame,
    weights: Dict[str, float] = ENT_WEIGHTS,
) -> Tuple[Dict[str, np.ndarray], int]:
    ids, names, descs, ctxs = build_tracekg_entity_texts(nodes_df)
    emb_name = embedder.encode_batch(names) if any(t.strip() for t in names) else None
    emb_desc = embedder.encode_batch(descs) if any(t.strip() for t in descs) else None
    emb_ctx = embedder.encode_batch(ctxs) if any(t.strip() for t in ctxs) else None
    D_ref = None
    for arr in [emb_name, emb_desc, emb_ctx]:
        if arr is not None:
            D_ref = arr.shape[1]
            break
    if D_ref is None:
        raise ValueError("All entity fields empty — cannot embed.")

    def _ensure(arr):
        if arr is None:
            return np.zeros((len(ids), D_ref))
        return arr

    emb_name = _ensure(emb_name)
    emb_desc = _ensure(emb_desc)
    emb_ctx = _ensure(emb_ctx)
    w_name = weights.get("name", 0.0)
    w_desc = weights.get("desc", 0.0)
    w_ctx = weights.get("ctx", 0.0)
    Wsum = w_name + w_desc + w_ctx
    w_name /= Wsum; w_desc /= Wsum; w_ctx /= Wsum
    combined = (w_name * emb_name) + (w_desc * emb_desc) + (w_ctx * emb_ctx)
    combined = normalize(combined, axis=1)
    node_embs = {ids[i]: combined[i] for i in range(len(ids))}
    return node_embs, D_ref


def compute_weighted_relation_embeddings(
    embedder: HFEmbedder,
    rels_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    weights: Dict[str, float] = REL_EMB_WEIGHTS,
) -> Tuple[Dict[str, np.ndarray], int]:
    node_info = {}
    for _, nrow in nodes_df.iterrows():
        nid = safe_str(nrow["entity_id"])
        node_info[nid] = {
            "name": safe_str(nrow.get("entity_name", "")),
            "class_label": safe_str(nrow.get("class_label", "")),
        }
    rel_ids, texts = [], {}
    for i, row in rels_df.iterrows():
        rid = safe_str(row.get("relation_id", i))
        rel_ids.append(rid)
        start_id = safe_str(row.get("start_id", ""))
        end_id = safe_str(row.get("end_id", ""))
        rel_name = safe_str(row.get("canonical_rel_name", "")) or safe_str(row.get("raw_relation_name", ""))
        rel_desc = safe_str(row.get("rel_desc", "")) or safe_str(row.get("canonical_rel_desc", ""))
        qualifiers = safe_str(row.get("qualifiers", ""))
        desc_plus_q = " ; ".join([p for p in [rel_desc, qualifiers] if p])
        hi = node_info.get(start_id, {}); ti = node_info.get(end_id, {})
        ht_parts = []
        if hi.get("name"): ht_parts.append(f"[H:{hi['name']}]")
        if hi.get("class_label"): ht_parts.append(f"[HCLS:{hi['class_label']}]")
        if ti.get("name"): ht_parts.append(f"[T:{ti['name']}]")
        if ti.get("class_label"): ht_parts.append(f"[TCLS:{ti['class_label']}]")
        head_tail = " ".join(ht_parts)
        cn = safe_str(row.get("canonical_rel_name", ""))
        cd = safe_str(row.get("canonical_rel_desc", ""))
        rc = safe_str(row.get("rel_cls", ""))
        ctx_parts = []
        if cn: ctx_parts.append(cn)
        if cd: ctx_parts.append(cd)
        if rc: ctx_parts.append(f"[CLS:{rc}]")
        ctx_txt = " ; ".join(ctx_parts)
        texts[i] = {"name": rel_name, "desc+Q": desc_plus_q, "head_tail": head_tail, "ctx": ctx_txt}

    n = len(rel_ids)
    buckets = ["name", "desc+Q", "head_tail", "ctx"]
    bucket_texts = {b: [texts[idx].get(b, "") for idx in range(n)] for b in buckets}
    emb_bucket = {}
    D_ref = None
    for b in buckets:
        if any(t.strip() for t in bucket_texts[b]):
            eb = embedder.encode_batch(bucket_texts[b])
            emb_bucket[b] = eb
            if D_ref is None: D_ref = eb.shape[1]
        else:
            emb_bucket[b] = None
    if D_ref is None:
        raise ValueError("All relation buckets empty.")

    for b in buckets:
        if emb_bucket[b] is None:
            emb_bucket[b] = np.zeros((n, D_ref))

    w = {k: weights.get(k, 0.0) for k in ["name", "desc+Q", "head_tail", "ctx"]}
    Ws = sum(w.values())
    w = {k: v / Ws for k, v in w.items()}
    combined = w["name"] * emb_bucket["name"] + w["desc+Q"] * emb_bucket["desc+Q"] + \
               w["head_tail"] * emb_bucket["head_tail"] + w["ctx"] * emb_bucket["ctx"]
    combined = normalize(combined, axis=1)
    return {rel_ids[i]: combined[i] for i in range(n)}, D_ref


def build_tracekg_nx_and_nodeinfo(
    nodes_df: pd.DataFrame, rels_df: pd.DataFrame,
) -> Tuple[nx.DiGraph, Dict[str, Dict[str, str]]]:
    g = nx.DiGraph()
    node_info = {}
    for _, row in nodes_df.iterrows():
        nid = safe_str(row["entity_id"])
        name = safe_str(row.get("entity_name", ""))
        cls_label = safe_str(row.get("class_label", ""))
        g.add_node(nid, entity_name=name, entity_description=safe_str(row.get("entity_description", "")),
                   class_label=cls_label, class_group=safe_str(row.get("class_group", "")),
                   node_properties=safe_str(row.get("node_properties", "")),
                   chunk_ids=safe_str(row.get("chunk_ids", "")))
        node_info[nid] = {"name": name, "class_label": cls_label}
    for _, row in rels_df.iterrows():
        sid = safe_str(row.get("start_id", ""))
        eid = safe_str(row.get("end_id", ""))
        rel_name = safe_str(row.get("canonical_rel_name", "")) or safe_str(row.get("raw_relation_name", ""))
        g.add_edge(sid, eid, relation=rel_name,
                   relation_id=safe_str(row.get("relation_id", "")),
                   chunk_id=safe_str(row.get("chunk_id", "")),
                   qualifiers=safe_str(row.get("qualifiers", "")))
    return g, node_info


# ============================================================
# 5. Retrieval  (induced subgraph)
# ============================================================

class WeightedGraphRetriever:
    def __init__(self, node_embeddings: Dict[str, np.ndarray],
                 graph: nx.DiGraph, node_info: Optional[Dict] = None):
        self.graph = graph
        self.node_info = node_info or {}
        self.node_ids = list(node_embeddings.keys())
        if self.node_ids:
            self.emb_matrix = np.vstack([node_embeddings[nid] for nid in self.node_ids])
        else:
            self.emb_matrix = np.zeros((0, 1))

    def retrieve_relevant_nodes(self, q_emb: np.ndarray, k: int = TOP_K_NODES
                                ) -> List[Tuple[str, float]]:
        if len(self.node_ids) == 0:
            return []
        sims = cosine_similarity(q_emb.reshape(1, -1), self.emb_matrix)[0]
        top_k = min(k, len(sims))
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(self.node_ids[i], float(sims[i])) for i in top_indices]

    def expand_nodes_within_hops(self, seed_nodes: List[str], hops: int = HOPS) -> Set[str]:
        expanded = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(hops):
            next_frontier = set()
            for n in frontier:
                if n in self.graph:
                    next_frontier.update(self.graph.successors(n))
                    next_frontier.update(self.graph.predecessors(n))
            next_frontier -= expanded
            expanded.update(next_frontier)
            frontier = next_frontier
        return expanded

    def induced_subgraph_edges(self, nodes: Set[str]) -> List[Tuple[str, str, Dict[str, Any]]]:
        edges = []
        for u, v, data in self.graph.edges(data=True):
            if u in nodes and v in nodes:
                edges.append((u, v, data))
        return edges

    def format_induced_subgraph(self, nodes: Set[str],
                                edges: List[Tuple[str, str, Dict[str, Any]]]) -> str:
        lines = ["NODES:"]
        node_list = sorted(nodes)[:MAX_CONTEXT_NODES]
        for nid in node_list:
            label = self._node_label(nid)
            lines.append(f"  - {label}")
        lines.append(f"\nEDGES ({len(edges[:MAX_CONTEXT_EDGES])}):")
        for u, v, data in edges[:MAX_CONTEXT_EDGES]:
            rel = data.get("relation", "?")
            lines.append(f"  {self._node_label(u)} --[{rel}]--> {self._node_label(v)}")
        return "\n".join(lines)

    def retrieve_induced_subgraph_context(
        self, q_emb: np.ndarray, k: int = TOP_K_NODES, hops: int = HOPS,
    ) -> Tuple[List[Tuple[str, float]], Set[str], List, str]:
        top_nodes = self.retrieve_relevant_nodes(q_emb, k=k)
        seed_ids = [nid for nid, _ in top_nodes]
        expanded = self.expand_nodes_within_hops(seed_ids, hops=hops)
        edges = self.induced_subgraph_edges(expanded)
        context_text = self.format_induced_subgraph(expanded, edges)
        return top_nodes, expanded, edges, context_text

    def _node_label(self, nid: str) -> str:
        info = self.node_info.get(nid, {})
        name = info.get("name", "")
        cls = info.get("class_label", "")
        if name and cls:
            return f"{name} [{cls}]"
        if name:
            return name
        if self.graph.has_node(nid):
            nd = self.graph.nodes[nid]
            ename = nd.get("entity_name", "") or nd.get("text", "")
            if ename:
                return ename
        return nid


# ============================================================
# 6. GPT Judge (strict — identical to V11)
# ============================================================

_openai_client: Optional[OpenAI] = None

def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        key = _load_openai_key()
        assert key, "Set OPENAI_API_KEY"
        _openai_client = OpenAI(api_key=key)
    return _openai_client


def _normalize_ws(s: str) -> str:
    import re
    return re.sub(r"\s+", " ", s).strip().lower()


def contains_full_fact_verbatim(fact: str, context: str) -> bool:
    return _normalize_ws(fact) in _normalize_ws(context)


def gpt_evaluate_response_strict(correct_answer: str, context: str) -> int:
    client = _get_openai_client()
    system_prompt = (
        "You are a strict evaluator for a knowledge-graph retention benchmark.\n"
        "You will be given:\n"
        "1) A FACT statement.\n"
        "2) A SUBGRAPH (nodes + directed edges) retrieved from a KG.\n\n"
        "Decide whether the FACT can be supported or inferred using ONLY the provided SUBGRAPH.\n"
        "- Do NOT use external or world knowledge.\n"
        "- Do NOT assume missing edges.\n"
        "- If the subgraph is insufficient or ambiguous, answer 0.\n\n"
        "Output format: return exactly one character: 1 or 0."
    )
    user_prompt = (
        f"FACT:\n{correct_answer}\n\n"
        f"SUBGRAPH:\n{context}\n\n"
        "Can the FACT be supported or inferred from the SUBGRAPH alone?\n"
        "Answer with exactly: 1 or 0."
    )
    try:
        resp = client.responses.create(
            model=OPENAI_MODEL_JUDGE,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_output_tokens=64,
        )
        text = resp.output[0].content[0].text.strip()
    except Exception as e:
        print(f"[judge] Error calling OpenAI: {e}")
        return 0
    if text == "1":
        return 1
    return 0


# ============================================================
# 7. Evaluation helper
# ============================================================

def evaluate_accuracy_for_graph(
    query_embedder: HFEmbedder,
    retriever: WeightedGraphRetriever,
    queries: List[str],
    method_name: str,
    snapshot_label: str,
    dataset_id: int,
    results_dir: str,
    k: int = TOP_K_NODES,
    verbose: bool = False,
) -> Dict:
    os.makedirs(results_dir, exist_ok=True)
    query_embs = query_embedder.encode_batch(queries)

    correct = 0
    results = []
    verbatim_hits = 0

    for qi, fact in enumerate(queries):
        q_emb = query_embs[qi]
        top_nodes, expanded_nodes, edges, context_text = retriever.retrieve_induced_subgraph_context(
            q_emb, k=k, hops=HOPS
        )
        if LOG_VERBATIM_FACT_IN_CONTEXT and contains_full_fact_verbatim(fact, context_text):
            verbatim_hits += 1
        evaluation = gpt_evaluate_response_strict(fact, context_text)
        results.append({
            "correct_answer": fact,
            "retrieved_context": context_text,
            "evaluation": int(evaluation),
            "top_nodes": [{"id": nid, "sim": float(sim)} for nid, sim in top_nodes],
            "num_expanded_nodes": int(len(expanded_nodes)),
            "num_induced_edges": int(len(edges)),
            "verbatim_fact_in_context": bool(contains_full_fact_verbatim(fact, context_text)),
        })
        correct += evaluation

    accuracy = correct / len(queries) if queries else 0.0

    summary = {
        "method": method_name,
        "snapshot_label": snapshot_label,
        "dataset_id": dataset_id,
        "num_queries": len(queries),
        "correct": correct,
        "accuracy": accuracy,
        "verbatim_fact_hits": verbatim_hits,
    }

    out_path = os.path.join(results_dir, f"results_{method_name}_{snapshot_label}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results}, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"  [{method_name}] snapshot={snapshot_label} dataset_id={dataset_id} "
              f"accuracy={accuracy:.2%} ({correct}/{len(queries)})")
    return summary


# ============================================================
# 8. Aggregation & printing helpers
# ============================================================

def aggregate_method_stats(summaries: List[Dict]) -> Dict[str, float]:
    if not summaries:
        return {"mean_accuracy": 0.0, "num_essays": 0}
    accs = [s["accuracy"] for s in summaries]
    return {"mean_accuracy": float(np.mean(accs)), "num_essays": len(accs)}


def compare_methods(all_summaries: Dict[str, List[Dict]]) -> Dict[str, Dict]:
    return {m: aggregate_method_stats(sums) for m, sums in all_summaries.items()}


def print_comparison_table(comparison: Dict[str, Dict]):
    print("\n=== Method Comparison (Mean Accuracy across evaluated snapshots) ===")
    print(f"{'Method':<15} | {'Mean Acc':>8} | {'#Snaps':>7}")
    print("-" * 40)
    for m, stats in comparison.items():
        print(f"{m:<15} | {stats['mean_accuracy']*100:8.2f}% | {stats['num_essays']:7d}")


def print_per_snapshot_table(all_summaries: Dict[str, List[Dict]], methods: List[str]):
    by_snap: Dict[str, Dict[str, Dict]] = {}
    for method, summaries in all_summaries.items():
        for s in summaries:
            snap = s.get("snapshot_label", "UNKNOWN")
            by_snap.setdefault(snap, {})[method] = s
    if not by_snap:
        print("\n[INFO] No per-snapshot summaries to report.")
        return

    header = f"{'Snapshot':>10} | {'DatasetID':>9}"
    for m in methods:
        header += f" | {m:^20}"
    print("\n=== Per-Snapshot Accuracy (all methods) ===")
    print(header)
    print("-" * len(header))

    for snap in sorted(by_snap.keys()):
        row_methods = by_snap[snap]
        any_summary = next(iter(row_methods.values()))
        dataset_id = any_summary.get("dataset_id", -1)
        line = f"{snap:>10} | {dataset_id:9d}"
        for m in methods:
            s = row_methods.get(m)
            if s is None:
                cell = "N/A"
            else:
                acc = s["accuracy"]
                n = s["num_queries"]
                c = int(round(acc * n))
                cell = f"{acc*100:5.2f}% ({c}/{n})"
            line += f" | {cell:>20}"
        print(line)


# ============================================================
# 8b. Snapshot discovery
# ============================================================

def discover_snapshots(root: Path, max_snapshots: Optional[int]) -> List[Tuple[str, Path]]:
    candidates = []
    for p in sorted(root.glob("KG_Essay_*")):
        if not p.is_dir():
            continue
        snapshot_label = p.name.replace("KG_Essay_", "")
        nodes_csv = p / "KG" / "nodes.csv"
        rels_csv = p / "KG" / "rels_fixed_no_raw.csv"
        if not nodes_csv.exists() or not rels_csv.exists():
            print(f"[warn] Missing KG CSVs in {p}, skipping.")
            continue
        candidates.append((snapshot_label, p))
    candidates.sort(key=lambda x: x[0])
    if max_snapshots is not None:
        candidates = candidates[:max_snapshots]
    print(f"[info] Discovered {len(candidates)} usable KG snapshots under {root}")
    return candidates


def build_id_to_item_map(dataset: List[Dict]) -> Dict[int, Dict]:
    return {int(item["id"]): item for item in dataset}


# ============================================================
# 9. Main evaluation loop — NOW WITH 5 METHODS
# ============================================================



def validate_id_alignment(
    dataset: List[Dict],
    snapshots: List[Tuple[str, Path]],
    methods: List[str],
) -> None:
    """
    Pre-flight check: for every essay ID we intend to evaluate, verify that:
      1. The ID exists in the evaluation dataset
      2. The dataset item has generated_queries
      3. Every baseline method has KG data under the correct key
      4. TRACE KG snapshot has the required CSV files
    Raises ValueError with a detailed message on any mismatch.
    """
    id_map = build_id_to_item_map(dataset)

    METHOD_TO_KEY = {
        "kggen":        "kggen",
        "graphrag":     "graphrag_kg",
        "openie":       "openie_kg",
        "autoschemakg": "autoschemakg",
    }

    errors = []

    for snapshot_label, snapshot_path in snapshots:
        try:
            dataset_id = int(snapshot_label.lstrip("0") or "0")
        except ValueError:
            errors.append(f"  Snapshot '{snapshot_label}': cannot parse integer ID from folder name")
            continue

        # 1. ID exists in dataset?
        item = id_map.get(dataset_id)
        if item is None:
            errors.append(
                f"  essay_id={dataset_id}: NOT FOUND in mine_evaluation_dataset.json"
            )
            continue

        # 2. Has queries?
        if not item.get("generated_queries"):
            errors.append(
                f"  essay_id={dataset_id}: has no 'generated_queries' — nothing to evaluate"
            )

        # 3. Each method has data?
        for method in methods:
            if method == "tracekg":
                # Check snapshot CSVs exist
                nodes_csv = snapshot_path / "KG" / "nodes.csv"
                rels_csv = snapshot_path / "KG" / "rels_fixed_no_raw.csv"
                if not nodes_csv.exists():
                    errors.append(f"  essay_id={dataset_id}: TRACE KG missing {nodes_csv}")
                if not rels_csv.exists():
                    errors.append(f"  essay_id={dataset_id}: TRACE KG missing {rels_csv}")
                continue

            kg_key = METHOD_TO_KEY.get(method)
            if kg_key is None:
                continue

            kg_data = item.get(kg_key)
            if kg_data is None:
                errors.append(
                    f"  essay_id={dataset_id}: method '{method}' expects key '{kg_key}' but it is MISSING"
                )
            elif not kg_data.get("relations"):
                errors.append(
                    f"  essay_id={dataset_id}: method '{method}' key '{kg_key}' exists but has NO relations"
                )

    if errors:
        msg = (
            "\n╔══════════════════════════════════════════════════════════╗\n"
            "║  ID ALIGNMENT VALIDATION FAILED                        ║\n"
            "╚══════════════════════════════════════════════════════════╝\n"
            "The following mismatches were detected BEFORE running evaluation.\n"
            "This means some methods would be evaluated on the wrong essay.\n\n"
            + "\n".join(errors)
            + "\n\nFix the data sources so all methods align on the same essay IDs."
        )
        raise ValueError(msg)

    print(f"[✓] ID alignment validated: {len(snapshots)} snapshots × {len(methods)} methods — all consistent.")

def run_full_evaluation_over_snapshots(
    dataset_json_path: Path,
    snapshots_root: Path,
    output_root: str,
    methods: List[str],
    essay_ids: List[int],                  # ★ NEW: explicit list — the single source of truth
    k: int = TOP_K_NODES,
    max_snapshots: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, List[Dict]]:

    with open(dataset_json_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    id_map = build_id_to_item_map(dataset)

    # Build snapshot list ONLY for the requested essay_ids (not "whatever folders exist")
    snapshots: List[Tuple[str, Path]] = []
    for eid in sorted(essay_ids):
        label = f"{eid:03d}"
        snap_path = snapshots_root / f"KG_Essay_{label}"
        if snap_path.is_dir():
            snapshots.append((label, snap_path))
        else:
            print(f"[warn] Requested essay_id={eid} but snapshot folder {snap_path} does not exist.")

    if not snapshots:
        print("[FATAL] No snapshots found for any of the requested essay IDs.")
        return {m: [] for m in methods}

    if max_snapshots is not None:
        snapshots = snapshots[:max_snapshots]

    print(f"[info] Will evaluate {len(snapshots)} snapshots for essay IDs: {[int(s[0]) for s in snapshots]}")



    # ★ PRE-FLIGHT: validate all IDs align across all data sources
    validate_id_alignment(dataset, snapshots, methods)
    


    ent_embedder = HFEmbedder(ENT_EMBED_MODEL, DEVICE)
    rel_embedder = HFEmbedder(REL_EMBED_MODEL, DEVICE)
    query_embedder = ent_embedder  # share weights

    all_summaries: Dict[str, List[Dict]] = {m: [] for m in methods}

    for snapshot_label, snapshot_path in snapshots:
        # Try to find dataset_id from snapshot label
        try:
            dataset_id = int(snapshot_label.lstrip("0") or "0")
        except ValueError:
            dataset_id = -1

        item = id_map.get(dataset_id, None)
        if item is None:
            print(f"[warn] snapshot {snapshot_label} → dataset_id={dataset_id} not found, skipping.")
            continue

        queries = item.get("generated_queries", [])
        if not queries:
            continue

        print(f"\n{'='*60}")
        print(f"Snapshot {snapshot_label}  →  dataset_id={dataset_id}  ({len(queries)} queries)")
        print(f"{'='*60}")

        # ── TRACE KG ──
        nodes_csv = snapshot_path / "KG" / "nodes.csv"
        rels_csv = snapshot_path / "KG" / "rels_fixed_no_raw.csv"
        nodes_df = pd.read_csv(nodes_csv)
        rels_df = pd.read_csv(rels_csv)

        trace_node_embs, _ = compute_weighted_entity_embeddings(ent_embedder, nodes_df, ENT_WEIGHTS)
        _trace_rel_embs, _ = compute_weighted_relation_embeddings(rel_embedder, rels_df, nodes_df, REL_EMB_WEIGHTS)
        trace_graph, trace_node_info = build_tracekg_nx_and_nodeinfo(nodes_df, rels_df)
        trace_retriever = WeightedGraphRetriever(trace_node_embs, trace_graph, node_info=trace_node_info)

        if "tracekg" in methods:
            summaries_dir = os.path.join(output_root, "tracekg")
            s = evaluate_accuracy_for_graph(
                query_embedder=query_embedder, retriever=trace_retriever,
                queries=queries, method_name="tracekg",
                snapshot_label=snapshot_label, dataset_id=dataset_id,
                results_dir=summaries_dir, k=k, verbose=verbose,
            )
            all_summaries["tracekg"].append(s)

        # ── Baselines: kggen, graphrag, openie, AND autoschemakg ──
        # Map method name → JSON key in dataset
        METHOD_TO_KEY = {
            "kggen":         "kggen",
            "graphrag":      "graphrag_kg",
            "openie":        "openie_kg",
            "autoschemakg":  "autoschemakg",      # ← NEW
        }

        for method in methods:
            if method == "tracekg":
                continue

            kg_key = METHOD_TO_KEY.get(method)
            if kg_key is None:
                continue

            kg_data = item.get(kg_key, None)
            if kg_data is None:
                if verbose:
                    print(f"  [{method}] No KG data under key '{kg_key}' for dataset_id={dataset_id}, skipping.")
                continue

            sg = SimpleGraph.from_kggen_dict(kg_data)
            g_nx = sg.to_nx()

            node_ids = list(g_nx.nodes())
            if not node_ids:
                if verbose:
                    print(f"  [{method}] Empty KG for dataset_id={dataset_id}, skipping.")
                continue

            node_texts = [str(n) for n in node_ids]
            node_embs_arr = query_embedder.encode_batch(node_texts)
            node_embs = {nid: node_embs_arr[i] for i, nid in enumerate(node_ids)}
            retriever = WeightedGraphRetriever(node_embs, g_nx, node_info=None)

            summaries_dir = os.path.join(output_root, method)
            s = evaluate_accuracy_for_graph(
                query_embedder=query_embedder, retriever=retriever,
                queries=queries, method_name=method,
                snapshot_label=snapshot_label, dataset_id=dataset_id,
                results_dir=summaries_dir, k=k, verbose=verbose,
            )
            all_summaries[method].append(s)

    return all_summaries


# ============================================================
# 10. Main  — 5 methods
# ============================================================

def main():
    methods = ["kggen", "graphrag", "openie", "autoschemakg", "tracekg"]

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    all_summaries = run_full_evaluation_over_snapshots(
        dataset_json_path=DATASET_JSON_PATH,
        snapshots_root=KG_SNAPSHOTS_ROOT,
        output_root=OUTPUT_ROOT,
        methods=methods,
        essay_ids=EVAL_ESSAY_IDS,          # ★ explicit list — single source of truth
        k=8,
        max_snapshots=MAX_SNAPSHOTS,
        verbose=True,
    )

    comparison = compare_methods(all_summaries)
    print_per_snapshot_table(all_summaries, methods)
    print_comparison_table(comparison)

    # Save final comparison as JSON
    comp_path = os.path.join(OUTPUT_ROOT, "final_comparison.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"\n✅ Final comparison saved → {comp_path}")



#endregion#?     AutoSchemaKG as 5th Method
#?#########################  End  ##########################


if __name__ == "__main__":
    main()






