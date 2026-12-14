"""MINE-1 ablation: name-only ("simple") TRACE retriever.

Purpose:
    Ablation of the MINE-1 evaluation that replaces the weighted multi-field
    TRACE retriever with a simplified name-only embedding retriever, to isolate
    the contribution of the richer multi-field retrieval used in the main eval.

Inputs (files read):
    - The MINE-1 evaluation dataset JSON and TRACE-KG snapshots under the repo root.

Outputs (files written):
    - Ablation evaluation results / score tables for the simple retriever.

External tools / baselines used:
    - TRACE-KG (simple name-only retriever variant).
    - OpenAI API (gpt-5.1) for embeddings and the GPT judge (requires OPENAI_API_KEY).

Environment:
    Set TRACE_KG_ROOT to the TRACE-KG repo root (defaults to the current directory).
"""
#region:#?      simple Trace retriever

"""
Comparer V2: TRACE KG with SIMPLE embeddings (name-only, same as baselines)
============================================================================

Purpose: Ablation study to measure the contribution of TRACE KG's weighted
multi-field embeddings vs simple name-only embeddings.

CHANGES from V1:
  - TRACE KG nodes are embedded using entity_name ONLY (no desc, no ctx)
  - Results saved to a SEPARATE directory (will NOT overwrite V1 results)
  - Everything else is identical: same judge, same retrieval, same baselines

Run this AFTER V1 is complete. Compare the two result directories.
"""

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

# ★★★ KEY DIFFERENCE: No weighted embeddings for TRACE KG ★★★
# TRACE KG will use name-only embedding, identical to baselines.

ENT_EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OPENAI_MODEL_JUDGE = "gpt-5.1"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

# ── Paths ──
DATASET_JSON_PATH = Path("Experiments/MYNE/Ex1/QA_and_OthersAnswers/mine_evaluation_dataset_with_autoschemakg.json")
KG_SNAPSHOTS_ROOT = Path("Experiments/MYNE/Ex1/KGs_from_Essays_KFE")

# ★★★ SEPARATE OUTPUT DIRECTORY — will NOT touch V1 results ★★★
OUTPUT_ROOT = "Experiments/MYNE/Ex1/RES/tracekg_mine_results_v2_simple_embed"

MAX_SNAPSHOTS: Optional[int] = None

# ★★★ Run on ALL essays you have results for ★★★
EVAL_ESSAY_IDS: List[int] = [1, 2, 4, 6, 10, 14, 15, 24, 28, 30, 33, 44, 46, 47, 52, 53, 67, 68, 70, 76, 82, 88, 91]

# Retrieval params (identical to V1)
TOP_K_NODES = 8
HOPS = 2
MAX_CONTEXT_NODES = 250
MAX_CONTEXT_EDGES = 300
LOG_VERBATIM_FACT_IN_CONTEXT = True


# ============================================================
# 1. Env helper
# ============================================================

def _load_openai_key(envvar: str = OPENAI_API_KEY_ENV, fallback_path: str = ".env"):
    key = os.getenv(envvar, None)
    if key:
        return key
    if Path(fallback_path).exists():
        txt = Path(fallback_path).read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


# ============================================================
# 2. HF Embedder (identical to V1)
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
                batch, padding=True, truncation=True, return_tensors="pt", max_length=1024,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            pooled = mean_pool(out.last_hidden_state, attention_mask)
            embs.append(pooled.cpu().numpy())
        embs = np.vstack(embs)
        return normalize(embs, axis=1)


# ============================================================
# 3. SimpleGraph (identical to V1)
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
                relations.add((str(r[0]), str(r[1]), str(r[2])))
        return SimpleGraph(entities=entities, relations=relations)

    def to_nx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for e in self.entities:
            g.add_node(e, text=str(e))
        for s, rel, t in self.relations:
            g.add_edge(s, t, relation=str(rel))
        return g


# ============================================================
# 4. TRACE KG — SIMPLE NAME-ONLY EMBEDDING
# ============================================================

def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x)


def build_tracekg_simple_embeddings(
    embedder: HFEmbedder,
    nodes_df: pd.DataFrame,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, str]]]:
    """
    ★★★ SIMPLE VERSION: embed TRACE KG nodes using entity_name ONLY ★★★
    This is identical to how baselines are embedded.
    """
    node_ids = []
    node_names = []
    node_info = {}

    for _, row in nodes_df.iterrows():
        nid = safe_str(row["entity_id"])
        name = safe_str(row.get("entity_name", ""))
        cls_label = safe_str(row.get("class_label", ""))

        node_ids.append(nid)
        node_names.append(name if name.strip() else nid)  # fallback to ID if name empty
        node_info[nid] = {"name": name, "class_label": cls_label}

    # Embed using name only — exactly like baselines
    emb_arr = embedder.encode_batch(node_names)
    node_embs = {node_ids[i]: emb_arr[i] for i in range(len(node_ids))}

    return node_embs, node_info


def build_tracekg_nx(
    nodes_df: pd.DataFrame, rels_df: pd.DataFrame,
) -> nx.DiGraph:
    g = nx.DiGraph()
    for _, row in nodes_df.iterrows():
        nid = safe_str(row["entity_id"])
        g.add_node(nid,
                    entity_name=safe_str(row.get("entity_name", "")),
                    entity_description=safe_str(row.get("entity_description", "")),
                    class_label=safe_str(row.get("class_label", "")),
                    class_group=safe_str(row.get("class_group", "")),
                    node_properties=safe_str(row.get("node_properties", "")),
                    chunk_ids=safe_str(row.get("chunk_ids", "")))
    for _, row in rels_df.iterrows():
        sid = safe_str(row.get("start_id", ""))
        eid = safe_str(row.get("end_id", ""))
        rel_name = safe_str(row.get("canonical_rel_name", "")) or safe_str(row.get("raw_relation_name", ""))
        g.add_edge(sid, eid, relation=rel_name,
                   relation_id=safe_str(row.get("relation_id", "")),
                   chunk_id=safe_str(row.get("chunk_id", "")),
                   qualifiers=safe_str(row.get("qualifiers", "")))
    return g


# ============================================================
# 5. Retrieval (identical to V1)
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
        return [(u, v, data) for u, v, data in self.graph.edges(data=True)
                if u in nodes and v in nodes]

    def format_induced_subgraph(self, nodes: Set[str],
                                edges: List[Tuple[str, str, Dict[str, Any]]]) -> str:
        lines = ["NODES:"]
        for nid in sorted(nodes)[:MAX_CONTEXT_NODES]:
            lines.append(f"  - {self._node_label(nid)}")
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
# 6. GPT Judge (identical to V1)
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
    return 1 if text == "1" else 0


# ============================================================
# 7. Evaluation helper (identical to V1)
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
        "embedding_mode": "simple_name_only",  # ★ tag for identification
    }

    out_path = os.path.join(results_dir, f"results_{method_name}_{snapshot_label}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results}, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"  [{method_name}] snapshot={snapshot_label} dataset_id={dataset_id} "
              f"accuracy={accuracy:.2%} ({correct}/{len(queries)})")
    return summary


# ============================================================
# 8. Aggregation (identical to V1)
# ============================================================

def aggregate_method_stats(summaries: List[Dict]) -> Dict[str, float]:
    if not summaries:
        return {"mean_accuracy": 0.0, "num_essays": 0}
    accs = [s["accuracy"] for s in summaries]
    return {"mean_accuracy": float(np.mean(accs)), "num_essays": len(accs)}


def compare_methods(all_summaries: Dict[str, List[Dict]]) -> Dict[str, Dict]:
    return {m: aggregate_method_stats(sums) for m, sums in all_summaries.items()}


def print_comparison_table(comparison: Dict[str, Dict]):
    print("\n=== Method Comparison — V2 SIMPLE EMBED (Mean Accuracy) ===")
    print(f"{'Method':<20} | {'Mean Acc':>8} | {'#Snaps':>7}")
    print("-" * 45)
    for m, stats in comparison.items():
        print(f"{m:<20} | {stats['mean_accuracy']*100:8.2f}% | {stats['num_essays']:7d}")


# ============================================================
# 9. Main — TRACE KG ONLY (baselines unchanged, skip re-running them)
# ============================================================

def main():
    """
    Only re-evaluate TRACE KG with simple embeddings.
    Baselines are identical — no need to waste API calls re-running them.
    """
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    with open(DATASET_JSON_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    id_map = {int(item["id"]): item for item in dataset}

    embedder = HFEmbedder(ENT_EMBED_MODEL, DEVICE)

    tracekg_summaries = []

    for eid in sorted(EVAL_ESSAY_IDS):
        label = f"{eid:03d}"
        snap_path = KG_SNAPSHOTS_ROOT / f"KG_Essay_{label}"

        if not snap_path.is_dir():
            print(f"[warn] Snapshot for essay {eid} not found, skipping.")
            continue

        nodes_csv = snap_path / "KG" / "nodes.csv"
        rels_csv = snap_path / "KG" / "rels_fixed_no_raw.csv"
        if not nodes_csv.exists() or not rels_csv.exists():
            print(f"[warn] Missing CSVs for essay {eid}, skipping.")
            continue

        item = id_map.get(eid)
        if item is None:
            print(f"[warn] Essay {eid} not in dataset, skipping.")
            continue

        queries = item.get("generated_queries", [])
        if not queries:
            continue

        print(f"\n{'='*60}")
        print(f"Essay {eid} — TRACE KG with SIMPLE name-only embedding")
        print(f"{'='*60}")

        nodes_df = pd.read_csv(nodes_csv)
        rels_df = pd.read_csv(rels_csv)

        # ★★★ THE KEY DIFFERENCE: simple name-only embeddings ★★★
        node_embs, node_info = build_tracekg_simple_embeddings(embedder, nodes_df)
        graph = build_tracekg_nx(nodes_df, rels_df)
        retriever = WeightedGraphRetriever(node_embs, graph, node_info=node_info)

        results_dir = os.path.join(OUTPUT_ROOT, "tracekg")
        s = evaluate_accuracy_for_graph(
            query_embedder=embedder, retriever=retriever,
            queries=queries, method_name="tracekg",
            snapshot_label=label, dataset_id=eid,
            results_dir=results_dir, k=TOP_K_NODES, verbose=True,
        )
        tracekg_summaries.append(s)

    # ── Summary ──
    if tracekg_summaries:
        accs = [s["accuracy"] for s in tracekg_summaries]
        print(f"\n{'='*60}")
        print(f"V2 SIMPLE EMBED — TRACE KG Results")
        print(f"{'='*60}")
        print(f"  Essays evaluated: {len(accs)}")
        print(f"  Mean accuracy:    {np.mean(accs)*100:.2f}%")
        print(f"  Std:              {np.std(accs, ddof=1)*100:.2f}%")
        print(f"  Min:              {min(accs)*100:.1f}%")
        print(f"  Max:              {max(accs)*100:.1f}%")

        # Per-essay breakdown
        print(f"\n  {'EID':>4} | {'Acc':>7}")
        print(f"  {'-'*16}")
        for s in tracekg_summaries:
            print(f"  {s['dataset_id']:4} | {s['accuracy']*100:6.1f}%")

        # Save
        comp_path = os.path.join(OUTPUT_ROOT, "tracekg_simple_embed_summary.json")
        with open(comp_path, "w", encoding="utf-8") as f:
            json.dump({
                "embedding_mode": "simple_name_only",
                "note": "TRACE KG with name-only embedding (no desc/ctx). Ablation study.",
                "mean_accuracy": float(np.mean(accs)),
                "std_accuracy": float(np.std(accs, ddof=1)),
                "num_essays": len(accs),
                "per_essay": tracekg_summaries,
            }, f, indent=2)
        print(f"\n✅ Results saved → {comp_path}")
    else:
        print("\n❌ No essays evaluated.")


if __name__ == "__main__":
    main()

#endregion#?    simple Trace retriever
#?#########################  End  ##########################






