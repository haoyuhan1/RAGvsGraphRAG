import os
import re
import argparse
import json
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any

import pandas as pd
import tiktoken
from vllm import LLM, SamplingParams

from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
from graphrag.query.indexer_adapters import (
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.query.llm.oai.chat_openai import ChatOpenAI
from graphrag.query.llm.oai.embedding import OpenAIEmbedding
from graphrag.query.llm.oai.typing import OpenaiApiType
from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
from graphrag.query.structured_search.local_search.search import LocalSearch
from graphrag.vector_stores.lancedb import LanceDBVectorStore

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode

# -----------------------------
# Args
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="QM")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--model_size", type=str, default="8B")
    parser.add_argument("--max_steps", type=int, default=2)
    parser.add_argument("--ircot", action="store_true", default=False)
    parser.add_argument("--rerank", action="store_true", default=False)
    parser.add_argument("--rerank_topk", type=int, default=10)
    return parser.parse_args()


# -----------------------------
# IRCoT prompt
# -----------------------------
IRCOT_SYSTEM_PROMPT = (
    "You serve as an intelligent assistant, adept at facilitating users through complex, multi-hop reasoning "
    "across multiple documents. This task is illustrated through demonstrations, each consisting of a document "
    "set paired with a relevant question and its multi-hop reasoning thoughts. Your task is to generate one thought "
    "for current step, DON'T generate the whole thoughts at once! If you reach what you believe to be the final step, "
    "start with \"So the answer is:\"."
)


def build_ircot_prompt(question: str, context: str, thoughts: Optional[List[str]] = None) -> str:
    doc_context = f"Context:\n{context}\n\n"
    q = f"Question: {question}\nThought: "
    if thoughts:
        q += " ".join(thoughts)

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{IRCOT_SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{doc_context}{q}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return prompt


# -----------------------------
# Prompt section parsing
# -----------------------------
_SECTION_RE = re.compile(r"^-{5}(Reports|Entities|Relationships|Sources)-{5}\s*$", re.MULTILINE)

_DOUBLE_NL_TOKEN = "__GRAPHRAG_DBL_NL__"

def _restore_double_newlines(s: str) -> str:
    return (s or "").replace(_DOUBLE_NL_TOKEN, "\n\n")


def parse_prompt_sections(prompt: str) -> Dict[str, str]:
    """
    Returns raw blocks (strings) for keys: reports/entities/relationships/sources
    """
    matches = list(_SECTION_RE.finditer(prompt))
    if not matches:
        return {}

    sections: Dict[str, str] = {}
    for i, m in enumerate(matches):
        name = m.group(1).lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(prompt)
        block = prompt[start:end].strip("\n")
        sections[name] = block
    return sections


def rebuild_prompt(sections: Dict[str, Any]) -> str:
    """
    sections:
      - reports: str (raw block)
      - entities/relationships/sources: List[str] rows (header + rows), OR ""/[] if empty
    """
    section_order = ["reports", "entities", "relationships", "sources"]
    section_names = {
        "reports": "Reports",
        "entities": "Entities",
        "relationships": "Relationships",
        "sources": "Sources",
    }

    parts: List[str] = []
    for key in section_order:
        if key not in sections:
            continue
        content = sections[key]
        if not content:
            continue

        header = f"-----{section_names[key]}-----"

        if key == "reports":
            # keep as raw string
            block = str(content).strip()
            parts.append(f"{header}\n{block}")
        else:
            # rows list
            if isinstance(content, str):
                # if someone passed raw string, fall back to split
                rows = content.strip().split("\n")
            else:
                rows = list(content)

            # restore token back to '\n\n' in every row
            rows = [_restore_double_newlines(r) for r in rows if r is not None]
            block = "\n".join(rows).strip()
            if block:
                parts.append(f"{header}\n{block}")

    return "\n\n".join(parts)


def _col_index(header_row: str) -> Dict[str, int]:
    cols = [c.strip().lower() for c in (header_row or "").split("|")]
    return {name: i for i, name in enumerate(cols) if name}


def _safe_get(parts: List[str], idx: int, default: str = "") -> str:
    if 0 <= idx < len(parts):
        return (parts[idx] or "").strip()
    return default


def _truncate(s: str, max_chars: int) -> str:
    s = s or ""
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "..."


_ROW_START_RE_NUMERIC = re.compile(r"(?m)^(?P<id>\d+)\|")  # 行首：数字id + '|'


def parse_pipe_table_rows_by_id(block: str) -> Tuple[str, Dict[str, str]]:
    if not block:
        return "", {}

    text = block.strip("\n")
    lines = text.split("\n", 1)
    header = lines[0].strip() if lines else ""
    rest = lines[1] if len(lines) > 1 else ""

    if not rest.strip():
        return header, {}

    matches = list(_ROW_START_RE_NUMERIC.finditer(rest))
    if not matches:
        return header, {}

    rows_by_id: Dict[str, str] = {}
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(rest)
        row_blob = rest[start:end].rstrip("\n")
        row_id = m.group("id").strip()
        if row_id:
            # keep raw row blob (may contain embedded '\n')
            rows_by_id[row_id] = row_blob

    return header, rows_by_id


def get_row_by_id(block: str) -> Tuple[str, Dict[str, str]]:
    return parse_pipe_table_rows_by_id(block)


def get_entity_name_from_row(row: str, name_col: int = 1) -> str:
    parts = (row or "").split("|")
    if len(parts) > name_col:
        return parts[name_col].strip()
    return ""


# -----------------------------
# Candidate subgraph construction for rerank
# -----------------------------
def _serialize_entity_subgraph(
    entity_name: str,
    description: str,
    rel_texts: List[str],
    src_texts: List[str],
    max_rels: int,
    max_sources: int,
    source_trunc_chars: int,
) -> str:
    lines = [f"Entity: {entity_name}"]

    if description:
        lines.append(f"Description: {description.strip()}")

    if rel_texts:
        lines.append("Key Relationships:")
        for r in rel_texts[:max_rels]:
            lines.append(f"- {r}")

    if src_texts:
        lines.append("Supporting Evidence:")
        for s in src_texts[:max_sources]:
            lines.append(f"- {_truncate((s or '').strip(), source_trunc_chars)}")

    return "\n".join(lines)


def _split_row_keep_newlines(row_blob: str) -> List[str]:
    """
    Split a row by '|' but KEEP embedded '\n' inside cells.
    Because row_blob may contain '\n', but it's still one row.
    """
    return [c.strip() for c in (row_blob or "").split("|")]


def extract_entity_subgraphs(
    prompt: str,
    entity_scores: Dict[str, float],
    source_to_entities: Optional[Dict[str, List[str]]] = None,
    max_rels_per_entity: int = 5,
    max_sources_per_entity: int = 3,
    source_trunc_chars: int = 220,
    fallback_name_match_sources: bool = False,
) -> List[Tuple[str, str, str, float]]:
    """
    Build rerank candidates per entity, using robust section parsing (row-start anchors),
    safe with embedded '\n' inside any cell.

    Returns: List[(entity_id, entity_name, subgraph_text, original_score)]
    """
    sections = parse_prompt_sections(prompt)

    ent_block = sections.get("entities", "")
    rel_block = sections.get("relationships", "")
    src_block = sections.get("sources", "")

    ent_header, ent_rows_by_id = get_row_by_id(ent_block)
    rel_header, rel_rows_by_id = get_row_by_id(rel_block)
    src_header, src_rows_by_id = get_row_by_id(src_block)

    if not ent_header or not ent_rows_by_id:
        return []

    # -------------------------
    # Entities
    # -------------------------
    ent_col = _col_index(ent_header)
    eid_i = ent_col.get("id", 0)
    name_i = ent_col.get("entity", ent_col.get("name", 1))
    desc_i = ent_col.get("description", 2)

    # eid -> (name, desc, score)
    entity_dict: Dict[str, Tuple[str, str, float]] = {}
    for eid, row_blob in ent_rows_by_id.items():
        parts = _split_row_keep_newlines(row_blob)
        name = _safe_get(parts, name_i, "")
        if not eid or not name:
            continue
        desc = _safe_get(parts, desc_i, "")
        score = float(entity_scores.get(str(eid), 0.0))
        entity_dict[str(eid)] = (name, desc, score)
    if not entity_dict:
        return []

    # -------------------------
    # Relationships (name-based)
    # -------------------------
    entity_relationships: Dict[str, List[str]] = {}  # entity_name -> [rel_text,...]
    if rel_header and rel_rows_by_id:
        rel_col = _col_index(rel_header)
        src_i = rel_col.get("source", 1)
        tgt_i = rel_col.get("target", 2)
        rdesc_i = rel_col.get("description", 3)

        for _, row_blob in rel_rows_by_id.items():
            parts = _split_row_keep_newlines(row_blob)
            src = _safe_get(parts, src_i, "")
            tgt = _safe_get(parts, tgt_i, "")
            rdesc = _safe_get(parts, rdesc_i, "")
            if not src or not tgt:
                continue
            rel_text = f"{src} -> {tgt}"
            if rdesc:
                rel_text += f": {rdesc}"
            entity_relationships.setdefault(src, []).append(rel_text)
            entity_relationships.setdefault(tgt, []).append(rel_text)

    # -------------------------
    # Sources
    # -------------------------
    source_text_by_id: Dict[str, str] = {}
    if src_header and src_rows_by_id:
        src_col = _col_index(src_header)
        sid_i = src_col.get("id", 0)
        text_i = src_col.get("text", 1)

        # rows_by_id key is already id, but we still read cols safely
        for sid, row_blob in src_rows_by_id.items():
            parts = _split_row_keep_newlines(row_blob)
            sid2 = _safe_get(parts, sid_i, sid).strip()
            text = _safe_get(parts, text_i, "")
            if sid2 and text:
                source_text_by_id[str(sid2)] = text

    # -------------------------
    # Attach sources to entities
    # -------------------------
    entity_sources: Dict[str, List[str]] = {}  # entity_name -> [source_text,...]
    if source_to_entities is not None and source_text_by_id:
        for sid, eids in source_to_entities.items():
            st = source_text_by_id.get(str(sid).strip())
            if not st:
                continue
            for eid in eids:
                eid = str(eid).strip()
                if eid in entity_dict:
                    ename = entity_dict[eid][0]
                    entity_sources.setdefault(ename, []).append(st)

    if (source_to_entities is None or not source_to_entities) and fallback_name_match_sources and source_text_by_id:
        # optional fallback: name match in source text
        for _, (ename, _, _) in entity_dict.items():
            en_l = ename.lower()
            for st in source_text_by_id.values():
                if en_l and en_l in (st or "").lower():
                    entity_sources.setdefault(ename, []).append(st)

    # -------------------------
    # Build candidate subgraph text per entity
    # -------------------------
    results: List[Tuple[str, str, str, float]] = []
    for eid, (ename, desc, score) in entity_dict.items():
        rels = entity_relationships.get(ename, [])
        srcs = entity_sources.get(ename, [])

        subgraph_text = _serialize_entity_subgraph(
            entity_name=ename,
            description=desc,
            rel_texts=rels,
            src_texts=srcs,
            max_rels=max_rels_per_entity,
            max_sources=max_sources_per_entity,
            source_trunc_chars=source_trunc_chars,
        )
        results.append((eid, ename, subgraph_text, score))

    return results


def rerank_and_rebuild_prompt(
    prompt: str,
    entity_scores: Dict[str, float],
    query: str,
    reranker,
    top_n: int = 10,
    source_to_entities: Optional[Dict[str, List[str]]] = None,
    max_rels_per_entity: int = 5,
    max_sources_per_entity: int = 3,
    source_trunc_chars: int = 220,
) -> str:
    if not prompt or not isinstance(query, str):
        return prompt

    # 1) build entity subgraph candidates (robust parsing)
    entity_info = extract_entity_subgraphs(
        prompt=prompt,
        entity_scores=entity_scores,
        source_to_entities=source_to_entities,
        max_rels_per_entity=max_rels_per_entity,
        max_sources_per_entity=max_sources_per_entity,
        source_trunc_chars=source_trunc_chars,
    )
    if not entity_info:
        return prompt

    # 2) rerank candidates
    retrieved_nodes: List[NodeWithScore] = []
    for eid, _, subgraph_text, orig_score in entity_info:
        retrieved_nodes.append(
            NodeWithScore(
                node=TextNode(text=subgraph_text, metadata={"entity_id": str(eid)}),
                score=float(orig_score),
            )
        )

    qb = QueryBundle(query_str=query)
    reranked_nodes = reranker.postprocess_nodes(retrieved_nodes, qb)
    if not reranked_nodes:
        return prompt

    # 3) pick top_n entity_ids IN ORDER, dedup while keeping first occurrence
    top_n = min(int(top_n), len(reranked_nodes))
    ordered_entity_ids: List[str] = []
    seen = set()
    for n in reranked_nodes[:top_n]:
        eid = str(n.node.metadata.get("entity_id", "")).strip()
        if not eid or eid == "None":
            continue
        if eid not in seen:
            seen.add(eid)
            ordered_entity_ids.append(eid)

    if not ordered_entity_ids:
        return prompt

    sections = parse_prompt_sections(prompt)

    # -------------------------
    # Entities (ROBUST, ORDERED)
    # -------------------------
    ent_header, ent_rows_by_id = get_row_by_id(sections.get("entities", ""))
    kept_entity_rows: List[str] = []
    top_entity_names: set = set()

    if ent_header:
        kept_entity_rows.append(ent_header)

    for eid in ordered_entity_ids:
        row_blob = ent_rows_by_id.get(eid)
        if not row_blob:
            continue
        kept_entity_rows.append(row_blob)
        name = get_entity_name_from_row(row_blob, name_col=1)
        if name:
            top_entity_names.add(name)

    # -------------------------
    # Relationships (ROBUST)
    # Keep rel if src or tgt name in kept entity names
    # -------------------------
    rel_header, rel_rows_by_id = get_row_by_id(sections.get("relationships", ""))
    kept_rel_rows: List[str] = []
    if rel_header:
        kept_rel_rows.append(rel_header)

    if rel_header and rel_rows_by_id and top_entity_names:
        colmap = _col_index(rel_header)
        src_i = colmap.get("source", 1)
        tgt_i = colmap.get("target", 2)

        # dict preserves insertion order => stable
        for _, row_blob in rel_rows_by_id.items():
            parts = _split_row_keep_newlines(row_blob)
            src = _safe_get(parts, src_i, "")
            tgt = _safe_get(parts, tgt_i, "")
            if (src in top_entity_names) or (tgt in top_entity_names):
                kept_rel_rows.append(row_blob)

    # -------------------------
    # Sources (ROBUST)
    # Keep source row if it links to any kept entity_id (via source_to_entities)
    # If mapping missing => keep-all sources (safer)
    # -------------------------
    src_header, src_rows_by_id = get_row_by_id(sections.get("sources", ""))
    kept_src_rows: List[str] = []
    if src_header:
        kept_src_rows.append(src_header)

    kept_eid_set = set(ordered_entity_ids)

    if src_header and src_rows_by_id:
        if source_to_entities is not None:
            for sid, row_blob in src_rows_by_id.items():
                linked = [str(x).strip() for x in source_to_entities.get(str(sid).strip(), [])]
                if any(eid in kept_eid_set for eid in linked):
                    kept_src_rows.append(row_blob)
        else:
            # mapping absent => keep all sources
            for _, row_blob in src_rows_by_id.items():
                kept_src_rows.append(row_blob)

    # 4) rebuild prompt (Reports untouched)
    return rebuild_prompt(
        {
            "reports": sections.get("reports", ""),
            "entities": kept_entity_rows if len(kept_entity_rows) > 1 else [],
            "relationships": kept_rel_rows if len(kept_rel_rows) > 1 else [],
            "sources": kept_src_rows if len(kept_src_rows) > 1 else [],
        }
    )


# -----------------------------
# Merge results for IRCoT
# -----------------------------
def merge_graphrag_results(
    prompt1: str,
    entity_scores1: Dict[str, float],
    source_to_entities1: Dict[str, List[str]],
    prompt2: str,
    entity_scores2: Dict[str, float],
    source_to_entities2: Dict[str, List[str]],
    top_k_entities: int = 20,
    score_merge: str = "max",
) -> Tuple[str, Dict[str, float], Dict[str, List[str]]]:
    """
    Merge two retrieval prompts by entity scores; keep only top-k entities and derived content.
    Reports: keep prompt1's reports (so the first retrieval's reports stay dominant / stable).
    """

    # 1) merge scores
    all_entity_scores: Dict[str, float] = {}
    all_entities = set(entity_scores1.keys()) | set(entity_scores2.keys())
    for eid in all_entities:
        s1 = float(entity_scores1.get(eid, 0.0))
        s2 = float(entity_scores2.get(eid, 0.0))
        if score_merge == "max":
            all_entity_scores[eid] = max(s1, s2)
        elif score_merge == "sum":
            all_entity_scores[eid] = s1 + s2
        elif score_merge == "avg":
            cnt = (1 if eid in entity_scores1 else 0) + (1 if eid in entity_scores2 else 0)
            all_entity_scores[eid] = (s1 + s2) / cnt if cnt > 0 else 0.0
        else:
            all_entity_scores[eid] = max(s1, s2)

    sorted_entities = sorted(all_entity_scores.items(), key=lambda x: x[1], reverse=True)
    top_k_entity_ids = set([eid for eid, _ in sorted_entities[:top_k_entities]])
    merged_entity_scores = {eid: score for eid, score in sorted_entities[:top_k_entities]}

    # 2) parse sections
    sections1 = parse_prompt_sections(prompt1)
    sections2 = parse_prompt_sections(prompt2)

    # 3) entities rows
    header1, entities1 = get_row_by_id(sections1.get("entities", ""))
    header2, entities2 = get_row_by_id(sections2.get("entities", ""))
    all_entities_rows = {**entities1, **entities2}

    # header
    entity_header = header1 if header1 else (header2 if header2 else "")
    
    filtered_entity_rows: List[str] = []
    top_k_entity_names: set = set()
    if entity_header:
        filtered_entity_rows.append(entity_header)

    # keep stable ordering: use score order
    for eid, _ in sorted_entities[:top_k_entities]:
        if eid in all_entities_rows:
            row = all_entities_rows[eid]  # token-protected row
            filtered_entity_rows.append(row)
            name = get_entity_name_from_row(row)
            if name:
                top_k_entity_names.add(name)
    # restore token in entity rows before rebuild
    filtered_entity_rows = [_restore_double_newlines(r) for r in filtered_entity_rows]

    # 4) relationships
    rel_header1, rel_rows1 = get_row_by_id(sections1.get("relationships", ""))
    rel_header2, rel_rows2 = get_row_by_id(sections2.get("relationships", ""))
    rel_header = rel_header1 if rel_header1 else (rel_header2 if rel_header2 else "")

    all_rel_rows: Dict[str, str] = {}
    for rows in (rel_rows1, rel_rows2):
        for row, value in rows.items():
            parts = value.split("|")
            if len(parts) >= 3:
                rel_id = parts[0].strip()
                src = parts[1].strip()
                tgt = parts[2].strip()
                if src in top_k_entity_names or tgt in top_k_entity_names:
                    all_rel_rows[rel_id] = value

    filtered_rel_rows = [rel_header] if rel_header else []
    filtered_rel_rows.extend(list(all_rel_rows.values()))

    # 5) merge source_to_entities and filter to top-k
    merged_source_to_entities: Dict[str, List[str]] = {}
    all_sources = set(source_to_entities1.keys()) | set(source_to_entities2.keys())
    for sid in all_sources:
        eids = list(set(source_to_entities1.get(sid, []) + source_to_entities2.get(sid, [])))
        eids = [e for e in eids if e in top_k_entity_ids]
        if eids:
            merged_source_to_entities[sid] = eids

    # 6) filter sources rows
    src_header1, src_rows1 = get_row_by_id(sections1.get("sources", ""))
    src_header2, src_rows2 = get_row_by_id(sections2.get("sources", ""))
    source_header = src_header1 if src_header1 else (src_header2 if src_header2 else "")

    all_source_rows: Dict[str, str] = {}
    for rows in (src_rows1, src_rows2):
        for row, value in rows.items():
            parts = value.split("|")
            if len(parts) >= 1:
                sid = parts[0].strip()
                if sid in merged_source_to_entities:
                    all_source_rows[sid] = value

    filtered_source_rows = [source_header] if source_header else []
    filtered_source_rows.extend(list(all_source_rows.values()))

    # 7) reports: keep prompt1 reports
    filtered_reports = sections1.get("reports", "")

    merged_prompt = rebuild_prompt(
        {
            "reports": filtered_reports,
            "entities": filtered_entity_rows if len(filtered_entity_rows) > 1 else [],
            "relationships": filtered_rel_rows if len(filtered_rel_rows) > 1 else [],
            "sources": filtered_source_rows if len(filtered_source_rows) > 1 else [],
        }
    )

    return merged_prompt, merged_entity_scores, merged_source_to_entities


def union_graphrag_results(
    prompt1: str,
    entity_scores1: Dict[str, float],
    source_to_entities1: Dict[str, List[str]],
    prompt2: str,
    entity_scores2: Dict[str, float],
    source_to_entities2: Dict[str, List[str]],
) -> Tuple[str, Dict[str, float], Dict[str, List[str]]]:
    """
    Union two retrieval prompts: dedup entities/relationships/sources by ID, keep all.
    """
    # 1) union entity scores (keep max for dedup)
    all_entity_scores: Dict[str, float] = dict(entity_scores1)
    for eid, s in entity_scores2.items():
        if eid not in all_entity_scores:
            all_entity_scores[eid] = s
        else:
            all_entity_scores[eid] = max(all_entity_scores[eid], s)

    # 2) parse sections
    sections1 = parse_prompt_sections(prompt1)
    sections2 = parse_prompt_sections(prompt2)

    # 3) union entity rows by ID
    header1, entities1 = get_row_by_id(sections1.get("entities", ""))
    header2, entities2 = get_row_by_id(sections2.get("entities", ""))
    entity_header = header1 or header2
    all_entity_rows = dict(entities1)
    for eid, row in entities2.items():
        if eid not in all_entity_rows:
            all_entity_rows[eid] = row

    filtered_entity_rows: List[str] = []
    if entity_header:
        filtered_entity_rows.append(entity_header)
    for eid, row in all_entity_rows.items():
        filtered_entity_rows.append(row)

    # 4) union relationship rows by ID
    rel_header1, rel_rows1 = get_row_by_id(sections1.get("relationships", ""))
    rel_header2, rel_rows2 = get_row_by_id(sections2.get("relationships", ""))
    rel_header = rel_header1 or rel_header2
    all_rel_rows = dict(rel_rows1)
    for rid, row in rel_rows2.items():
        if rid not in all_rel_rows:
            all_rel_rows[rid] = row

    filtered_rel_rows: List[str] = []
    if rel_header:
        filtered_rel_rows.append(rel_header)
    for rid, row in all_rel_rows.items():
        filtered_rel_rows.append(row)

    # 5) union source rows by ID
    src_header1, src_rows1 = get_row_by_id(sections1.get("sources", ""))
    src_header2, src_rows2 = get_row_by_id(sections2.get("sources", ""))
    source_header = src_header1 or src_header2
    all_src_rows = dict(src_rows1)
    for sid, row in src_rows2.items():
        if sid not in all_src_rows:
            all_src_rows[sid] = row

    filtered_src_rows: List[str] = []
    if source_header:
        filtered_src_rows.append(source_header)
    for sid, row in all_src_rows.items():
        filtered_src_rows.append(row)

    # 6) union source_to_entities
    merged_s2e: Dict[str, List[str]] = {}
    for sid, eids in source_to_entities1.items():
        merged_s2e[sid] = list(eids)
    for sid, eids in source_to_entities2.items():
        if sid not in merged_s2e:
            merged_s2e[sid] = list(eids)
        else:
            existing = set(merged_s2e[sid])
            for eid in eids:
                if eid not in existing:
                    merged_s2e[sid].append(eid)

    # 7) reports: keep prompt1's reports
    filtered_reports = sections1.get("reports", "")

    merged_prompt = rebuild_prompt(
        {
            "reports": filtered_reports,
            "entities": filtered_entity_rows if len(filtered_entity_rows) > 1 else [],
            "relationships": filtered_rel_rows if len(filtered_rel_rows) > 1 else [],
            "sources": filtered_src_rows if len(filtered_src_rows) > 1 else [],
        }
    )

    return merged_prompt, all_entity_scores, merged_s2e


def agent_reasoning(
    query_str: str,
    search_engine,
    max_steps: int,
    llm,
    sampling_params,
    top_k_entities: int = 20,
) -> Tuple[str, Dict[str, float], Dict[str, List[str]]]:
    """
    IRCoT-style iterative retrieval + union accumulation each step.
    """
    step = 1
    thoughts: List[str] = []

    _, _, prompt, entity_scores, source_to_entities = search_engine.search(query_str)

    while step <= max_steps:
        message = build_ircot_prompt(query_str, prompt, thoughts)
        responses = llm.generate(message, sampling_params)
        response = responses[0].outputs[0].text
        thoughts.append(response)

        if "So the answer is:" in response:
            break

        step += 1

        _, _, new_prompt, new_scores, new_s2e = search_engine.search(response)
        # Union: concatenate new results, dedup by ID, keep all
        prompt, entity_scores, source_to_entities = union_graphrag_results(
            prompt1=prompt,
            entity_scores1=entity_scores,
            source_to_entities1=source_to_entities,
            prompt2=new_prompt,
            entity_scores2=new_scores,
            source_to_entities2=new_s2e,
        )

    return prompt, entity_scores, source_to_entities


# -----------------------------
# Retrieval wrapper
# -----------------------------
COMMUNITY_REPORT_TABLE = "create_final_community_reports"
ENTITY_TABLE = "create_final_nodes"
ENTITY_EMBEDDING_TABLE = "create_final_entities"
RELATIONSHIP_TABLE = "create_final_relationships"
TEXT_UNIT_TABLE = "create_final_text_units"
COMMUNITY_LEVEL = 2


def retrieve_subgraph(
    subdir: str,
    queries: Dict[str, Dict[str, str]],
    ircot_llm=None,
    sampling_params=None,
    reranker=None,
    args=None,
):
    INPUT_DIR = f"./{args.dataset}/{subdir}/output"
    LANCEDB_URI = f"{INPUT_DIR}/lancedb"

    print("Input dir:", INPUT_DIR)

    entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
    entity_embedding_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_EMBEDDING_TABLE}.parquet")
    entities = read_indexer_entities(entity_df, entity_embedding_df, COMMUNITY_LEVEL)

    description_embedding_store = LanceDBVectorStore(collection_name="default-entity-description")
    description_embedding_store.connect(db_uri=LANCEDB_URI)
    print(f"Entity count: {len(entity_df)}")

    relationship_df = pd.read_parquet(f"{INPUT_DIR}/{RELATIONSHIP_TABLE}.parquet")
    relationships = read_indexer_relationships(relationship_df)
    print(f"Relationship count: {len(relationship_df)}")
    print(relationship_df.head())

    report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
    reports = read_indexer_reports(report_df, entity_df, COMMUNITY_LEVEL)
    print(f"Report records: {len(report_df)}")
    print(report_df.head())

    text_unit_df = pd.read_parquet(f"{INPUT_DIR}/{TEXT_UNIT_TABLE}.parquet")
    text_units = read_indexer_text_units(text_unit_df)
    print(f"Text unit records: {len(text_unit_df)}")
    print(text_unit_df.head())

    # ---- OpenAI config ----
    api_key = ''
    llm_model = "gpt-4o-mini"
    embedding_model = "text-embedding-ada-002"

    llm = ChatOpenAI(
        api_key=api_key,
        model=llm_model,
        api_type=OpenaiApiType.OpenAI,
        max_retries=20,
    )

    token_encoder = tiktoken.get_encoding("cl100k_base")

    text_embedder = OpenAIEmbedding(
        api_key=api_key,
        api_base=None,
        api_type=OpenaiApiType.OpenAI,
        model=embedding_model,
        deployment_name=embedding_model,
        max_retries=20,
    )

    context_builder = LocalSearchMixedContext(
        community_reports=reports,
        text_units=text_units,
        entities=entities,
        relationships=relationships,
        covariates=None,
        entity_text_embeddings=description_embedding_store,
        embedding_vectorstore_key=EntityVectorStoreKey.ID,
        text_embedder=text_embedder,
        token_encoder=token_encoder,
    )

    local_context_params = {
        "text_unit_prop": 0.5,
        "community_prop": 0.1,
        "conversation_history_max_turns": 5,
        "conversation_history_user_turns_only": True,
        "top_k_mapped_entities": 10,
        "top_k_relationships": 10,
        "include_entity_rank": True,
        "include_relationship_weight": True,
        "include_community_rank": False,
        "return_candidate_context": False,
        "embedding_vectorstore_key": EntityVectorStoreKey.ID,
        "max_tokens": 15_000,
    }

    llm_params = {
        "max_tokens": 15_000,
        "temperature": 0.0,
    }

    search_engine = LocalSearch(
        llm=llm,
        context_builder=context_builder,
        token_encoder=token_encoder,
        llm_params=llm_params,
        context_builder_params=local_context_params,
        response_type="multiple paragraphs",
    )

    retrieval_save_list = []

    for qid, d in tqdm(queries.items()):
        query = d["Question"]
        print(query)

        if args.ircot and ircot_llm is not None and sampling_params is not None:
            prompt, entity_scores, source_to_entities = agent_reasoning(
                query_str=query,
                search_engine=search_engine,
                max_steps=args.max_steps,
                llm=ircot_llm,
                sampling_params=sampling_params,
                top_k_entities=args.topk,
            )
        else:
            _, _, prompt, entity_scores, source_to_entities = search_engine.search(query)

        if args.rerank:
            if reranker is None:
                raise ValueError("args.rerank=True but reranker is None")
            top_n = args.rerank_topk * 2
            prompt = rerank_and_rebuild_prompt(
                prompt=prompt,
                entity_scores=entity_scores,
                query=query,
                reranker=reranker,
                top_n=top_n,
                source_to_entities=source_to_entities,
                max_rels_per_entity=5,
                max_sources_per_entity=3,
                source_trunc_chars=220,
            )
        retrieval_save_list.append(
            {
                "query": query,
                "answer": d["Answer"],
                "retrieval_list": prompt,
            }
        )

    return retrieval_save_list


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    args = parse_args()
    dataset = args.dataset

    if dataset in ("NovelQA", "NovelQA_RAG_new"):
        data = json.load(open("GraphRAG/dataset/NovelQA_qa.json"))
    elif dataset == "NQ":
        original_data = json.load(open("GraphRAG/dataset/NQ.json"))
        data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, (q, a) in enumerate(zip(d["questions"], d["answer"])):
                data[i][f"{i}_{qid}"] = {"Question": q, "Answer": a}
    elif dataset == "SQU":
        original_data = json.load(open("GraphRAG/dataset/SQU_query.json"))
        data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query["doc_id"])
                data[i][f"{i}_{qid}"] = {"Question": query["query"], "Answer": query["answer"]}
    elif dataset == "QM":
        original_data = json.load(open("GraphRAG/dataset/QM_query.json"))
        data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query["doc_id"])
                data[i][f"{i}_{qid}"] = {"Question": query["query"], "Answer": query["answer"]}
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # IRCoT vLLM init (optional)
    ircot_llm = None
    sampling_params = None
    if args.ircot:
        print(f"Initializing vLLM for IRCoT with model size {args.model_size}...")
        model_name = f"meta-llama/Llama-3.1-{args.model_size}-Instruct"
        ircot_llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.9,
            enable_prefix_caching=False,
            max_model_len=100000,
        )
        sampling_params = SamplingParams(
            temperature=0.7,
            max_tokens=1000,
            top_p=0.95,
            presence_penalty=1.0,
            frequency_penalty=0.0,
        )
        print("vLLM initialized successfully.")

    # Reranker init (optional)
    reranker = None
    if args.rerank:
        top_n = args.rerank_topk * 2
        reranker = SentenceTransformerRerank(
            model="BAAI/bge-reranker-large",
            top_n=top_n,
        )

    all_retrieval_save_list = []
    for data_dir, queries in data.items():
        retrieval_save_list = retrieve_subgraph(
            subdir=data_dir,
            queries=queries,
            ircot_llm=ircot_llm if args.ircot else None,
            sampling_params=sampling_params if args.ircot else None,
            reranker=reranker if args.rerank else None,
            args=args,
        )
        all_retrieval_save_list.extend(retrieval_save_list)

    method = 'graphrag_local'
    rerank = 'rerank' if args.rerank else 'norank'
    if args.ircot:
        output_file = f'output/ircot/{args.dataset}_{method}_text-embedding-ada-002_{rerank}_withtext_subdocs_retrieval_{args.model_size}_ircot.json'    
    else:
        output_file = f'output/rerank/{args.dataset}_{method}_text-embedding-ada-002_{rerank}_withtext_subdocs_retrieval_top{args.topk}.json'    

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    json.dump(all_retrieval_save_list, open(output_file, "w"))
    print(f"Results saved to {output_file}")
