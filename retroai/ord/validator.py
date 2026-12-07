"""Index ORD precedents in DuckDB and validate route steps."""

import base64
import functools
import json
import logging
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.utils import disable_progress_bars
from ord_schema import datasets as ord_datasets
from ord_schema.proto import reaction_pb2 as ord_reaction_pb2
from rdkit import Chem, DataStructs
from requests.adapters import HTTPAdapter

from retroai.core.chem_utils import _extract_primary_smiles
from retroai.core.config import get_secret

from .fingerprints import (
    _compile_rxn_smarts_queries,
    _match_ord_gate,
    _parse_reaction_mols,
    _rdkit_extract_reacting_cores,
    build_progressive_reaction_smarts,
    compute_drfp_bytes,
    compute_folded_rxn_fp,
    compute_rdkit_internal_delta_fg,
    compute_rxn_center_diff_fp,
    compute_spectator_functional_groups,
    matches_reaction_smarts_mols,
    tanimoto_packed_fp_batch,
)
from .index_sync import INDEX_SCHEMA_VERSION
from .parser import _humanize_condition_list, parse_ord_reaction_protobuf


ORD_DB_PATH = os.environ.get("RETROAI_ORD_DB_PATH", "data/ord_precedents.duckdb")
ORD_ONLINE_API_BASE = "https://open-reaction-database.org/api"


# Persistent pooled HTTP session for multi-threaded online ORD API requests
_ORD_HTTP_SESSION = requests.Session()
_ord_adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=1)
_ORD_HTTP_SESSION.mount("https://", _ord_adapter)
_ORD_HTTP_SESSION.mount("http://", _ord_adapter)
_ORD_HTTP_SESSION.headers.update({
    "User-Agent": "ChemForge-Colab-ParallelValidator/2.5",
    "Accept": "application/json",
})


def _ord_gate_specs(forward_smiles_list, route_steps):
    if route_steps is None:
        route_steps = [{"forward_smiles": smi} for smi in forward_smiles_list or [] if smi]
    return dict.fromkeys((step["forward_smiles"].strip(), step.get("retro_template") or "", step.get("mapped_forward_smiles") or "")
                         for step in route_steps if ">>" in step.get("forward_smiles", ""))


def _counter_from_json(value) -> Counter:
    try:
        items = json.loads(value) if isinstance(value, str) else value
        return Counter(items) if isinstance(items, (list, tuple)) else Counter()
    except (TypeError, ValueError, json.JSONDecodeError):
        return Counter()


def _delta_cache_key(delta) -> tuple:
    return tuple(tuple(sorted(Counter(groups).items())) for groups in delta[:2])


def _json_value(value, fallback):
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
        return parsed if isinstance(parsed, type(fallback)) else fallback
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


def _submit_and_poll_ord_session(
    params: List[tuple],
    timeout_sec: float = 3.2,
    poll_interval: float = 0.25,
) -> List[bytes]:
    """
    Query the current synchronous ORD viewer API, with legacy submit/poll fallback.
    """
    deadline = time.time() + timeout_sec
    try:
        components = [
            (value.rsplit(";", 2)[0], side)
            for key, value in params
            if key == "component" and ";" in value
            for side in [value.rsplit(";", 2)[1]]
            if side in {"input", "output"}
        ]
        threshold = float(next(
            (value for key, value in params if key == "similarity"), 0.4
        ))
        limit = int(next((value for key, value in params if key == "limit"), 20))
        clauses = [
            {
                "op": "exists",
                "path": "outcomes.products" if side == "output" else "inputs.components",
                "where": {
                    "op": "similarity",
                    "path": "smiles",
                    "smiles": smiles,
                    "threshold": threshold,
                },
            }
            for smiles, side in components
            if smiles
        ]
        if clauses:
            where = clauses[0] if len(clauses) == 1 else {
                "op": "and",
                "clauses": clauses,
            }
            search_resp = _ORD_HTTP_SESSION.post(
                f"{ORD_ONLINE_API_BASE}/search",
                json={"query": {"where": where, "limit": max(1, min(limit, 100))}},
                timeout=min(6.0, max(1.0, timeout_sec)),
            )
            if search_resp.status_code == 200:
                result = search_resp.json()
                reaction_ids = result.get("reaction_ids") or [] if isinstance(result, dict) else []
                if not reaction_ids:
                    return []
                fetch_resp = _ORD_HTTP_SESSION.get(
                    f"{ORD_ONLINE_API_BASE}/reactions",
                    params=[("id", reaction_id) for reaction_id in reaction_ids[:limit]],
                    timeout=min(6.0, max(1.0, timeout_sec)),
                )
                if fetch_resp.status_code != 200:
                    raise RuntimeError(
                        f"ORD reaction fetch returned HTTP {fetch_resp.status_code}"
                    )
                records = fetch_resp.json()
                if not isinstance(records, list):
                    raise RuntimeError("ORD reaction fetch result was not a list")
                out = []
                for record in records:
                    encoded = record.get("binpb") if isinstance(record, dict) else None
                    if not encoded:
                        continue
                    try:
                        out.append(base64.b64decode(encoded, validate=True))
                    except Exception:
                        logging.warning("Dropping malformed binpb from current ORD reaction API")
                return out
            if search_resp.status_code not in (404, 405):
                raise RuntimeError(f"ORD search returned HTTP {search_resp.status_code}")

        # Legacy installations used asynchronous /submit_query and /fetch_query_result.
        sub_resp = _ORD_HTTP_SESSION.get(
            f"{ORD_ONLINE_API_BASE}/submit_query",
            params=params,
            timeout=1.8,
        )
        if sub_resp.status_code != 200:
            raise RuntimeError(f"ORD query submission returned HTTP {sub_resp.status_code}")
        try:
            payload = sub_resp.json()
            task_id = (
                payload.get("task_id") or payload.get("id")
                if isinstance(payload, dict)
                else str(payload)
            )
        except Exception:
            task_id = sub_resp.text.strip().strip('"')
        if not task_id:
            raise RuntimeError("ORD query submission returned no task identifier")

        while time.time() < deadline:
            remaining = max(0.4, deadline - time.time())
            poll_resp = _ORD_HTTP_SESSION.get(
                f"{ORD_ONLINE_API_BASE}/fetch_query_result",
                params={"task_id": task_id},
                timeout=min(1.5, remaining),
            )
            if poll_resp.status_code == 200:
                items = poll_resp.json()
                if isinstance(items, dict):
                    items = (
                        items.get("results")
                        or items.get("reactions")
                        or items.get("items")
                        or items.get("records")
                        or []
                    )
                if not isinstance(items, list):
                    raise RuntimeError("ORD query result was not a list")
                out_protos = []
                for item in items:
                    b64_proto = None
                    if isinstance(item, dict):
                        b64_proto = next((
                            item[key] for key in ("proto", "protobuf", "reaction", "serialized")
                            if item.get(key)
                        ), None)
                    elif isinstance(item, str):
                        b64_proto = item
                    if b64_proto:
                        try:
                            out_protos.append(base64.b64decode(b64_proto, validate=True))
                        except Exception:
                            try:
                                out_protos.append(base64.b64decode(str(b64_proto).encode()))
                            except Exception as exc:
                                logging.warning("Dropping malformed base64 ORD result: %s", type(exc).__name__)
                return out_protos
            elif poll_resp.status_code in (202, 404):
                time.sleep(poll_interval)
            else:
                raise RuntimeError(f"ORD query polling returned HTTP {poll_resp.status_code}")
    except requests.RequestException as exc:
        raise RuntimeError(f"ORD query request failed: {exc}") from exc
    raise TimeoutError("ORD query timed out before returning a completed result")


def _fetch_step_ord_records_worker(
    forward_smiles: str,
    limit: int = 20,
    similarity_threshold: float = 0.40,
    per_step_timeout: float = 6.0,
    core_product: str = "",
    core_reactant: str = "",
) -> List[bytes]:
    """
    Worker function executed inside ThreadPoolExecutor.
    Performs pure HTTP network I/O ONLY and returns raw protobuf bytes
    (avoids multi-threaded C++ Protobuf/RDKit segfaults).
    """
    s = (forward_smiles or "").strip()
    if ">>" not in s:
        return []

    react_s, prod_s = [p.strip() for p in s.split(">>", 1)]
    r_list = [x.strip() for x in react_s.split(".") if x.strip()]
    p_smi = _extract_primary_smiles(prod_s)
    if not r_list or not p_smi:
        return []
    core_reactant = core_reactant or max(r_list, key=len)
    core_product = core_product or p_smi

    t0 = time.time()
    output_core = core_product or p_smi
    tier1_params = [
        ("component", f"{output_core};output;similarity"),
        ("similarity", str(similarity_threshold)),
        ("use_stereochemistry", "false"),
        ("limit", str(limit)),
    ]
    if core_reactant or r_list:
        tier1_params.append(("component", f"{core_reactant or r_list[0]};input;similarity"))

    raw_protos = _submit_and_poll_ord_session(
        tier1_params,
        timeout_sec=per_step_timeout,
        poll_interval=0.25,
    )

    elapsed = time.time() - t0
    if not raw_protos and core_product and elapsed < (per_step_timeout - 1.0):
        fallback_threshold = max(0.30, similarity_threshold - 0.10)
        tier2_params = [
            ("component", f"{core_product or output_core};output;similarity"),
            ("similarity", f"{fallback_threshold:.2f}"),
            ("use_stereochemistry", "false"),
            ("limit", str(limit)),
        ]
        raw_protos = _submit_and_poll_ord_session(
            tier2_params,
            timeout_sec=max(1.0, per_step_timeout - elapsed),
            poll_interval=0.25,
        )

    return raw_protos


def _parse_parquet_ord_row(row: dict, admit=None) -> Optional[dict]:
    for key in ("binpb", "proto", "protobuf", "reaction_binpb", "reaction_proto", "serialized", "reaction"):
        payload = row.get(key)
        if isinstance(payload, str) and payload:
            try:
                payload = base64.b64decode(payload, validate=True)
            except Exception:
                payload = None
        if isinstance(payload, (bytes, bytearray, memoryview)):
            try:
                reaction = ord_reaction_pb2.Reaction()
                reaction.ParseFromString(bytes(payload))
                return parse_ord_reaction_protobuf(reaction, admit=admit)
            except Exception:
                return None
    raw_rxn = str(
        row.get("rxn_smiles")
        or row.get("reaction_smiles")
        or row.get("reaction")
        or ""
    ).strip()
    if raw_rxn.count(">") >= 1 and ">>" not in raw_rxn:
        parts = raw_rxn.split(">")
        raw_rxn = f"{parts[0]}>>{parts[-1]}"
    reactants, products = _parse_reaction_mols(raw_rxn)
    if not reactants or not products or (admit is not None and not admit(raw_rxn)):
        return None
    reaction_id = str(row.get("reaction_id") or row.get("ord_id") or "").strip()
    if not reaction_id:
        return None
    product = products[0]
    product_inchikey = Chem.MolToInchiKey(product)
    fp_bytes = compute_folded_rxn_fp(raw_rxn)
    if fp_bytes is None:
        return None
    diff_fp = compute_rxn_center_diff_fp(raw_rxn)
    consumed, formed, _ = compute_rdkit_internal_delta_fg(raw_rxn)
    def optional_float(key):
        try:
            value = float(row.get(key))
        except (TypeError, ValueError, OverflowError):
            return None
        return value if np.isfinite(value) else None

    yield_pct = optional_float("yield_pct")
    condition = lambda key, fallback: str(row.get(key) or fallback)
    stoichiometry = _json_value(row.get("condition_stoichiometry"), [])
    return {
        "ord_id": reaction_id,
        "rxn_smiles": raw_rxn,
        "prod_inchikey": product_inchikey,
        "prod_connectivity": product_inchikey.split("-")[0],
        "yield_pct": yield_pct,
        "catalysts": condition("catalysts", "None"),
        "reagents": condition("reagents", "None"),
        "solvents": condition("solvents", "Unspecified"),
        "temp_c": optional_float("temp_c"),
        "atmosphere": condition("atmosphere", "UNSPECIFIED"),
        "undesired_byproducts": condition("undesired_byproducts", "None"),
        "reference": condition("reference", f"ORD ({reaction_id})"),
        "fp_bytes": fp_bytes,
        "drfp_bytes": compute_drfp_bytes(raw_rxn),
        "diff_fp_bytes": diff_fp.ToBinary() if diff_fp is not None else None,
        "consumed_fgs": json.dumps(sorted(consumed.elements())),
        "formed_fgs": json.dumps(sorted(formed.elements())),
        "procedure_details": condition("procedure_details", ""),
        "doi": condition("doi", ""),
        "patent_id": condition("patent_id", ""),
        "condition_stoichiometry": json.dumps(stoichiometry),
        "duration_h": optional_float("duration_h"),
    }


def _iter_hf_ord_parquet(path: str, limit: int):
    with duckdb.connect() as con:
        description = con.execute(
            "SELECT * FROM read_parquet(?) LIMIT ?",
            [str(path), int(limit)],
        )
        columns = [column[0] for column in description.description]
        for values in description.fetchall():
            yield dict(zip(columns, values))


class ORDRetrosynthesisValidator:
    """
    Validates proposed retrosynthesis steps against local ORD shards and live online ORD queries:
      1. Exact connectivity/DRFP retrieval, then SMARTS/ΔFG chemical admission and ranking
      2. Empirical Feasibility & 'Negative Data' Filtering (Yield stats, HTE <15% failure rate, ORD side-products)
      3. Forward Condition Grounding (Consensus catalyst, reagent, solvent, temperature, atmosphere, DOI)
      4. Route-Level Composite Scoring (ORD Empirical Confidence Score)
    """

    def __init__(self, db_path: str = ORD_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._scanned_shards_by_gate = {}
        self._loaded_shards = set()
        self._online_queried_steps = set()
        self.cache_identity = uuid4().hex
        self.index_revision = 0
        self._validate_cached = functools.lru_cache(maxsize=256)(self._validate_step)
        self._init_db_and_seed()
        self._refresh_index()

    def _init_db_and_seed(self):
        con = duckdb.connect(self.db_path)
        con.execute("""
            CREATE TABLE IF NOT EXISTS ord_reactions (
                ord_id VARCHAR PRIMARY KEY,
                rxn_smiles VARCHAR,
                prod_inchikey VARCHAR,
                prod_connectivity VARCHAR,
                yield_pct DOUBLE,
                catalysts VARCHAR,
                reagents VARCHAR,
                solvents VARCHAR,
                temp_c DOUBLE,
                atmosphere VARCHAR,
                undesired_byproducts VARCHAR,
                reference VARCHAR,
                fp_bytes BLOB
            )
        """)
        for column in ("procedure_details", "doi", "patent_id", "condition_stoichiometry"):
            con.execute(f"ALTER TABLE ord_reactions ADD COLUMN IF NOT EXISTS {column} VARCHAR DEFAULT ''")
        con.execute("ALTER TABLE ord_reactions ADD COLUMN IF NOT EXISTS duration_h DOUBLE")
        con.execute("ALTER TABLE ord_reactions ADD COLUMN IF NOT EXISTS drfp_bytes BLOB")
        con.execute("ALTER TABLE ord_reactions ADD COLUMN IF NOT EXISTS diff_fp_bytes BLOB")
        con.execute("ALTER TABLE ord_reactions ADD COLUMN IF NOT EXISTS consumed_fgs VARCHAR DEFAULT '[]'")
        con.execute("ALTER TABLE ord_reactions ADD COLUMN IF NOT EXISTS formed_fgs VARCHAR DEFAULT '[]'")
        con.execute("CREATE INDEX IF NOT EXISTS idx_ord_conn ON ord_reactions (prod_connectivity)")
        # Purge any legacy hardcoded seed records so only real ORD reactions exist in DuckDB
        con.execute("""
            DELETE FROM ord_reactions WHERE ord_id IN (
                'ord-9f4b21a08c114e2a91b2', 'ord-7e3c90b12a444d8f82a1', 'ord-2a1d88f09c314b1e77c9',
                'ord-6b8e11c45d904a3f90d4', 'ord-c491e02b8a114f3d92e5', 'ord-4c2f77e19b024c5d81e3',
                'ord-8d5a33f90e124f6b71c8', 'ord-5a9c12d84f014e7a63b2', 'ord-1b7e44a20c884d9c55f1',
                'ord-3f6d99c11a234b4e88a7', 'ord-0e8b55d31c774a2f66d0'
            )
        """)
        self._backfill_missing_features(con)
        con.close()

    def _backfill_missing_features(self, con):
        """Populate DRFP and functional-group features for legacy rows in bounded batches."""
        last_ord_id = ""
        while True:
            rows = con.execute(
                """
                SELECT ord_id, rxn_smiles
                FROM ord_reactions
                WHERE ord_id > ? AND (
                    drfp_bytes IS NULL OR diff_fp_bytes IS NULL
                    OR consumed_fgs IS NULL OR formed_fgs IS NULL
                )
                ORDER BY ord_id
                LIMIT 256
                """,
                [last_ord_id],
            ).fetchall()
            if not rows:
                return
            for ord_id, rxn_smiles in rows:
                diff_fp = compute_rxn_center_diff_fp(rxn_smiles or "")
                consumed, formed, _ = compute_rdkit_internal_delta_fg(rxn_smiles or "")
                consumed_fgs = sorted(consumed.elements()) if hasattr(consumed, "elements") else sorted(consumed)
                formed_fgs = sorted(formed.elements()) if hasattr(formed, "elements") else sorted(formed)
                con.execute(
                    """
                    UPDATE ord_reactions
                    SET drfp_bytes = ?, diff_fp_bytes = ?, consumed_fgs = ?, formed_fgs = ?
                    WHERE ord_id = ?
                    """,
                    [compute_drfp_bytes(rxn_smiles or ""),
                     diff_fp.ToBinary() if diff_fp is not None else None,
                     json.dumps(consumed_fgs), json.dumps(formed_fgs), ord_id],
                )
            last_ord_id = rows[-1][0]

    def _refresh_index(self):
        with duckdb.connect(self.db_path, read_only=True) as con:
            self._index_size = con.execute("SELECT count(*) FROM ord_reactions").fetchone()[0]
            rows = con.execute(
                "SELECT ord_id, drfp_bytes FROM ord_reactions WHERE drfp_bytes IS NOT NULL ORDER BY ord_id"
            ).fetchall()
            has_cbyd = con.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = 'cbyd_reactions'"
            ).fetchone()[0] > 0
            has_cbyd_metadata = con.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = 'cbyd_metadata'"
            ).fetchone()[0] > 0
            cbyd_schema_version = ""
            if has_cbyd_metadata:
                cbyd_schema_version = con.execute(
                    "SELECT value FROM cbyd_metadata WHERE key = 'index_schema_version'"
                ).fetchone()
                cbyd_schema_version = (
                    cbyd_schema_version[0] if cbyd_schema_version else ""
                )
            self._cbyd_available = has_cbyd and cbyd_schema_version == str(INDEX_SCHEMA_VERSION)
            if self._cbyd_available:
                self._cbyd_index_size = con.execute("SELECT count(*) FROM cbyd_reactions").fetchone()[0]
                cbyd_rows = con.execute(
                    "SELECT reaction_id, drfp_bytes FROM cbyd_reactions "
                    "WHERE drfp_bytes IS NOT NULL ORDER BY reaction_id"
                ).fetchall()
            else:
                self._cbyd_index_size = 0
                cbyd_rows = []
        indexed = [
            (ord_id, np.frombuffer(bytes(fingerprint), dtype=np.uint8).copy())
            for ord_id, fingerprint in rows
            if fingerprint and len(fingerprint) == 256
        ]
        self._drfp_ord_ids = np.asarray([ord_id for ord_id, _ in indexed], dtype=object)
        self._drfp_matrix = (
            np.stack([fingerprint for _, fingerprint in indexed]).astype(np.uint8, copy=False)
            if indexed
            else np.empty((0, 256), dtype=np.uint8)
        )
        cbyd_indexed = [
            (reaction_id, np.frombuffer(bytes(fingerprint), dtype=np.uint8).copy())
            for reaction_id, fingerprint in cbyd_rows
            if fingerprint and len(fingerprint) == 256
        ]
        self._drfp_cbyd_ids = np.asarray([reaction_id for reaction_id, _ in cbyd_indexed], dtype=object)
        self._drfp_cbyd_matrix = (
            np.stack([fingerprint for _, fingerprint in cbyd_indexed]).astype(np.uint8, copy=False)
            if cbyd_indexed
            else np.empty((0, 256), dtype=np.uint8)
        )
        self.index_revision += 1
        self._validate_cached.cache_clear()
        self._index_db_token = self._database_token()

    def get_index_size(self) -> int:
        self._ensure_index_current()
        return self._index_size

    def get_cbyd_index_size(self) -> int:
        self._ensure_index_current()
        return self._cbyd_index_size

    def _database_token(self) -> tuple:
        values = []
        for path in (self.db_path, f"{self.db_path}.wal"):
            try:
                stat = os.stat(path)
                values.append((stat.st_size, stat.st_mtime_ns))
            except OSError:
                values.append((0, 0))
        return tuple(values)

    def _ensure_index_current(self) -> None:
        if self._database_token() != getattr(self, "_index_db_token", ()):
            self.refresh_index()

    def refresh_index(self) -> None:
        """Rebuild ORD/CbyD in-memory indexes after any shared DuckDB writer."""
        self._refresh_index()

    def _query_cbyd_precedents(
        self,
        s,
        prod_conn,
        tiers,
        delta,
        query_drfp,
        query_bits,
        *,
        top_k=50,
        stereoselective_only=False,
    ) -> tuple[list, int]:
        """Retrieve and chemically gate CbyD candidates, then rerank by spectator overlap."""
        if not self._cbyd_index_size:
            return [], 0
        candidate_ids, similarities = set(), {}
        with duckdb.connect(self.db_path, read_only=True) as con:
            annotated_ids = set()
            if stereoselective_only:
                annotated_ids = {
                    row[0]
                    for row in con.execute(
                        "SELECT reaction_id FROM cbyd_reactions "
                        "WHERE coalesce(dr, '') <> '' OR coalesce(ee, '') <> '' "
                        "OR coalesce(er, '') <> ''"
                    ).fetchall()
                }
            exact_ids = set()
            if prod_conn:
                exact_ids = {
                    row[0] for row in con.execute(
                        "SELECT reaction_id FROM cbyd_reactions WHERE prod_connectivity = ?",
                        [prod_conn],
                    ).fetchall()
                }
                if stereoselective_only:
                    exact_ids &= annotated_ids
                candidate_ids.update(exact_ids)
            if self._cbyd_index_size <= 300:
                candidate_ids.update(row[0] for row in con.execute(
                    "SELECT reaction_id FROM cbyd_reactions"
                ).fetchall() if not stereoselective_only or row[0] in annotated_ids)
            elif query_drfp and self._drfp_cbyd_matrix.size:
                scores = tanimoto_packed_fp_batch(query_drfp, self._drfp_cbyd_matrix)
                eligible = np.flatnonzero(scores >= 0.10)
                if stereoselective_only:
                    eligible = np.asarray([
                        idx for idx in eligible
                        if str(self._drfp_cbyd_ids[idx]) in annotated_ids
                    ], dtype=int)
                ranked = sorted(eligible, key=lambda idx: (-float(scores[idx]), str(self._drfp_cbyd_ids[idx])))[:200]
                for idx in ranked:
                    reaction_id = str(self._drfp_cbyd_ids[idx])
                    candidate_ids.add(reaction_id)
                    similarities[reaction_id] = float(scores[idx])
            if not candidate_ids:
                return [], 0
            placeholders = ",".join("?" for _ in candidate_ids)
            cursor = con.execute(
                f"SELECT * FROM cbyd_reactions WHERE reaction_id IN ({placeholders})",
                sorted(candidate_ids),
            )
            columns = [col[0] for col in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]

        query_spectators = compute_spectator_functional_groups(s)
        query_tags = set(query_spectators["survived"])
        admitted = []
        for rec in rows:
            if stereoselective_only and not any(
                str(rec.get(field) or "").strip() for field in ("dr", "ee", "er")
            ):
                continue
            rxn = rec.get("canonical_reaction") or rec.get("rxn_smiles") or ""
            gate = _match_ord_gate(
                *_parse_reaction_mols(rxn),
                (_counter_from_json(rec.get("consumed_fgs")), _counter_from_json(rec.get("formed_fgs")), Counter()),
                tiers,
                delta,
            )
            if not gate:
                continue
            label, base = gate
            bits = int.from_bytes(rec.get("fp_bytes") or compute_folded_rxn_fp(rxn) or b"", "big")
            union = (query_bits | bits).bit_count()
            structural = (query_bits & bits).bit_count() / union if union else 0.0
            drfp = similarities.get(rec["reaction_id"])
            if drfp is None and query_drfp and rec.get("drfp_bytes"):
                drfp = float(tanimoto_packed_fp_batch(
                    query_drfp,
                    np.frombuffer(bytes(rec["drfp_bytes"]), dtype=np.uint8).reshape(1, -1),
                )[0])
            drfp = drfp or 0.0
            candidate_tags = set(_json_value(rec.get("survived_fgs"), {}))
            overlap = len(query_tags & candidate_tags) / len(query_tags) if query_tags else 0.0
            spectator_complete = not query_tags or query_tags <= candidate_tags
            transformation_similarity = 0.45 * base + 0.55 * (0.50 * structural + 0.50 * drfp)
            rec.update({
                "ord_id": rec["reaction_id"],
                "precedent_id": rec["reaction_id"],
                "provider": "CbyD",
                "provenance": "CbyD (Peer-Reviewed)",
                "similarity": 0.85 * transformation_similarity + 0.15 * overlap,
                "transformation_similarity": transformation_similarity,
                "spectator_overlap": round(overlap, 3),
                "spectator_complete": spectator_complete,
                "missing_spectator_groups": sorted(query_tags - candidate_tags),
                "tolerated_functional_groups": sorted(candidate_tags),
                "matched_smarts_label": label,
                "reagents": rec.get("general_reagents") or "None",
            })
            admitted.append(rec)
        admitted.sort(
            key=lambda r: (
                -int(r["spectator_complete"]),
                -r["spectator_overlap"],
                -r["similarity"],
                r["reaction_id"],
            )
        )
        return admitted[:top_k], len(exact_ids & {r["reaction_id"] for r in admitted})

    def find_stereoselective_cbyd_precedents(
        self,
        forward_smiles: str,
        *,
        top_k: int = 5,
        mapped_reaction_smiles: str = "",
    ) -> list[dict]:
        """Return chemically admitted CbyD analogs with dr/ee/er annotations."""
        if not self._cbyd_index_size:
            return []
        s = (forward_smiles or "").strip()
        reactants, products = _parse_reaction_mols(s)
        if not reactants or not products:
            return []
        delta = compute_rdkit_internal_delta_fg(s)
        tiers = build_progressive_reaction_smarts(
            s, "", mapped_reaction_smiles or ""
        ) if products else []
        product = Chem.MolFromSmiles(_extract_primary_smiles(s))
        prod_conn = Chem.MolToInchiKey(product).split("-")[0] if product else ""
        query_drfp = compute_drfp_bytes(s)
        query_bits = int.from_bytes(compute_folded_rxn_fp(s) or b"", "big")
        records, _ = self._query_cbyd_precedents(
            s,
            prod_conn,
            tiers,
            delta,
            query_drfp,
            query_bits,
            top_k=max(50, int(top_k)),
            stereoselective_only=True,
        )
        return [
            {
                "reaction_id": record["reaction_id"],
                "similarity": round(float(record["similarity"]), 3),
                "canonical_reaction": record.get("canonical_reaction", ""),
                "catalysts": record.get("catalysts", ""),
                "ligands": record.get("ligands", ""),
                "solvents": record.get("solvents", ""),
                "temperature": record.get("temperature", ""),
                "yield_raw": record.get("yield_raw", ""),
                "dr": record.get("dr", ""),
                "ee": record.get("ee", ""),
                "er": record.get("er", ""),
                "doi": record.get("doi", ""),
                "citation": record.get("citation", ""),
                "missing_spectator_groups": record.get("missing_spectator_groups", []),
                "tolerated_functional_groups": record.get("tolerated_functional_groups", []),
            }
            for record in records[: max(0, int(top_k))]
        ]

    def batch_prefetch_online_ord(
        self,
        forward_smiles_list: List[str],
        max_workers: int = 4,
        limit_per_step: int = 20,
        wall_timeout_sec: float = 15.0,
        *, route_steps=None,
    ) -> dict:
        """
        Parallelizes online ORD lookups across all unique reaction steps in a retrosynthesis run:
          1. Filters out steps that already have strong local DuckDB precedents (sim >= 0.55)
          2. Fires concurrent HTTP queries via ThreadPoolExecutor (up to 16 threads)
          3. Commits all newly discovered Reaction records in one DuckDB transaction
        """
        self._ensure_index_current()
        specs = _ord_gate_specs(forward_smiles_list, route_steps)
        if not specs:
            return {
                "queried_steps": 0,
                "added_records": 0,
                "online_added": 0,
                "parse_drops": 0,
                "api_failures": 0,
                "elapsed_sec": 0.0,
                "indexed_count": self.get_index_size(),
                "cbyd_indexed_count": self.get_cbyd_index_size(),
            }

        t_start = time.time()
        steps_to_fetch = set()
        for smi, template, mapped in specs:
            if smi in self._online_queried_steps:
                continue
            local_check = self._validate_cached(smi, 1, template, mapped)
            if local_check.get("max_rxn_similarity", 0.0) < 0.55 and local_check.get("exact_product_hits", 0) == 0:
                steps_to_fetch.add(smi)

        if not steps_to_fetch:
            hf_added = self._auto_sync_hf_ord_if_sparse(forward_smiles_list, route_steps)
            return {
                "queried_steps": 0,
                "added_records": hf_added,
                "online_added": 0,
                "parse_drops": 0,
                "api_failures": 0,
                "elapsed_sec": round(time.time() - t_start, 3),
                "indexed_count": self.get_index_size(),
                "cbyd_indexed_count": self.get_cbyd_index_size(),
            }

        raw_proto_batches = []
        api_failures = 0
        n_workers = min(max_workers, len(steps_to_fetch))
        per_step_budget = min(6.0, max(2.0, wall_timeout_sec - 0.5))
        cores = {smi: _rdkit_extract_reacting_cores(smi) for smi in steps_to_fetch}

        executor = ThreadPoolExecutor(max_workers=n_workers)
        future_to_smi = {
            executor.submit(
                _fetch_step_ord_records_worker,
                smi,
                limit_per_step,
                0.40,
                per_step_budget,
                cores[smi]["core_product_scaffold"],
                cores[smi]["core_reactant"],
            ): smi
            for smi in steps_to_fetch
        }

        try:
            for fut in as_completed(future_to_smi, timeout=wall_timeout_sec):
                try:
                    pb_list = fut.result(timeout=0.05)
                    if pb_list:
                        raw_proto_batches.extend(pb_list)
                    self._online_queried_steps.add(future_to_smi[fut])
                except Exception as exc:
                    api_failures += 1
                    logging.warning("Online ORD lookup for %r failed: %s", future_to_smi[fut], exc)
                    continue
        except Exception as exc:
            api_failures += 1
            logging.warning("Online ORD batch did not complete before timeout: %s", exc)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        # Parse Protobufs and run RDKit on the main thread ONLY (thread-safe)
        all_new_records = {}
        parse_drops = 0
        for pb_bytes in raw_proto_batches:
            try:
                rxn_pb = ord_reaction_pb2.Reaction()
                rxn_pb.ParseFromString(pb_bytes)
                rec = parse_ord_reaction_protobuf(rxn_pb)
                if rec and rec.get("ord_id") and rec["ord_id"] not in all_new_records:
                    all_new_records[rec["ord_id"]] = rec
                elif not rec:
                    parse_drops += 1
            except Exception as exc:
                parse_drops += 1
                logging.warning(
                    "Dropping ORD protobuf after coordinator-thread parse failure: %s",
                    type(exc).__name__,
                )
                continue

        online_added = 0
        if all_new_records:
            with duckdb.connect(self.db_path) as con:
                identifiers = list(all_new_records)
                placeholders = ",".join("?" for _ in identifiers)
                existing = {
                    row[0] for row in con.execute(
                        f"SELECT ord_id FROM ord_reactions WHERE ord_id IN ({placeholders})",
                        identifiers,
                    ).fetchall()
                }
                df_bulk = pd.DataFrame(list(all_new_records.values()))
                con.execute("INSERT OR REPLACE INTO ord_reactions BY NAME SELECT * FROM df_bulk")
            online_added = len(set(identifiers) - existing)
            self._refresh_index()

        # Auto-index real ORD reactions from Hugging Face when the local DuckDB index is empty/sparse
        hf_added = self._auto_sync_hf_ord_if_sparse(forward_smiles_list, route_steps)
        if parse_drops or api_failures:
            logging.warning(
                "ORD prefetch diagnostics: %d API failures, %d parse drops, %d inserted online records",
                api_failures, parse_drops, online_added,
            )

        return {
            "queried_steps": len(steps_to_fetch),
            "added_records": online_added + hf_added,
            "online_added": online_added,
            "parse_drops": parse_drops,
            "api_failures": api_failures,
            "elapsed_sec": round(time.time() - t_start, 2),
            "indexed_count": self.get_index_size(),
            "cbyd_indexed_count": self.get_cbyd_index_size(),
        }

    def _auto_sync_hf_ord_if_sparse(self, forward_smiles_list: List[str], route_steps=None) -> int:
        """Stream bounded shards when one or more active queries lack any gated analogs."""
        specs = _ord_gate_specs(forward_smiles_list, route_steps)
        if all(self._validate_cached(smi, 1, template, mapped)["smarts_matched_count"] for smi, template, mapped in specs):
            return 0
        try:
            hf_sync = self.sync_huggingface_parquet_shards(
                max_shards=3,
                max_reactions_per_shard=4000,
                forward_smiles_list=forward_smiles_list,
                route_steps=route_steps,
            )
        except Exception:
            return 0
        return int(hf_sync.get("added", 0) or 0)

    def sync_huggingface_parquet_shards(self, max_shards: int = 3, max_reactions_per_shard: int = 5000,
                                        custom_smarts_list: Optional[List[str]] = None,
                                        forward_smiles_list: Optional[List[str]] = None, *, route_steps=None) -> dict:
        """Index bounded ORD protobuf shards, filtering to the active steps when available."""
        self._ensure_index_current()
        gates = [(build_progressive_reaction_smarts(smi, template, mapped), compute_rdkit_internal_delta_fg(smi))
                 for smi, template, mapped in _ord_gate_specs(forward_smiles_list, route_steps) if _parse_reaction_mols(smi)[0]]
        custom_smarts = tuple(sorted(set(custom_smarts_list or [])))
        custom_queries = [q for sm in custom_smarts if (q := _compile_rxn_smarts_queries(sm))]
        # A filtered scan only covers its own gate. A different target may need the same shard.
        gate_key = (frozenset((tuple(t['smarts'] for t in tiers), _delta_cache_key(delta)) for tiers, delta in gates),
                    custom_smarts, max_reactions_per_shard)
        if gate_key not in self._scanned_shards_by_gate and len(self._scanned_shards_by_gate) >= 32:
            del self._scanned_shards_by_gate[next(iter(self._scanned_shards_by_gate))]
        scanned = self._scanned_shards_by_gate.setdefault(gate_key, set())

        def admit(smi):
            reactants, products = _parse_reaction_mols(smi)
            if not gates and not custom_queries:
                return bool(reactants)  # Manual sync before a route exists; validation will still gate these rows.
            delta = compute_rdkit_internal_delta_fg(smi)
            return any(_match_ord_gate(reactants, products, delta, tiers, query_delta) for tiers, query_delta in gates) or any(
                matches_reaction_smarts_mols(reactants, products, q) for q in custom_queries
            )

        repo_id = "open-reaction-database/ord-data"
        token = get_secret("HF_TOKEN")
        disable_progress_bars()
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        try:
            all_files = list_repo_files(repo_id=repo_id, repo_type="dataset", token=token)
            parquet_files = [f for f in all_files if f.endswith(".parquet")]
            protobuf_files = [f for f in all_files if f.endswith((".pb.gz", ".pb"))]
            # Prioritize diverse benchmark datasets (including ord_dataset-00005539a1e04c809a9a78647bea649c) first
            supported = protobuf_files + parquet_files
            priority = [f for f in supported if "00005539a1e04c809a9a78647bea649c" in f]
            others = [f for f in supported if f not in priority]
            ordered_files = priority + others
            target_shards = [f for f in ordered_files if f not in scanned][:max(1, int(max_shards))]
        except Exception as e:
            return {"error": f"Hugging Face Hub query failed: {e}", "indexed_count": self.get_index_size()}

        con = duckdb.connect(self.db_path)
        added_total = 0
        parse_drops = 0
        for shard in target_shards:
            try:
                local_path = hf_hub_download(repo_id=repo_id, filename=shard, repo_type="dataset", token=token)
                records = {}
                if shard.endswith(".parquet"):
                    rxn_iter = _iter_hf_ord_parquet(local_path, max_reactions_per_shard)
                else:
                    dataset = ord_datasets.load_dataset(local_path)
                    rxn_iter = getattr(dataset, "reactions", None)
                    if rxn_iter is None and hasattr(dataset, "iter_reactions"):
                        rxn_iter = (r for _, r in dataset.iter_reactions())
                for idx, rxn in enumerate(rxn_iter or []):
                    if idx >= max_reactions_per_shard:
                        break
                    try:
                        parsed = (
                            _parse_parquet_ord_row(rxn, admit=admit)
                            if shard.endswith(".parquet")
                            else parse_ord_reaction_protobuf(rxn, admit=admit)
                        )
                    except Exception as exc:
                        parse_drops += 1
                        logging.warning(
                            "Dropping one ORD shard row from %s after %s",
                            shard,
                            type(exc).__name__,
                        )
                        continue
                    if parsed:
                        records[parsed["ord_id"]] = parsed
                if records:
                    df_new = pd.DataFrame(list(records.values()))
                    con.execute("INSERT OR REPLACE INTO ord_reactions BY NAME SELECT * FROM df_new")
                    added_total += len(records)
                scanned.add(shard)
                self._loaded_shards.add(shard)
            except Exception as exc:
                logging.warning("Skipping ORD shard %s: %s", shard, exc)
                continue
        con.close()
        if added_total:
            self._refresh_index()
        return {
            "added": added_total,
            "indexed_count": self.get_index_size(),
            "shards_loaded": len(self._loaded_shards),
            "parse_drops": parse_drops,
        }

    def validate_step(self, forward_smiles: str, top_k: int = 3, *, template_info=None) -> dict:
        """Report provider-specific evidence and the backward-compatible combined score."""
        if top_k < 0:
            raise ValueError("top_k must be nonnegative.")
        self._ensure_index_current()
        s = (forward_smiles or "").strip()
        info = template_info or {}
        return self._validate_cached(s, top_k, info.get("retro_template", ""), info.get("mapped_forward_smiles", ""))

    def _validate_step(self, s, top_k, template, mapped):
        """Run exact, DRFP, chemical-gate, and empirical-ranking validation stages."""
        _, products = _parse_reaction_mols(s)
        primary_product = Chem.MolFromSmiles(_extract_primary_smiles(s))
        prod_conn = Chem.MolToInchiKey(primary_product).split("-")[0] if primary_product else ""
        tiers = build_progressive_reaction_smarts(s, template, mapped) if products else []
        delta = compute_rdkit_internal_delta_fg(s)
        functional_group_audit = compute_spectator_functional_groups(s)
        matched_smarts_label, exact_hits = "No verified match (Unvalidated)", 0
        ord_records, cbyd_records = [], []
        if tiers or delta[0] or delta[1]:
            query_drfp = compute_drfp_bytes(s)
            q_bits = int.from_bytes(compute_folded_rxn_fp(s) or b"", "big")
            q_diff = None
            exact_ord_ids, candidate_ord_ids = set(), set()
            drfp_similarity_by_id = {}

            with duckdb.connect(self.db_path, read_only=True) as con:
                if prod_conn:
                    exact_ord_ids = {
                        row[0]
                        for row in con.execute(
                            "SELECT ord_id FROM ord_reactions WHERE prod_connectivity = ?",
                            [prod_conn],
                        ).fetchall()
                    }
                candidate_ord_ids.update(exact_ord_ids)

                if self._index_size <= 300:
                    candidate_ord_ids.update(
                        row[0] for row in con.execute("SELECT ord_id FROM ord_reactions").fetchall()
                    )
                elif query_drfp and self._drfp_matrix.size:
                    similarities = tanimoto_packed_fp_batch(query_drfp, self._drfp_matrix)
                    eligible = np.flatnonzero(similarities >= 0.15)
                    ranked = sorted(
                        eligible,
                        key=lambda idx: (-float(similarities[idx]), str(self._drfp_ord_ids[idx])),
                    )[:200]
                    for idx in ranked:
                        ord_id = str(self._drfp_ord_ids[idx])
                        candidate_ord_ids.add(ord_id)
                        drfp_similarity_by_id[ord_id] = float(similarities[idx])

                if candidate_ord_ids:
                    placeholders = ",".join("?" for _ in candidate_ord_ids)
                    cursor = con.execute(
                        f"SELECT * FROM ord_reactions WHERE ord_id IN ({placeholders})",
                        sorted(candidate_ord_ids),
                    )
                    columns = [col[0] for col in cursor.description]
                    candidate_rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
                else:
                    candidate_rows = []

            for rec in candidate_rows:
                rxn = rec["rxn_smiles"] or ""
                candidate_delta = (
                    _counter_from_json(rec.get("consumed_fgs")),
                    _counter_from_json(rec.get("formed_fgs")),
                    Counter(),
                )
                gate = _match_ord_gate(
                    *_parse_reaction_mols(rxn), candidate_delta, tiers, delta
                )
                if not gate:
                    continue
                label, base = gate
                exact_hits += rec["ord_id"] in exact_ord_ids

                c_bits = int.from_bytes(rec["fp_bytes"] or compute_folded_rxn_fp(rxn) or b"", "big")
                union = (q_bits | c_bits).bit_count()
                struct_sim = (q_bits & c_bits).bit_count() / union if union else 0.0

                drfp_sim = drfp_similarity_by_id.get(rec["ord_id"])
                if drfp_sim is None and query_drfp and rec.get("drfp_bytes"):
                    drfp_sim = float(tanimoto_packed_fp_batch(
                        query_drfp, np.frombuffer(bytes(rec["drfp_bytes"]), dtype=np.uint8).reshape(1, -1)
                    )[0])
                if drfp_sim is None:
                    if q_diff is None:
                        q_diff = compute_rxn_center_diff_fp(s)
                    c_diff = None
                    if q_diff is not None and rec.get("diff_fp_bytes"):
                        try:
                            c_diff = DataStructs.UIntSparseIntVect(bytes(rec["diff_fp_bytes"]))
                        except (TypeError, ValueError, RuntimeError):
                            pass
                    if q_diff is not None and c_diff is None:
                        c_diff = compute_rxn_center_diff_fp(rxn)
                    drfp_sim = (
                        float(DataStructs.TanimotoSimilarity(q_diff, c_diff))
                        if c_diff is not None else 0.0
                    )

                rec["similarity"] = (
                    0.45 * base + 0.55 * (0.50 * struct_sim + 0.50 * drfp_sim)
                )
                rec["matched_smarts_label"] = label
                rec.pop("fp_bytes", None)
                rec.pop("drfp_bytes", None)
                rec.pop("diff_fp_bytes", None)
                rec["provider"] = "ORD"
                rec["provenance"] = "ORD"
                rec["precedent_id"] = rec["ord_id"]
                ord_records.append(rec)

            if self._cbyd_index_size:
                cbyd_records, cbyd_exact_hits = self._query_cbyd_precedents(
                    s, prod_conn, tiers, delta, query_drfp, q_bits, top_k=None
                )
                exact_hits += cbyd_exact_hits

        def precedent_rank(x):
            return (
                -min(
                    1.0,
                    x["similarity"]
                    + (
                        0.025 * int(bool(x.get("spectator_complete")))
                        + 0.05 * float(x.get("spectator_overlap") or 0.0)
                    )
                    if x.get("provider") == "CbyD"
                    else x["similarity"],
                ),
                -(x["yield_pct"] if x["yield_pct"] is not None else -1.0),
                x["ord_id"],
            )

        ord_records.sort(key=precedent_rank)
        # Keep the legacy combined ranking and scoring window for existing consumers.
        analog_records = sorted(ord_records + cbyd_records[:50], key=precedent_rank)
        if analog_records:
            matched_smarts_label = analog_records[0]["matched_smarts_label"]

        def single_step_yields(records):
            return [
                float(r["yield_pct"]) for r in records
                if r.get("yield_pct") is not None and np.isfinite(r["yield_pct"])
                and int(r.get("step_count") or 1) == 1 and not r.get("is_borsm")
            ]

        reported_yields = single_step_yields(analog_records)
        top_k_yields = reported_yields[:max(3, top_k)]

        mean_yield = round(float(np.mean(top_k_yields)), 1) if top_k_yields else None
        median_yield = round(float(np.median(reported_yields)), 1) if reported_yields else None
        hte_fail_rate = (
            round(sum(1 for y in reported_yields if y < 15.0) / len(reported_yields) * 100.0, 1)
            if reported_yields else 0.0
        )

        ord_byproducts = []
        for r in analog_records[:5]:
            byp = (r.get("undesired_byproducts") or "").strip()
            if byp and byp != "None" and byp not in ord_byproducts:
                ord_byproducts.append(f"{byp} [{r['ord_id']}]")

        neg_data_warn = "None"
        if hte_fail_rate >= 30.0:
            neg_data_warn = (
                f"Evidence Negative-Data Alert: {hte_fail_rate:.0f}% of close analogs reported <15% yield "
                f"(median yield {median_yield or 0:.0f}%). Inspect catalyst/base pairing carefully."
            )
        elif mean_yield is not None and mean_yield < 45.0:
            neg_data_warn = f"Low Empirical Evidence Yield: Top analogs average {mean_yield:.1f}% yield."

        grounded_source = analog_records[0] if analog_records else None
        visible_records = {
            id(rec): rec
            for rec in analog_records[:max(1, top_k)] + ord_records[:top_k] + cbyd_records[:top_k]
        }
        for rec in visible_records.values():
            for key in ("catalysts", "reagents", "solvents"):
                rec[key] = _humanize_condition_list(rec[key])
        grounded_conditions = ""
        grounded_ref = ""
        if grounded_source:
            parts_cond = []
            if grounded_source.get("catalysts") and grounded_source["catalysts"] != "None":
                parts_cond.append(f"Cat: {grounded_source['catalysts']}")
            if grounded_source.get("reagents") and grounded_source["reagents"] != "None":
                parts_cond.append(f"Reag: {grounded_source['reagents']}")
            if grounded_source.get("solvents") and grounded_source["solvents"] != "Unspecified":
                parts_cond.append(f"Solv: {grounded_source['solvents']}")
            if grounded_source.get("temp_c") is not None and not np.isnan(grounded_source["temp_c"]):
                parts_cond.append(f"{grounded_source['temp_c']:.0f} °C")
            if grounded_source.get("atmosphere") and grounded_source["atmosphere"] not in ("UNSPECIFIED", "None"):
                parts_cond.append(f"{grounded_source['atmosphere']}")
            grounded_conditions = ", ".join(parts_cond)
            reference = grounded_source.get("reference") or grounded_source.get("citation") or grounded_source["provenance"]
            grounded_ref = (
                f"{grounded_source['ord_id']} ({grounded_source.get('yield_pct', 'N/A')}% yield, "
                f"{grounded_source.get('provenance', 'ORD')}: {reference})"
            )

        max_sim = float(analog_records[0]["similarity"]) if analog_records else 0.0
        if analog_records:
            norm_yield = (mean_yield / 100.0) if mean_yield is not None else 0.60
            fail_penalty_factor = 1.0 - 0.35 * ((hte_fail_rate / 100.0) if hte_fail_rate else 0.0)
            raw_step_conf = (0.60 * max_sim + 0.40 * norm_yield) * fail_penalty_factor
            step_ord_confidence = round(float(min(0.99, max(0.21, raw_step_conf))), 3)
        else:
            step_ord_confidence = 0.20

        def precedent(r):
            return {
                "ord_id": r["ord_id"],
                "precedent_id": r.get("precedent_id", r["ord_id"]),
                "provider": r.get("provider", "ORD"),
                "provenance": r.get("provenance", "ORD"),
                "rxn_smiles": r.get("rxn_smiles", ""),
                "similarity": round(r["similarity"], 3),
                "transformation_similarity": round(r.get("transformation_similarity", r["similarity"]), 3),
                "spectator_overlap": r.get("spectator_overlap", 0.0),
                "matched_smarts_label": r["matched_smarts_label"],
                "yield_pct": None if (r.get("yield_pct") is None or not np.isfinite(r["yield_pct"])) else round(float(r["yield_pct"]), 1),
                "catalysts": r.get("catalysts", "None"),
                "reagents": r.get("reagents", "None"),
                "solvents": r.get("solvents", "Unspecified"),
                "ligands": r.get("ligands", ""),
                "modifiers": r.get("modifiers", ""),
                "temperature": r.get("temperature", ""),
                "yield_raw": r.get("yield_raw", ""),
                "step_count": int(r.get("step_count") or 1),
                "is_borsm": bool(r.get("is_borsm") or False),
                "dr": r.get("dr", ""),
                "ee": r.get("ee", ""),
                "er": r.get("er", ""),
                "tolerated_functional_groups": r.get("tolerated_functional_groups", []),
                "hazard_flags": _json_value(r.get("hazard_flags"), []),
                "safer_alternatives": _json_value(r.get("safer_alternatives"), []),
                "temp_c": None if (r.get("temp_c") is None or np.isnan(r["temp_c"])) else round(float(r["temp_c"]), 1),
                "atmosphere": r.get("atmosphere", "UNSPECIFIED"),
                "reference": r.get("reference") or r.get("citation") or "ORD",
                "citation": r.get("citation", ""),
                "mapping_confidence": r.get("mapping_confidence"),
                "procedure_details": r.get("procedure_details", ""),
                "doi": r.get("doi") or (
                    r.get("reference", "")[5:]
                    if (r.get("reference") or "").startswith("DOI: ")
                    else ""
                ),
                "patent_id": r.get("patent_id") or (
                    r.get("reference", "")[8:]
                    if (r.get("reference") or "").startswith("Patent: ")
                    else ""
                ),
                "reagent_stoichiometry": _json_value(r.get("condition_stoichiometry"), []),
                "duration_h": r.get("duration_h"),
            }

        def evidence(records, *, available):
            # Broad family/Delta-FG matches and chirality-blind matches are analog evidence only.
            strong_match = any(
                label.startswith("Tier ") and " semantic SMARTS" not in label and not label.endswith(" (achiral)")
                for r in records if (label := r["matched_smarts_label"])
            )
            hits = [precedent(r) for r in records[:top_k]]
            citations = []
            for hit in hits:
                ref = (f"DOI: {hit['doi']}" if hit["doi"] else hit["citation"] or hit["reference"])
                if ref and ref not in ("ORD", "None", "Unspecified"):
                    citations.append(ref)
            return {
                "available": available,
                "match_count": len(records),
                "top_precedents": hits,
                "reported_yields": single_step_yields(records),
                "citations": list(dict.fromkeys(citations)),
                "tier": "validated" if strong_match else "analog" if records else "unvalidated",
            }

        ord_evidence = evidence(ord_records, available=True)
        cbyd_evidence = evidence(cbyd_records, available=self._cbyd_available)
        tiers_found = {ord_evidence["tier"], cbyd_evidence["tier"]}
        return {
            "ord_evidence": ord_evidence,
            "cbyd_evidence": cbyd_evidence,
            "validation_color": "green" if "validated" in tiers_found else "amber" if "analog" in tiers_found else "red",
            "is_validated": bool(analog_records),
            "exact_product_hits": exact_hits,
            "smarts_matched_count": len(analog_records),
            "cbyd_matched_count": min(len(cbyd_records), 50),
            "matched_smarts_label": matched_smarts_label,
            "rdkit_delta_fg_signature": dict(zip(
                ("consumed_fgs", "formed_fgs", "reactant_fgs"),
                (sorted(Counter(groups).elements()) for groups in delta),
            )),
            "functional_group_audit": {
                "reactant_groups": sorted(functional_group_audit["reactant"]),
                "product_groups": sorted(functional_group_audit["product"]),
                "survived_non_reacting_groups": sorted(functional_group_audit["survived"]),
            },
            "max_rxn_similarity": round(max_sim, 3),
            "mean_analog_yield_pct": mean_yield,
            "median_analog_yield_pct": median_yield,
            "hte_failure_rate_pct": hte_fail_rate,
            "negative_data_warning": neg_data_warn,
            "ord_recorded_byproducts": ord_byproducts,
            "grounded_conditions_consensus": grounded_conditions,
            "grounded_reference_summary": grounded_ref,
            "step_ord_confidence": step_ord_confidence,
            "top_precedents": [precedent(r) for r in analog_records[:top_k]],
        }

    def score_route(self, forward_smiles_steps: List[str], *, step_reports=None) -> dict:
        """
        Report per-provider validation counts and combined empirical confidence:
          S_ORD_route = prod_{i=1}^N max(0.05, S_step(i))
          plus geometric step mean and bottleneck step identification.
        """
        if step_reports is not None:
            step_reports = list(step_reports)
            if len(step_reports) != len(forward_smiles_steps):
                raise ValueError("Provide one step validation report per reaction.")
        if not forward_smiles_steps:
            return {
                "ord_empirical_confidence": 0.0,
                "ord_geometric_confidence": 0.0,
                "ord_confidence_100": 0,
                "bottleneck_step_index": 1,
                "ord_mean_yield_pct": None,
                "ord_max_hte_fail_pct": 0.0,
                "ord_validated_steps": 0,
                "cbyd_validated_steps": 0,
                "step_validations": [],
            }
        if step_reports is None:
            step_reports = [self.validate_step(smi) for smi in forward_smiles_steps]
        confs = [max(0.05, float(r["step_ord_confidence"])) for r in step_reports]

        prod_score = float(np.prod(confs))
        geom_score = float(np.exp(np.mean(np.log(confs))))

        yields = [r["mean_analog_yield_pct"] for r in step_reports if r.get("mean_analog_yield_pct") is not None]
        fails = [r.get("hte_failure_rate_pct", 0.0) for r in step_reports]
        bottleneck_idx = int(np.argmin(confs)) + 1

        return {
            "ord_empirical_confidence": round(prod_score, 4),
            "ord_geometric_confidence": round(geom_score, 4),
            "ord_confidence_100": int(round(geom_score * 100)),
            "bottleneck_step_index": bottleneck_idx,
            "ord_mean_yield_pct": round(float(np.mean(yields)), 1) if yields else None,
            "ord_max_hte_fail_pct": round(float(max(fails)) if fails else 0.0, 1),
            "ord_validated_steps": sum(r.get("ord_evidence", {}).get("tier") == "validated" for r in step_reports),
            "cbyd_validated_steps": sum(r.get("cbyd_evidence", {}).get("tier") == "validated" for r in step_reports),
            "step_validations": step_reports,
        }


@functools.lru_cache(maxsize=1)
def get_ord_validator() -> ORDRetrosynthesisValidator:
    """Create the default ORD index on first use, not at import time."""
    return ORDRetrosynthesisValidator(ORD_DB_PATH)
