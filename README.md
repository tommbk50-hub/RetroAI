# RetroAI

RetroAI combines Gemini-first route planning, RDKit chemistry checks, Open Reaction Database precedents, and an optional AiZynthFinder backup.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tommbk50-hub/RetroAI/blob/main/Retrosynthesis_Agent.ipynb)

<img width="1103" height="625" alt="image" src="https://github.com/user-attachments/assets/6529d147-a8db-49fc-9b84-ecef22a24232" />


Run both notebook cells to install the package, download the USPTO models and ZINC stock, and launch the Ketcher workbench. Set `KDD_GEMINI_API_KEY` in Colab Secrets for Gemini features. For headless use, set it as an environment variable instead. `HF_TOKEN` is optional.

## How it works?
Retrosynthesis is planning backward: start with the molecule you want to make and look for simpler starting materials that could lead to it. RetroAI suggests several possible routes so you can compare them.
### Plan a route
1. **Choose a target.** Draw it in the Ketcher sketchpad, or enter a name, database ID, or SMILES (a text representation of a molecule) in the search box and click **Load**. You can also pick a built-in example.
2. **Set constraints and plan.** Choose a dated **Gemini Model** or click **Refresh Models** to query the available text models. Enter any natural-language constraints, then click **Plan Synthesis Route**. Watch the live trace for drafting, RDKit checks and repairs, evidence matching, and scoring. AiZynthFinder is off by default; opt in to MCTS/Retro* alternatives if you have the search assets. The backup does not enforce free-text constraints. Use **Lock Selected** to preserve a fragment or **Register Lab Stock** to count materials on hand.
3. **Inspect and compare.** Each card shows its source, longest linear sequence (LLS), and whether the route is convergent. Open **Synthesis Tree** and select a node to jump to the step and open **Replan Step**. Green indicates validated evidence, amber an analog, and red no admitted precedent. Each step shows ORD and CbyD evidence separately and lists RDKit guardrail warnings under **Why might this fail?**. **Compare Routes** shows the top Gemini and AiZynthFinder alternatives side by side when both are present.
4. **Review quantities and export.** The **Scale-Up Calculator** takes a target product mass in mg or g and displays theoretical charges at 100% yield, not experimentally verified loadings. Use **Export Route** for per-step RXN, full-route RDfile, canonical reaction SMILES, Markdown ELN, or a printable HTML ELN with **Print / Save as PDF**.
### How routes are found and scored
Gemini proposes linear or convergent routes. RDKit checks the step SMILES, heavy-atom balance, fragment lock, and connections between steps; Gemini gets up to two chances to repair rejected proposals. RetroAI flags potential condition conflicts and checks starting materials against registered lab stock, the common-reagent allowlist, and the local ZINC stock when available. These checks do not establish reaction feasibility or replace lab validation.
RetroAI looks for similar experiments in the **Open Reaction Database (ORD)**. It uses evidence such as reported yields and failures, when available, to score the support for each step and flag the least-supported step as the **bottleneck**. The ORD confidence score summarizes that evidence; it is not a probability that the route will work.
ORD and optional **Chemistry by Design (CbyD)** records are standardized and desalted before indexing. Validation uses a local DuckDB funnel: exact product-connectivity hits and DRFP candidates are shortlisted first, then chemically checked with reaction-center SMARTS and functional-group changes before empirical ranking. CbyD candidates are additionally re-ranked by spectator functional groups that survived the precedent reaction. Missing precedents are explicitly marked **Unvalidated** rather than receiving synthetic yield evidence; ELN scaling then requires an explicit scenario yield until empirical data is available.
The overall ranking also considers the search score, the number of steps, starting material availability, and estimated safety. Use **Rank By** to emphasize practical considerations such as stock and safety (**CRO-Practical**), shorter routes (**Discovery (Fast)**), stronger experimental evidence (**Evidence-Backed (ORD)**), or estimated safety and environmental impact (**Green / Safe**). **Re-classify & Re-score (ORD + AI)** refreshes the evidence and scores for existing routes without starting a new search. A high score is not a substitute for lab validation or safety review.
The **Strategy / Complexity-Building** profile adds RDKit SAScore/SPS jumps along the longest linear sequence, highlights strategic key steps, and penalizes reversible protection/deprotection or esterification/hydrolysis loops. Route cards include the resulting sparkline and step-level complexity payload.
Steps that create or invert tetrahedral or alkene stereochemistry are checked for chiral catalysts, ligands, pool-derived materials, or auxiliaries. Uncontrolled stereochemical changes appear in **Why might this fail?** with analogous stereoselective CbyD precedents and curated chiral-pool/Evans/Ellman/Myers options.
### Explore the other tabs
- **Reaction** checks a reaction you draw or enter against similar recorded experiments.
- **Analytical** predicts signals you might see in a mass spectrometry report. With Gemini enabled, it can also help interpret a pasted report.
- **Chemist AI Agent** and **Structure Q&A** use Gemini to discuss your routes, molecules, and supporting evidence. Default route planning also requires a Gemini API key.

## Local development

From the repository root with Python 3.11 or newer:

```sh
python -m pip install -e '.[test]'
python -m pytest
```

Backend imports and offline tests do not require Colab, model data, or API keys. The backend discovers Gemini text models on demand with `fetch_available_gemini_models()` and accepts a discovered ID via `set_active_genai_settings()` or `WorkbenchState.selected_gemini_model`.

Headless searches can opt into AiZynthFinder with `use_aizynth_backup=True`; set `use_gemini_planner=False` as well to use it without Gemini. Use the notebook's separate AiZynthFinder and Reaction-Utils install and run `download_public_data data` from the search directory to enable the backup. The existing `use_gemini` argument controls step enrichment, independently of route planning. Free-text `user_constraints` are sent to Gemini on every turn but are not programmatically verified; backup routes explicitly flag that limitation. `progress_callback(stage, detail)` and the returned `agent_trace` expose planning, repair, and enrichment progress.

### Headless step evidence, replanning, and ELN exports

Each validated step reports `ord_evidence` and `cbyd_evidence` independently. A reaction-center or exact-template match is green; broad family/functional-group or chirality-blind evidence alone is amber; no admitted precedent is red. The route counts validated steps separately per provider, even when both support the same step. The combined confidence score remains available. Provider yields are reported single-step measurements; telescoped and recovered-starting-material yields remain in their individual precedent records, not in the single-step yield summary. An unavailable CbyD index returns empty evidence without affecting ORD.

Use `run_step_replan(route_index, step_index, instruction, state=state)` to replace a step in a saved headless route. `route_index` is zero-based and `step_index` is the step's stored ID; `intermediate_smiles=` can identify a step by its unique first product instead. The replanner keeps that product and unrelated transformations intact and only publishes a replacement after validating, classifying, and rescoring it.

`calculate_step_stoichiometry()` returns theoretical charges at 100% yield, not experimental-scale recommendations. It accepts a gram amount or a string such as `"250 mg"`, and calculates approximate volumes only for recognized neat liquids or explicitly scaled solvents. The headless exporters support RXN, RDfile, canonical reaction SMILES, and printable ELN Markdown/HTML. To add charges to either ELN format, pass `stoichiometry_tables={step_index: rows}`.

The notebook installs Reaction-Utils with the engine using `--no-deps` because its published metadata would otherwise downgrade `urllib3` to a vulnerable 1.x release. RetroAI declares the ONNX engine's required libraries itself. The package also permits protobuf 5.29.6 because published `ord-schema` wheels require protobuf below 6; pinning protobuf to 6.31.1 or newer would make the base install unsatisfiable.

### Optional CbyD precedent index

Notebook Cell 1 downloads the latest schema-compatible, pre-indexed **Chemistry by
Design (CbyD)** DuckDB from the rolling
[`indexes-latest`](https://github.com/tommbk50-hub/RetroAI/releases/tag/indexes-latest)
release. The download is checksum-verified and installed transactionally; existing
`ord_reactions` rows are not replaced. Set `INCLUDE_CBYD=0` before running Cell 1 to
use ORD-only mode explicitly. If the release is offline, missing, or schema-incompatible,
the notebook prints a status and continues in ORD-only mode.

Prebuilt files are generated by `.github/workflows/build-indexes.yml` every week and on
manual dispatch. The workflow uses the latest `chemistry-by-design/cbyd` release, skips
matching schema/release pairs, and publishes `manifest.json` plus one standalone CbyD
DuckDB as GitHub Release assets. Generated databases never enter Git. A manifest carries
the CbyD release, schema version, row count, SHA-256, license, and producer DuckDB
version. RetroAI pins DuckDB to the 1.5 series and validates that series, the schema,
fingerprint width, and a clean read-only open before installation; this avoids relying on
an unchecked DuckDB storage-format upgrade in Colab.

For offline or release-independent development, download a CbyD release and ingest its
route JSON files directly:

```sh
git clone --branch v2026.11 --depth 1 https://github.com/chemistry-by-design/cbyd.git data/cbyd
python -m retroai.cbyd.ingest data/cbyd/data/routes \
  --release v2026.11
```

The optional route-tree file can be generated in CbyD with `python build_route_tree.py`
and supplied with `--route-tree-jsonl data/cbyd/data/route_tree.jsonl` so RetroAI only
indexes reactions reachable in the generated tree. By default, RetroAI writes the
`cbyd_reactions` and `cbyd_metadata` tables beside `ord_reactions` in its local DuckDB
database. CbyD is wholly optional: absent tables degrade to the existing ORD-only flow.
The notebook fast-syncs the release asset before launching; local ingestion remains
available as the documented fallback. The workbench header reports ORD and CbyD counts
independently.
Ingested DOI, citation, mapping-confidence, parsed yield, chemoselectivity, and hazard
metadata remain available to the Chemist AI Agent and Reaction tab.
The Synthesis settings enable a common lab-reagent allowlist by default for reagents that
commercial catalogs often omit (including MeI, halogens, peroxide, thionyl chloride,
water/ammonia, acetic anhydride, mesyl chloride, and trimethylsilyl chloride). It can be
disabled per search without changing registered in-house stock.

Run the offline CbyD ingestion/precedent benchmark smoke suite with:

```sh
python -m pytest -q tests/test_cbyd.py tests/test_cbyd_integration.py
```

Generate CbyD's native AiZynthFinder route trees with the upstream `build_route_tree.py`,
then opt in to the target-recovery, stock-coverage, convergence, and Lock Selected benchmark:

```sh
python -m pytest -m benchmark \
  --cbyd-trees data/cbyd/data/route_tree.jsonl \
  tests/benchmarks/benchmark_cbyd.py
```


## Live Repository Map
<!-- AUTO-MAP:START -->
<!-- AUTO-MAP:END -->

> The generated markers above are reserved. The human-readable map below is derived from
> `retroai/` and should be updated whenever a module, public seam, state contract, or ownership
> boundary changes.

### Runtime map

```text
Retrosynthesis_Agent.ipynb
`- retroai.ui.workbench.launch_workbench()
   |- initialize one WorkbenchState and the ORD validator
   |- register the Colab callbacks used by the embedded HTML/JavaScript UI
   `- discover Gemini text models (dated catalog fallback) and render the workbench

Synthesis callback
`- _Workbench._cb_run_synthesis() with the model, free-text constraints, and optional backup toggle
   `- retroai.engine.pipeline.run_retrosynthesis_pipeline()
      |- engine.gemini_planner: propose, check, and repair structured routes
      |- engine.aizynth: optionally get_finder(), harvest templates, and flatten routes
      |- ord.validator: prefetch/index precedents and validate steps
      |- ai.classifier: classify steps with RDKit, then optional Gemini
      |- ord.validator.score_route(): aggregate route evidence
      `- workbench: stream progress into the Colab iframe and render each route's SVG precursor DAG

Route card actions
|- Replan Step -> engine.pipeline.run_step_replan() -> replace only the selected card
|- Scale-Up Calculator -> core.stoichiometry.calculate_step_stoichiometry()
`- Export Route -> core.exporters -> download, copy, or print in the browser

Manual reaction callback
`- _Workbench._cb_analyze_reaction()
   `- ord prefetch -> ai.classifier.batch_classify_with_gemini()
      `- evidence rendering + RDKit analytical cards

CbyD ingestion (optional/offline)
`- python -m retroai.cbyd.ingest
   |- cbyd.parser: normalize CbyD steps, yields, conditions, and spectator groups
   |- ord.stereo_advisor: stereochemical risk and chiral-pool/auxiliary alternatives
   `- cbyd.ingest: deduplicate into cbyd_reactions and record release/schema metadata

Prebuilt CbyD sync (Colab/default)
`- retroai.ord.index_sync
   |- fetch and validate the rolling release manifest
   |- checksum and atomically cache the standalone DuckDB asset
   `- transactionally replace only cbyd_reactions/cbyd_metadata in the shared DB
```

Dependency direction is intentionally one way:

```text
ui -> engine + ai + ord + core
engine -> ai + ord + core
ai -> ord + core
cbyd -> ord + core
ord -> core
core -> third-party runtime/chemistry libraries
```

Do not invert these layers to make a small UI or engine change convenient. In particular,
chemistry shared by ORD and UI belongs in `core`, evidence admission belongs in `ord`, and
Colab callback behavior belongs in `ui`.

### Package file ownership

| Path | Owns | Main edit locations and seams |
| --- | --- | --- |
| `retroai/__init__.py` | Package bootstrap | Imports `core.config` first so thread limits and the ONNX `InferenceSession` patch are installed before engine imports. Keep this file side-effect-light. |
| `retroai/core/config.py` | Process setup, credentials, and active Gemini settings | `get_secret()`, `set_active_genai_settings()`, `GEMINI_MODEL_CATALOG`, and ONNX memory options. This module is the import-time configuration exception. |
| `retroai/core/state.py` | One workbench session's mutable state | `WorkbenchState`, `active_route_steps()`, search defaults, route results, caches, stock, and canvas state. Pass the instance explicitly; do not replace it with notebook or module globals. |
| `retroai/core/schemas.py` | Shared structured-output schemas and normalization | Pydantic models for route proposals, condition rankings, stoichiometry, step classifications, and strategy summaries; clamps safety/yield at the schema boundary. |
| `retroai/core/chem_utils.py` | Reusable RDKit molecule and reaction analytics | Primary-molecule extraction, descriptors, SVG cards, byproduct guesses, LC-MS ions, workup predictions, lazy SAScore/SPS complexity jumps, and configuration-aware stereochemical comparison. Use here for chemistry logic needed by more than one upper layer. |
| `retroai/core/guardrails.py` | Reaction and graph checks | Concrete SMILES parsing, explicit heavy-atom balance, optional mapping checks, SMARTS compatibility warnings, and the longest linear sequence. |
| `retroai/core/stoichiometry.py` | Theoretical step charges | `calculate_step_stoichiometry()` converts mg/g target mass into molecular weights, equivalents, amounts, masses, and known neat-liquid volumes. |
| `retroai/core/exporters.py` | Headless lab exports | Serializes step RXN, route RDfile, canonical reaction SMILES, and Markdown/printable HTML ELN. No browser or filesystem side effects. |
| `retroai/core/resolver.py` | Chemical identifier resolution | `_resolve_chemical_identifier()` handles direct structures plus explicit network lookups for external identifiers. |
| `retroai/engine/aizynth.py` | AiZynthFinder lifecycle, templates, stock, and cleanup | `get_finder()`, `_harvest_uspto_templates_from_finder()`, `_flatten_reaction_tree()`, `cleanup_aizynth_memory()`, and `register_custom_lab_stock()`. Finder loading remains lazy and requires `data/config.yml`. |
| `retroai/engine/gemini_models.py` | Dynamic model discovery | `fetch_available_gemini_models()` queries the Gemini API only when called and uses the curated catalog offline. |
| `retroai/engine/gemini_planner.py` | Primary planning and branch replanning | `plan_gemini_routes()` and `replan_route_step()` validate structured proposals and repair rejected chemistry or graph links before evidence enrichment. |
| `retroai/engine/stock.py` | Starting-material coverage | Shared lab/common/ZINC stock reporting without loading search models. |
| `retroai/engine/pipeline.py` | Route search, targeted replanning, and route scoring | `run_retrosynthesis_pipeline()` and `run_step_replan()` publish progress events and update `WorkbenchState` with chemistry, stock, and separate ORD/CbyD evidence for scoring. |
| `retroai/ord/fingerprints.py` | Reaction fingerprints and chemical matching | Packed RDKit/DRFP fingerprints, functional-group deltas, medicinal-chemistry family classification, progressive semantic/MCS SMARTS tiers, gate decisions, and compact online-search core extraction. Add chemistry-admission rules here, not in the UI. |
| `retroai/ord/parser.py` | ORD protobuf-to-record normalization | `parse_ord_reaction_protobuf()` desalts and canonicalizes species, classifies spectators, extracts yield/conditions/provenance, normalizes stoichiometry, and precomputes indexed features. Its output is a DuckDB row contract. |
| `retroai/ord/validator.py` | ORD persistence, ingestion, retrieval, and route confidence | `ORDRetrosynthesisValidator`, database migration/backfill, refreshable dual ORD/CbyD in-memory indexes, online/protobuf/Parquet ingestion diagnostics, `validate_step()`, and `score_route()`. Construction may create `data/ord_precedents.duckdb`; imports must not. |
| `retroai/ord/index_sync.py` | Optional prebuilt index distribution | Manifest/schema validation, checksum-verified atomic asset downloads, CbyD table installation, and graceful ORD-only fallback. Importing this module performs no network or filesystem writes. |
| `retroai/cbyd/parser.py` | CbyD normalization and condition parsing | CbyD step validation, canonical/desalted deduplication, structured yield/condition fields, spectator survival tags, and deterministic hazard flags. |
| `retroai/cbyd/ingest.py` | Optional CbyD DuckDB ingestion | CLI/function for route JSON ingestion, mapping-confidence/route-tree filtering, deduplication, `cbyd_reactions`, and release metadata. |
| `retroai/ord/stereo_advisor.py` | Stereochemical controls and CbyD alternatives | Flags uncontrolled creation/inversion, queries annotated stereoselective precedents, and exposes a curated chiral-pool/auxiliary catalog. The previous `retroai/cbyd/advisor.py` path re-exports that API. |
| `.github/workflows/build-indexes.yml` | Rolling prebuilt reaction indexes | Weekly/manual upstream CbyD release detection, pinned-schema ingestion, read-only validation, manifest generation, and `indexes-latest` asset replacement. |
| `retroai/ai/gemini_client.py` | Gemini client/configuration and fallback calls | `get_gemini_client()`, `_build_genai_config()`, and `call_gemini_with_config()`. Keep model selection and retry behavior here. |
| `retroai/ai/classifier.py` | Step-level RDKit/ORD/Gemini enrichment | `rdkit_classify_step()`, `batch_classify_with_gemini()`, `_classify_route_steps()`, concrete family-specific unvalidated baselines, condition ranking, stoichiometry transfer, evidence context, and the per-state enrichment cache. RDKit/ORD baseline must remain usable without Gemini. |
| `retroai/ai/literature.py` | DOI and literature verification | Crossref identity checks and Europe PMC/PubMed candidate discovery. Network access happens only when these functions are called. |
| `retroai/ui/ketcher.py` | Ketcher asset delivery | `_ensure_ketcher_bundle()` downloads/caches the pinned bundle, serves auxiliary assets on loopback, and inlines the main document assets. |
| `retroai/ui/workbench.py` | Self-contained Colab UI and callbacks | `launch_workbench()`, `_Workbench`, dynamic model selection, live progress trace, SVG precursor DAG and step navigation, in-place replanning, route comparison, theoretical scale-up, and lab export controls. Changes to a callback must update both `invokeFunction` and `output.register_callback`. |
| `retroai/{ai,core,engine,ord,ui}/__init__.py` | Package markers | Currently intentionally empty. Do not use them for database, network, model, or Colab initialization. |

### Core data contracts

- Reaction strings use forward synthesis orientation: `reactants>>products`.
  AiZynthFinder supplies retrosynthetic reactions, so `engine/aizynth.py` reverses them before
  they enter ORD and AI classification.
- A route step carries `forward_smiles`, `step_index`, optional `precursor_steps`, and optional
  USPTO metadata (`retro_template`, `classification`, `template_code`,
  `mapped_forward_smiles`). `ai/classifier.py` uses that identity for caching and batches.
- `core/state.py::WorkbenchState.latest_retro_results` is the compact session result. Routes
  contain search/ORD scores, stock leaves, and step dictionaries; step dictionaries contain
  `ord_validation`, structured Gemini/RDKit classification, and planning fields.
- `WorkbenchState.active_route_steps()` is the explicit bridge from UI state to ORD shard
  filtering. Never make `ord` read UI state or notebook globals.
- `parse_ord_reaction_protobuf()` defines the persisted ORD record shape. A new persisted
  field also requires a corresponding DuckDB `ALTER TABLE`/migration, index ingestion, and
  validation or parser coverage.
- `cbyd.ingest` defines the separate `cbyd_reactions` row contract. Keep ingestion offline
  and optional; an absent CbyD table must never block validator construction or ORD search.
  Prebuilt downloads use `ord/index_sync.py` to replace only the CbyD tables; they must not
  replace the shared database file or clobber `ord_reactions`.
- Pydantic models in `core/schemas.py` define Gemini's JSON contract. If a step field is added,
  update the schema first, then classification/rendering consumers. `scenario_step_yield` is
  planning-only and must remain separate from `assumed_step_yield`, which represents empirical
  evidence.
- `_render_routes_html_from_results()` renders SVG and HTML on demand. Store compact JSON-like
  route data in state; do not reintroduce reaction trees, RDKit objects, or large SVG blobs.

### Where to make common changes

| Change | Start here | Follow-through |
| --- | --- | --- |
| Add or change a search constraint, route score, or stock rule | `retroai/engine/pipeline.py` | Mirror UI parameter collection in `_cb_run_synthesis()` and any agent rerun tool; cover pipeline behavior in `tests/test_ord_validator.py`. |
| Change AiZynthFinder loading, template harvesting, or memory cleanup | `retroai/engine/aizynth.py` | Preserve lazy imports and `cleanup_aizynth_memory()` as the single tree-release path. |
| Change ORD matching or false-positive admission | `retroai/ord/fingerprints.py` and `ORDRetrosynthesisValidator._validate_step()` | Add exact, progressive-SMARTS, and reject-counterexample tests in `tests/test_ord_validator.py`. |
| Change ORD protobuf normalization or indexed fields | `retroai/ord/parser.py` | Update validator schema migration/backfill, bulk ingestion, and parser/migration tests together. |
| Change CbyD route normalization or release ingestion | `retroai/cbyd/parser.py` and `retroai/cbyd/ingest.py` | Preserve route-tree flag filtering, canonical deduplication, release metadata, and validator compatibility. |
| Change prebuilt index compatibility or release delivery | `retroai/ord/index_sync.py`, `.github/workflows/build-indexes.yml`, and `pyproject.toml` | Bump `INDEX_SCHEMA_VERSION`, keep producer/consumer DuckDB ranges aligned, preserve atomic CbyD-only installation, and cover manifest/checksum fallback offline. |
| Change complexity key-step or stereochemical advice | `retroai/core/chem_utils.py`, `retroai/engine/pipeline.py`, and `retroai/ord/stereo_advisor.py` | Keep the LLS payload JSON-like, preserve lazy RDKit imports, route stereochemical decisions through the evidence gate, and render risks in the existing failure panel. |
| Add an AI-enriched step field or citation rule | `retroai/core/schemas.py` and `retroai/ai/classifier.py` | Revalidate the returned object, enforce evidence allowlists, then consume it in `retroai/ui/workbench.py`. |
| Add chemistry analytics used across tabs | `retroai/core/chem_utils.py` | Call from AI/UI rather than duplicating RDKit logic; extend `tests/test_chem_utils.py`. |
| Add or rename a frontend action | `retroai/ui/workbench.py` | Keep the JavaScript `invokeFunction(...)` name aligned with the Python callback registration and runtime callback test. |
| Change Ketcher behavior or asset packaging | `retroai/ui/ketcher.py` and the render/bootstrap portion of `retroai/ui/workbench.py` | Keep network/download work inside `_ensure_ketcher_bundle()`, never at module import. |
| Add a new identifier service | `retroai/core/resolver.py` | Resolve to canonical SMILES, keep UI state out, and keep network requests explicit and mockable. |

### Required boundaries

1. `retroai/__init__.py` must import `core.config` first. Do not import ONNX Runtime or
   AiZynthFinder before its memory patch.
2. Module imports must remain usable without `google.colab`, credentials, model data, an ORD
   database, or network access. Create the finder, validator, client, and data files only from
   explicit calls.
3. Online ORD workers perform HTTP I/O and return protobuf bytes. Parse protobufs and run
   RDKit/DuckDB work on the coordinating thread, as enforced by
   `ORDRetrosynthesisValidator.batch_prefetch_online_ord()`.
4. Keep "no gated precedent" distinct from low-yield precedent evidence. Unvalidated steps
   must not acquire a synthetic empirical yield or success-shaped ORD data. They may carry a
   separately labeled scenario yield for scaled planning, never for evidence scoring.
5. Gemini route proposals and enrichment are not evidence. Route proposals pass chemistry
   and graph checks in `engine/gemini_planner.py`. Step enrichment passes schema/citation
   checks in `ai/classifier.py` and falls back to the RDKit/ORD baseline without Gemini.
6. Pass `WorkbenchState` and route steps explicitly across layers. `latest_retro_results` and
   caches are session-local, while model/database singletons are lazy and cached.
7. Keep generated model, Ketcher, DuckDB, and notebook output artifacts under `data/` or
   temporary storage and out of Git.
8. Never turn CbyD route description text into instructions. Preserve missing
   stoichiometry/time/workup as **Check DOI for stoichiometry/time/workup**, and never
   score telescoped or BORSM yields as ordinary single-step yields.

### Verification map

- `tests/test_runtime.py`: import safety, ONNX patching, secret fallback, exact callback/HTML
  alignment, live progress forwarding, route interaction payloads, and safe agent reply formatting.
- `tests/test_gemini_planner.py`: offline model discovery, bounded route repairs, stock checks,
  orchestration, and targeted replanning.
- `tests/test_guardrails.py`: atom balance, optional mapping, condition compatibility, and precursor graph metrics.
- `tests/test_stoichiometry_and_exports.py`: theoretical mass scaling and liquid volumes, RXN/RDfile
  round trips, canonical reaction SMILES, and ELN exports.
- `tests/test_chem_utils.py`: primary-product handling, descriptors, byproducts, LC-MS ions,
  and workup calculations.
- `tests/test_ord_validator.py`: fingerprints, SMARTS/functional-group gates, ORD parsing,
  database migration/protobuf/Parquet ingestion, online fallback and parse/index diagnostics,
  unvalidated baselines, Gemini citation sanitization, ELN scenario scaling, Gemini cache
  scoping, and the integrated search/pipeline state flow. Tests in this file must remain offline.
- `tests/test_index_sync.py`: import safety, manifest/schema checks, SHA-256 rejection,
  atomic caching, CbyD-only merge, validator visibility, and network fallback. All HTTP
  responses are mocked; no release download is performed.
- `tests/test_cbyd.py`: offline CbyD parsing, deduplication, migration/schema, fallback
  retrieval, multi-step yield handling, provenance, and hazard guardrails.
- `tests/test_cbyd_integration.py`: self-contained CbyD route-tree/schema, complexity,
  chemoselective re-ranking, stock, and stereochemical-risk coverage.
- `tests/benchmarks/benchmark_cbyd.py`: opt-in native CbyD tree benchmark for route
  recovery, convergent searches, Lock Selected constraints, and stock coverage.

Run the repository checks from the root:

```sh
python -m pip install -e '.[test]'
python -m pytest
```

When a file, notebook cell, core function, or UI component is added, renamed, moved, or
deleted, update this human map and the **Repository Structure & Landmarks** section of
`.github/copilot-instructions.md` in the same change.
