# Duplicate Listing Finder

**Live Demo:** [https://duplicatefind.streamlit.app/](https://duplicatefind.streamlit.app/)

A production-oriented, interpretable **hybrid entity resolution** pipeline and interactive **Streamlit dashboard** that groups duplicate marketplace listings of the exact same product—despite typos, reordered words, inconsistent formatting, promotional noise, and missing descriptions—while strictly guarding against false merges.

> **No paid APIs or external LLM dependencies.** Runs entirely locally with Python, Pandas, NumPy, Scikit-learn, RapidFuzz, and Streamlit—lightweight enough for Streamlit Community Cloud.

---

## Results Summary (`data/listings.csv`, 500 listings)

| Metric | Value |
| :--- | :---: |
| Total listings processed | **500** (100% assigned to exactly 1 group) |
| Distinct product groups | **168** |
| Multi-listing duplicate groups | **129** (covering 461 listings) |
| Singleton groups | **39** |
| Duplicate listings collapsed | **332** |
| Average heuristic score (multi-listing groups) | **97.48%** *(not accuracy)* |
| Average heuristic score (all groups) | **98.07%** *(not accuracy)* |
| Groups flagged for human review | **6** (color shade aliases: *Mint Green ≈ Green*, *Sky Blue ≈ Light Blue*) |
| Total possible pairs *N(N−1)/2* | 124,750 |
| Candidate pairs evaluated after blocking | **13,801** (**88.94%** reduction) |
| Maximum intra-group price spread | **17.76%** |
| Inhomogeneous attribute checks failed | **0** |

> **Honesty on accuracy metrics:** `listings.csv` does not include ground-truth duplicate labels, so precision, recall, and F1-score are intentionally **not fabricated**. See the [Evaluation Strategy](#evaluation-strategy) section below for the exact protocol and `src/evaluation.py`.

---

## Repository Structure

```text
.
├── app.py                   # Interactive Streamlit dashboard
├── run.py                   # CLI entry point generating groups.csv and audit files
├── groups.csv               # Mandatory output: exactly 500 rows (id, group_id)
├── requirements.txt         # Lightweight dependencies for Streamlit Community Cloud
├── data/
│   └── listings.csv         # Input dataset (500 marketplace listings)
├── output/
│   ├── match_results.csv    # Per-listing attributes, normalized text, confidence, explanations
│   ├── group_summary.csv    # Per-group summary, price spread, review flags, explanations
│   ├── pair_scores.csv      # Pairwise hybrid scores, conflict reasons, alias notes
│   └── run_summary.json     # Summary metrics JSON
├── src/
│   ├── normalizer.py        # Text, unit, typo, brand, category & promo phrase normalization
│   ├── attributes.py        # Structured attribute extraction (model, RAM, storage, color, etc.)
│   ├── blocker.py           # Compatible (category, brand) blocking with missing-brand fallback
│   ├── scorer.py            # Word/Char TF-IDF + RapidFuzz + conflict & confidence scoring
│   ├── clusterer.py         # Constraint-aware complete-linkage agglomerative clustering
│   ├── evaluation.py        # Exact pairwise Precision, Recall, F1 (for labeled benchmarks)
│   └── pipeline.py          # End-to-end pipeline orchestrator & CSV writer
└── tests/
    └── test_pipeline.py     # Unit + integration tests (conflict guards, transitivity, invariants)
```

---

## Setup & Usage

### 1. Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the matching pipeline (generates `groups.csv` + `output/*.csv`)
```bash
python3 run.py
```

Optional CLI flags:
```bash
python3 run.py --input data/listings.csv --groups-output groups.csv --match-threshold 0.72 --review-threshold 0.88
```

### 3. Launch the Streamlit dashboard
Live deployment: [https://duplicatefind.streamlit.app/](https://duplicatefind.streamlit.app/)

Or run locally:
```bash
streamlit run app.py
```

Features included in the dashboard:
- Executive KPI summary cards (total listings, distinct groups, multi-listing groups, singletons, average heuristic score—showing `N/A` if no duplicate groups exist—review queue, blocking reduction).
- Searchable and filterable product groups table (by text/ID/seller, category, brand, group type, heuristic score).
- Side-by-side listing cards with best-price highlighting, normalized text, extracted attributes, seller price comparison chart, and pairwise score breakdown.
- Dedicated **Review Queue** tab surfacing shade-alias merges, wide price spreads, missing attributes, or near-miss singletons. Audit decisions are scoped to `(dataset fingerprint, merge threshold, review threshold)` and clearly distinguish **Marked for Split** from actually splitting a group.
- Dedicated **Conflict & Guard Audit** tab listing the highest-text-similarity pairs explicitly blocked by attribute guards (handles empty and zero-candidate datasets cleanly).
- Dedicated **Why Hybrid Matching?** tab dynamically comparing raw unnormalized TF-IDF cosine similarity against the hybrid pipeline, showing high-TF-IDF conflicts rejected by attribute guards and low-TF-IDF true matches rescued by hybrid + attribute signals.
- Dedicated **Pair Inspector** tab allowing side-by-side inspection of any two listings by ID (with preloaded challenging examples), color-coded attribute comparison (matching/green, conflict/red, missing/amber), TF-IDF & RapidFuzz breakdown, merge/reject decision, and an optional **What-if Mode** to edit either listing dynamically.
- Dedicated **Test New Listing** tab allowing you to enter title, brand, category, specifications, and price to inspect candidate matches, heuristic scores, conflicting attributes, and a Match / Review / New Product outcome without modifying existing groups.
- Dedicated **System Design** tab with the corrected 20M-scale math, interactive comparison calculator, six-point architecture, and proposed (unbenchmarked) target SLAs.
- **CSV Upload & Result Download** in the sidebar (`groups.csv`, `match_results.csv`, `group_summary.csv`, `pair_scores.csv`).

### 4. Run the automated test suite
```bash
pip install pytest
pytest -v
```

### 5. Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (`https://github.com/BhumiShah265/PROJECT`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and select the repository, branch, and main file path `app.py`.
3. Streamlit Community Cloud installs `requirements.txt` automatically (no secrets or API keys required).

---

## Architecture

```mermaid
flowchart LR
    A["Input CSV (listings.csv)"] --> B["1. Normalizer<br/>(Unicode, Promos, Typos, Units)"]
    B --> C["2. Attribute Extractor<br/>(Model, RAM, Storage, Color, Size,<br/>Capacity, Wattage, Condition, Pack)"]
    C --> D["3. Blocker<br/>(Compatible Category + Brand)"]
    D --> E["4. Hybrid Scorer<br/>(Word TF-IDF + Char TF-IDF +<br/>RapidFuzz + Hard Attribute Guards)"]
    E --> F["5. Constraint-Aware Clusterer<br/>(Complete-Linkage + Conflict Checks)"]
    F --> G["groups.csv<br/>(500 rows: id, group_id)"]
    F --> H["output/*.csv<br/>(Confidence, Explanations, Review Flags)"]
    F --> I["Streamlit Dashboard<br/>(Search, Compare, Review, Upload)"]
```

---

## Matching Methodology

### 1. Normalization (`src/normalizer.py`)
- Unicode normalization (NFKC) and stripping of decorative emojis/symbols (e.g., `✅`).
- **Promotional noise removal** (regex patterns): `Original | Sealed Pack`, `100% Genuine`, `Fast Delivery`, `Best Price`, `[Bill + Warranty]`, `(Latest 2026 Model)`, `with 1 Year Warranty`, `asli product, sealed`, etc. Stripped *before* model extraction so `2026` or `1 Year` are never misread as model numbers or pack quantities.
- **Typo & spelling correction**: common marketplace misspellings (`smartphoen → smartphone`, `earbudss → earbuds`, `botle → bottle`, `shoes → shoe`) plus dynamic **brand typo normalization** using RapidFuzz against the catalog's canonical brands (`nexaa → nexa`, `treklinea → trekline`, `auralisa → auralis`, `zentroa → zentro`, etc.).
- **Unit standardization**:
  - Wattage: `750 Watt` / `750 W` → `750w`
  - Battery capacity: `20000 mAh` / `20,000 mAh` → `20000mah`
  - Liquid volume: `1.8 L` / `1.8 Litres` → `1.8l` (internally converted to canonical milliliters, e.g., `1L == 1000ml`)
  - Memory combos: `6GB RAM, 128GB Storage` / `6gb + 128gb` / `6GB/128GB` → `6gb 128gb`
  - Footwear sizes: `Size UK 10` / `UK 10` → `uk10`; wearable dial sizes: `45 mm` → `45mm`
  - Multi-pack tokens: `Combo Set of 2` / `Pack of 2` / `Set of 2` → `packof2`

### 2. Structured Attribute Extraction (`src/attributes.py`)
Extracts `product_type`, `model`, `compatible_with` (for phone cases/accessories), `ram`, `storage`, `color` (with `raw_color` & alias classification), `size`, `capacity`, `condition`, `wattage`, and `pack_qty`.
- **Guards against false extraction**: `"Bedsheet with 2 Pillow Covers"` and `"Mixer Grinder 3 Jars"` do **not** trigger `pack_qty`. `"Original | Sealed Pack"` does **not** trigger `renewed`.
- **Color synonyms**:
  - Exact synonyms (minor `-0.02` confidence note): `Midnight Black / Matte Black → Black`, `Ocean Blue → Blue`, `Rose Gold → Pink Gold`, `Gray → Grey`.
  - Shade synonyms (`-0.07` penalty + automatic review flag): `Mint Green → Green`, `Sky Blue → Light Blue`.
- **Condition synonyms**: `Certified Renewed` and `Refurbished` normalize to `renewed` (logged in `alias_notes`).

### 3. Candidate Blocking (`src/blocker.py`)
- Blocks on `(normalized_category, normalized_brand)`, reducing comparisons from **124,750** to **13,801** (**88.94%** reduction).
- If a listing has a missing brand, it falls back to comparing within its normalized category so incomplete rows can still match.

### 4. Hybrid Scoring & Conflict Guards (`src/scorer.py`)
Combines five interpretable signals on canonicalized text (with brand prepended so brand-omitted seller titles aren't penalized):
- **Word-level TF-IDF cosine** (1–2 n-grams): weight `0.25`
- **Character-level TF-IDF cosine** (`char_wb` 3–5 n-grams, typo-resilient): weight `0.25`
- **RapidFuzz `token_sort_ratio`** (word-order invariant): weight `0.25`
- **RapidFuzz `token_set_ratio`** (extra/subset word resilient): weight `0.15`
- **Structured attribute agreement ratio**: weight `0.10`

**Conflict & unknown-attribute rules:**
- **Hard conflicts (merge blocked, confidence = 0.0):** differing `model`, `compatible_with`, `product_type`, `ram`, `storage`, `color`, `size`, `capacity`, `wattage`, `condition`, or `pack_qty`.
- **Missing attributes are treated as UNKNOWN, never identical:** if one listing specifies an attribute (e.g., `size=41mm`) and the other omits it, it receives **zero** agreement credit and incurs a confidence penalty (`-0.04` to `-0.06`), flagging uncertainty.
- **Price divergence diagnostic:** seller prices naturally vary by ~15–20%; spreads >25% apply a mild confidence penalty and spreads >30% flag the group for review without hard-blocking valid deals.

### 5. Constraint-Aware Clustering (`src/clusterer.py`)
Uses **complete-linkage agglomerative clustering** instead of naive connected components (Union-Find):
- Candidate edges are sorted by descending confidence.
- Clusters `C₁` and `C₂` merge **only** if:
  1. **Zero** pairs `(u ∈ C₁, v ∈ C₂)` contain a hard attribute conflict, **and**
  2. **Every** cross-cluster pair `(u ∈ C₁, v ∈ C₂)` satisfies `confidence ≥ match_threshold`.
- This guarantees **incorrect transitive merges** (e.g., `A(UK 7) ~ B(unknown size) ~ C(UK 8)`) can never happen.

### 6. Interpretability & Review Queue
- Every group receives an average confidence, weakest-link (`min_pair_confidence`), human-readable explanation, and `needs_review` flag triggered by:
  - Minimum pair confidence below `review_threshold` (`0.88`)
  - Shade-alias color merges (`Mint Green ≈ Green`, `Sky Blue ≈ Light Blue`)
  - Any missing/unknown attribute within a merged group
  - Intra-group price spread `> 30%`
  - Transitive conflict guard hits
  - Singleton listings with close non-conflicting near-miss candidates

---

## Assumptions & Limitations

### Assumptions
1. **Marketplace condition & pack conventions:** Standard (new, single-unit) listings typically omit `"New"` and `"Pack of 1"`, whereas renewed/refurbished items and multi-packs explicitly state them. Therefore `renewed` vs unspecified, and `pack_qty ≥ 2` vs unspecified, are treated as hard conflicts—validated by distinct price tiers in the dataset (e.g., `L-003` ₹18,529 vs `L-004` ₹12,929).
2. **Color alias equivalence:** In `data/listings.csv`, `Midnight Black`/`Black`, `Ocean Blue`/`Blue`, `Matte Black`/`Black`, `Rose Gold`/`Pink Gold`, `Sky Blue`/`Light Blue`, and `Mint Green`/`Green` correspond to the same underlying SKU color variants. To remain conservative, shade aliases (`Mint Green ≈ Green`, `Sky Blue ≈ Light Blue`) are automatically flagged in the Review Queue.
3. **Compatible brand/category columns:** Sellers enter reasonably accurate `brand` and `category` fields (with minor typos handled by normalization).

### Limitations
1. **No ground-truth labels:** Precision, recall, and F1 cannot be empirically reported until a human-annotated subset is provided.
2. **No image/GTIN signals:** Real marketplaces should incorporate EAN/UPC/MPN/ISBN identifiers and visual embeddings when available.
3. **Rule-based attribute extraction:** New product verticals (e.g., furniture dimensions, clothing fabric/fit, beauty volume in `g`/`fl oz`) require extending attribute patterns in `src/attributes.py`.
4. **Hard blocking trade-off:** Severe brand misclassifications (e.g., seller lists a `Nexa` phone under `brand="Generic"`) would miss the primary block unless brand is empty or reclassified first.
5. **Memory/speed ceiling of in-memory Python:** The current implementation handles thousands to tens of thousands of listings cleanly in-memory; for 20M listings, use the distributed architecture below.

---

## Evaluation Strategy

Because ground-truth labels are unavailable, **no precision, recall, or F1 scores are fabricated**. Once labels are curated, evaluate using **pairwise classification metrics** (implemented in `src/evaluation.py`):

- **Pairwise Precision:** $\frac{TP}{TP + FP}$ — penalizes false merges (grouping two different products).
- **Pairwise Recall:** $\frac{TP}{TP + FN}$ — penalizes missed duplicates (splitting the same product).
- **Pairwise F1-score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ — balanced harmonic mean (appropriate because false merges and missed duplicates are equally undesirable).

**Recommended annotation & audit plan:**
1. **Stratified sampling** across three buckets:
   - *High-confidence merges* (audit for false merges / silent synonym bugs),
   - *Review-flagged groups & borderline pairs* (`0.60 ≤ score ≤ 0.88`), and
   - *High-similarity blocked pairs* (from the Conflict Audit tab, to verify no overly aggressive rules split valid duplicates).
2. Annotate ~200–300 pairs + 50 complete groups to build a golden benchmark `(id, group_id)`.
3. Run `compute_pairwise_metrics(pred_df, truth_df)` from `src/evaluation.py` and tune `match_threshold` on a validation split via precision-recall curve (maximizing F1).
4. Monitor **shadow/online signals** in production: seller/catalog dispute rates, price-spread anomalies (>30%), and manual review override rates.

---

## Six-Point System Design: Scaling to 20M Listings + 100K New Listings/Day

> **Note on estimates:** All latency, throughput, and routing percentages below are **proposed engineering targets**, *not* benchmarked production measurements. Only the 500-listing local Python results in the summary table above were directly executed in this repository.

1. **Multi-Stage Blocking & ANN Retrieval (avoid naive linear scans over 20M):**  
   Partition the 20M catalog by normalized `(category, brand)` and add a lightweight secondary blocking index (MinHash/LSH on character/word n-grams + inverted index on extracted `model`/MPN tokens). For each of the 100K daily incoming listings, retrieve only the top *K* = 50 nearest candidates via **hybrid BM25 + dense bi-encoder embeddings stored in an ANN vector index (FAISS / HNSW / Qdrant / OpenSearch)**—reducing **`100,000 × 20,000,000 = 2 trillion`** naive daily comparisons down to **`100,000 × 50 = 5 million`** candidate checks per day (**400,000×** reduction; **99.99975%** fewer comparisons).

2. **Incremental Streaming Matching Pipeline (Kafka + Stateless Workers):**  
   Instead of re-clustering all 20M listings daily, process the 100K new/updated listings as events on a **Kafka** topic consumed by horizontally scaled stateless workers (normalize → extract attributes → retrieve top-*K* candidates → score → check cluster constraints). **Proposed targets (not benchmarked):** ~1.2 listings/sec average daily throughput (~10–25 listings/sec peak burst headroom) and median match latency under ~100–300 ms per listing, while reserving periodic batch sweeps only for catalog schema updates or model retraining.

3. **Canonical Product Graph & Incremental Constraint-Aware Clustering:**  
   Store resolved product entities in a **canonical SKU catalog** (PostgreSQL / CockroachDB + Redis cache for hot attribute signatures) with **representative centroids/attribute profiles** per group. An incoming listing compares against candidate group profiles *and* checks group-level must-not-link attribute constraints (condition, pack size, RAM/storage, wattage, size) before joining—preserving complete-linkage guarantees without re-evaluating every historical pair. Handle retroactive splits/merges with an immutable event log and group-redirect mapping (`old_group_id → new_group_id`).

4. **Two-Stage Tiered Scoring & Selective ML Escalation:**  
   Use fast deterministic rules + sparse TF-IDF/attribute matching (Stage 1) to auto-resolve the majority of obvious matches and obvious hard conflicts cheaply (proposed target: ~85–90% resolved in Stage 1, not benchmarked). Route only ambiguous borderline candidates (proposed target: ~10–15%) to a **lightweight gradient-boosted pairwise classifier (LightGBM/XGBoost)** trained on labeled pairs (incorporating text similarities, attribute flags, price quantiles, seller reliability, and image embedding cosine similarity). Keep a small fraction (proposed target: <1–2%) of lowest-score decisions for human-in-the-loop review.

5. **Distributed Storage, Sharding & Batch Re-indexing:**  
   Store raw listings, extracted attributes, and historical pair decisions in partitioned **columnar storage (Parquet/Iceberg on S3/GCS)** for cheap Spark/Ray batch backfills, threshold recalibration, and full-catalog deduplication sweeps. Shard the serving ANN index and entity database by `category` (and hot sub-brands) so writes and reads stay isolated and scale linearly.

6. **Observability, Human-in-the-Loop Feedback & Drift Guardrails:**  
   Track real-time SLAs (ingestion throughput, candidate-recall rate, auto-merge ratio, conflict block counts, intra-group price-spread alerts, and manual override/merge-undo rates). Feed every human review decision and customer/seller "wrong product grouped" report directly back into the labeled evaluation set for **weekly regression testing** (pairwise P/R/F1 on a golden holdout set) and **canary threshold rollouts** before updating production traffic.
