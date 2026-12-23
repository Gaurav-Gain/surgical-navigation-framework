# Clinical Knowledge Graph (KG) Documentation — T13 (V8 `R1–R6` & Alternate `R1–R5`)

## i. Schema of the Clinical Knowledge Graph

The Clinical KG (`IJCAI 2027/neurosym/clinical_kg.json` + `framework/components/clinical_kg/clinical_kg_v2.py`) is a typed, directed, acyclic property graph $G = (V, E, \mathcal{R}, \mathcal{M})$ with four top-level schema sections:

1. **Typed Node Set $V$ (`nodes`)**:
   - **Tool Nodes (`type = "tool"`, 7 canonical entities):** `L-Hook`, `Bipolar`, `Clipper`, `Scissors`, `Grasper`, `Irrigator`, `Specimen Bag`.
     - Properties: `hazard` $\in \{\text{THERMAL\_CAUTERY}, \text{SHARP\_CUT\_CLIP}, \text{MECHANICAL}, \text{SUCTION\_IRRIGATE}, \text{RETRIEVAL}\}$, `safe_dist_cm` $\in [2.0, 4.0]$, `cvs_required_organs` (list of canonical organ IDs).
   - **Organ / Tissue Nodes (`type = "organ"`, 11 canonical entities):** mapped to the **7-role clinical taxonomy**:
     | Clinical Role | Canonical Organs | Weight $w$ | FoV Protection Policy |
     | :--- | :--- | :---: | :--- |
     | `Target_Structure` | `Gallbladder` | `1.00` | Hard conformal FoV protection (`R1`), never border-dropped |
     | `Anatomical_Landmark` | `Liver` | `0.90` | Hard conformal FoV protection (`R1`); oversized border hysteresis (`2/6 px`) |
     | `Conditional_Target` | `Cystic Duct`, `Cystic Artery` | `1.00` | Hard protection (`R1`); thermal alert (`R4`), clip/cut advisory if occluded |
     | `Organ_at_Risk` | `Gastrointestinal Tract`, `Hepatic Vein` | `0.95` | Hard protection (`R1`), never border-dropped; `R3`/`R5` proximity alerts |
     | `Field_Hazard_Cue` | `Blood` | `0.40` | V8 `R6`: hemorrhage area $> \theta_{\text{blood}}$ tightens safe border + `ADVISORY` |
     | `Moderate` | `Liver Ligament` | `0.50` | Soft `MultiOrganReframe` centering cost only |
     | `Low_Risk` | `Fat`, `Connective Tissue`, `Abdominal Wall` | `0.00` | `R2`: `allow_crop` so `CenterTool` stays sharp |
2. **Typed Edge Set $E$ (`edges`)**:
   - `(tool, has_hazard, hazard_type)`
   - `(organ, has_risk, risk_tier)`
   - `(tool, requires_cvs_covisibility, organ)`
   - `(tool, <cholecT50_verb>, organ)` where verb $\in \{\text{grasp}, \text{retract}, \text{dissect}, \text{coagulate}, \text{cut}, \text{clip}, \text{aspirate}, \text{irrigate}, \text{pack}\}$.
3. **Cross-Dataset Class Mappings $\mathcal{M}$ (`class_mappings`)**:
   - `cholecseg8k_id_to_name` (IDs `0–12`)
   - `cholectrack20_id_to_tool` (IDs `0–6`)
   - `aliases` (case-insensitive synonym map unifying `CholecSeg8k`, `CholecT50`, `CholecTrack20`, and surgical shorthand).
4. **Relational Horn-Clause Rulebase $\mathcal{R}$ (`R1–R6`)**:
   - Deterministic rules operating over `(tool_class, organ_role, d_3d - Delta_d_conf, area_frac, is_occluded)` with exact conformal 3D distance lower bound:
     $$\Delta d_{\text{conf}} = \sum_{k \in \{j,\,\text{tool}\}} \left[\sqrt{2}\,q_{\text{seg}}\,\hat{Z}_k(1+q_Z) + q_Z\,\hat{Z}_k\sqrt{\|\tilde{\mathbf{x}}_k\|_2^2 + 1}\right]$$
   - Alert governance: `0.5 s` temporal persistence + `2.0 s` per-organ refractory cooldown + `ADVISORY`/`CRITICAL` tier separation.

---

## ii. Method of Building the KG

The KG is constructed programmatically and reproducibly via `IJCAI 2027/neurosym/build_clinical_kg.py` + `framework/components/clinical_kg/clinical_kg_v2.py`:

1. **Ontology Definition:** Canonical tool hazards, safe distances, and SAGES Safe Cholecystectomy anatomical roles are codified in version-controlled dictionaries.
2. **Triplet Ingestion:** Surgeon-verified `<instrument, verb, target>` triplets from `CholecT50` (either loaded directly from `--cholect50-dict-dir` or from the embedded canonical `CholecT50` triplet set) are normalized through the alias resolver into canonical `(subject, verb, object)` edges.
3. **Co-Visibility Edge Synthesis:** For each tool node, `requires_cvs_covisibility` edges are synthesized from the SAGES Critical View of Safety (CVS) / OAR-protection specification.
4. **Rule Layer Compilation (`v2`):** Horn-clause rules `R1–R5` (Alternate) and `R1–R6` (V8) are compiled into O(N_organs) in-memory Python predicates (`< 0.05 ms` per query) with zero external graph-database overhead.
5. **Serialization & Integrity Check:** Output is serialized deterministically to `clinical_kg.json` with UTC timestamp and schema version metadata.

---

## iii. Resources Used to Build the KG

1. **Clinical Guidelines:**
   - Strasberg, S. M. & Brunt, L. M. (2010). *Rationale and Use of the Critical View of Safety in Laparoscopic Cholecystectomy.* *JACS*, 211(1), 132–138.
   - SAGES (2018). *The SAGES Safe Cholecystectomy Program — Strategies for Minimizing Bile Duct Injuries.*
2. **Annotated Surgical Datasets & Taxonomies:**
   - **CholecT50** (Nwoye et al., *Medical Image Analysis*, 2022): 100 surgeon-verified `<instrument, verb, target>` action triplet classes across 50 LC videos.
   - **CholecSeg8k** (Hong et al., 2020): 13-class pixel-wise laparoscopic cholecystectomy anatomy + instrument taxonomy.
   - **CholecTrack20** (Nwoye et al., 2024): 7-class multi-perspective surgical tool tracking taxonomy.
   - **Endoscapes** (Mascagni/Murali et al., 2023–2025): Anatomy-preservation and CVS spatial-context principles.

---

## iv. Proof of Correctness and Completeness of the KG

1. **Syntactic & Referential Correctness (Verified by Unit Tests):**
   - Every edge `(u, rel, v)` in `clinical_kg.json` references valid canonical nodes (or valid hazard/risk literals); no dangling references exist.
   - All 13 `CholecSeg8k` IDs (`0–12`) and all 7 `CholecTrack20` IDs (`0–6`) map bijectively to canonical node names (except `0: Background`).
2. **Soundness of Conformal Distance Lower Bound ($\Delta d_{\text{conf}}$):**
   - For any 3D point $\mathbf{P} = Z(\tilde{x}, \tilde{y}, 1)^\top$ with $|\tilde{x} - \hat{\tilde{x}}| \le q_{\text{seg}}$, $|\tilde{y} - \hat{\tilde{y}}| \le q_{\text{seg}}$, and $|Z - \hat{Z}| \le q_Z \hat{Z}$, by the triangle inequality:
     $$\|\mathbf{P} - \hat{\mathbf{P}}\|_2 \le \|Z(\tilde{\mathbf{x}} - \hat{\tilde{\mathbf{x}}})\|_2 + \|(Z - \hat{Z})(\hat{\tilde{\mathbf{x}}}, 1)^\top\|_2 \le \sqrt{2}\,q_{\text{seg}}\,\hat{Z}(1+q_Z) + q_Z\,\hat{Z}\sqrt{\|\hat{\tilde{\mathbf{x}}}\|_2^2 + 1}.$$
   - Summing over $k \in \{\text{organ}, \text{tool}\}$ guarantees $\hat{d}_{3D} - \Delta d_{\text{conf}} \le d_{3D}^{\text{true}}$ whenever the conformal bounds hold — including at the principal point $(\tilde{x}, \tilde{y}) = (0, 0)$ where radial depth error still contributes $q_Z \hat{Z}$.
3. **Rule Completeness over Perceivable Classes:**
   - Every perceivable `CholecSeg8k` anatomy class (`1–4, 6–8, 10–12`) is assigned a unique clinical role in `ORGAN_ROLES_V2` partitioning into `{Protected (R1), Moderate (soft), Field_Hazard_Cue (R6), Low_Risk (R2)}`.
   - Every tool hazard category (`THERMAL_CAUTERY`, `SHARP_CUT_CLIP`, `MECHANICAL`) is covered by mutually consistent alert rules (`R3`, `R4`, `R5`), and `R1–R6` are monotonic with respect to hazard severity (`NONE < ADVISORY < CRITICAL`).
4. **Termination & Determinism:**
   - The rulebase contains no recursive Horn clauses; evaluation terminates in $O(|O_{\text{vis}}|)$ time (`< 0.05 ms`) with identical outputs on identical inputs.

---

## v. Scope and Limitations of the KG

1. **Perceivable-Class Scope Boundary:** `CholecSeg8k` does **not** annotate `Common Bile Duct (CBD)` or `Cystic Artery` as pixel masks (`Cystic Artery` is present in the KG ontology for `CholecT50`/`Endoscapes` compatibility, but cannot be segmented by a `CholecSeg8k`-only `Mask2Former`). Therefore, the system explicitly scopes its claim to **SAGES-informed OAR proximity alerting and anatomical context preservation within perceivable classes**, **not** full 3-criteria SAGES Critical View of Safety verification.
2. **Procedure Specificity:** The ontology is tailored to **laparoscopic cholecystectomy (LC)**. Deploying to colorectal, gynecologic (`AutoLaparo`), or prostatectomy (`SAR-RARP50`) procedures requires swapping the procedure-specific ontology JSON.
3. **Static Energy-State Assumption:** Without direct electrosurgical generator (ESU) pedal telemetry, `L-Hook` and `Bipolar` are conservatively treated as energized (`THERMAL_CAUTERY`) whenever active in the FoV.
4. **No Patient-Specific Preoperative CT Priors:** Aberrant biliary/vascular anatomy (e.g., replaced right hepatic artery) is not encoded unless augmented with preoperative patient-specific 3D registration.
