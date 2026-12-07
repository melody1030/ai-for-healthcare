# IsoHarmonix — Group 15

**INFO 5600 · AI for Healthcare · Cornell Tech**  
Alison Wu · Lisa Wang · Tiffany Chiang · Melody Huang

An explainable emotion-aware music recommendation system. Iso matches a reported starting mood then shifts toward a chosen target; Direct targets the destination immediately. Non-clinical research prototype, not treatment. The final candidate integrates the original Streamlit app and balanced joint planner with a reproducible offline design study. Human effectiveness remains unverified in the supplied evidence.

## Results at a glance

| Evidence | Result | Scope |
|---|---|---|
| Team's historical DEAM persona QA | 20 automated flows, 200 assigned records; mean gap .16 Iso / .23 Direct; four warnings | Real song annotations, scripted responses, silent audio; raw outputs independently audited, app not rerun |
| Primary DEAM sweep | 1,623 real annotated songs, 300 sampled cases, 45 settings, 13,500 records | Ratings-only catalog evaluation; 286 unique mood pairs |
| Secondary synthetic sweep | 800 invented coordinates, 13,500 records | Separate synthetic stress test |
| DEAM five-linear, balanced joint | 0.33146 mean gap vs 2.88139 random; 0.25733 mean absolute imbalance vs 0.26169 cost-only | 88.5% lower mean gap than random; no human efficacy |
| Regression | 39 passed, 1 MP3 check skipped; app recovery module excluded (Streamlit absent) | Available non-browser checks |
| Human study | No verified dataset supplied | Open research question |

See [methodology and feedback](docs/final_evaluation.md), [prospective protocol](docs/study_protocol.md), [questionnaire](docs/questionnaire.md), and [historical README](docs/historical/README_upstream.md). Old files under `results/` are preserved, not newly validated. The prior README's progress labels are historical, not proof of study completion.

## Reproduce the offline study

Python 3.11+ recommended. Run from repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.run_final_benchmark --synthetic --out results/reproduced/synthetic --pairs 300 --seed 42
```

Included fixture `fixtures/synthetic/catalog.csv` has invented song coordinates, no music or human records. Output manifest, per-case metrics, summary and scenarios are under `results/final/synthetic/`. For ratings-only evaluation, obtain the original DEAM annotations from [official DEAM source](https://cvml.unige.ch/databases/DEAM/) and extract locally. The loader locates `static_annotations_averaged_songs_1_2000.csv` and `static_annotations_averaged_songs_2000_2058.csv` recursively. No MP3s required for offline evaluation.

```bash
python -m scripts.run_final_benchmark --deam-dir data/DEAM --out results/reproduced/deam --pairs 300 --seed 42
```

A cleaned catalog (`song_id,valence,arousal`) can also be passed with `--clean-catalog`. It is labeled external/unverified, not automatically DEAM. Every sweep uses a common eight-neighbor target screen; the app uses the historic six-neighbor screen. The supplied DEAM archive was used for the primary results in `results/final/deam/`. The five primary CSV/JSON outputs reproduced byte-for-byte. The archive and MP3s are not redistributed; `source_provenance.json` records source hashes.

## Technical pilot app

Acquire local DEAM MP3s as described in the historical setup instructions. Set `DEAM_DATA_DIR` if necessary, prepare audio and launch:

```bash
python scripts/prepare_study_data.py
streamlit run app.py
```

**Technical pilot only.** The revised app uses the original joint allocator for the initial reservation; B replans from fresh baseline using minimum-cost assignment excluding A songs. New logging captures skip status/reason, transition naturalness, and page elapsed time (not actual playback). Formal enrollment is blocked until approvals, updated consent, playback/browser checks and protocol freeze. Current candidate has not been end-to-end validated with Streamlit. Private outputs isolated under `study/data/protocol_v2/pilot/`; no historical CSVs overwritten. Do not push private data, audio, or local environment files.

## Human analysis, if approved data exists

The script audits four private CSVs and computes paired mood improvement, Wilcoxon, rank-biserial, order/baseline/matching and exposure diagnostics. No fabricated participant outcomes are bundled. Manually confirm genuine formal data provenance (historic persona tests used formal IDs), consent and protocol version, and use a new ignored private destination:

```bash
python -m scripts.analyze_final_study --data-dir study/data/verified_formal --out-dir study/data/private_analysis --confirm-formal
```

## Layout

- `isoharmonix/`: original data loader/planner, new `evaluation.py`, B replan
- `app.py`: revised pilot candidate, `study/templates/`: updated schemas
- `scripts/`: audio preparation, final benchmark, private analysis
- `tests/`: original and new regression tests
- `fixtures/synthetic/`, `results/final/`: clearly labeled reproducible benchmark evidence
- `docs/historical/`: upstream documentation retained; `src/` and notebook retained for compatibility

Do not overwrite main with this archive. Review as a branch/PR against the supplied base commit.

### Verified historical persona QA
See `results/final/persona_qa/README.md` for the original test archive and independently recalculated metrics. Run the audit with `python results/final/persona_qa/audit_persona.py results/final/persona_qa/source_persona_test.zip results/reproduced/persona_qa`. These are automated app tests, not human study outcomes.

## Primary DEAM findings and explainability

- 1,802 original unique songs; 179 removed for high mean rater spread (>1.885); 1,623 retained. Mean valence 4.916, arousal 4.782; Pearson correlation .609. Six-neighbor screen: 40/81; eight-neighbor screen: 36/81.
- On real DEAM, balanced joint five-linear yields gap .33146 (vs random 2.88139). Direct-first has slightly lower mean absolute condition imbalance than balanced joint; neither guarantees equal condition quality.
- Five-linear is the lowest mean-gap linear design. Early-five is the lowest mean-gap balanced configuration (.32177), while seven-linear minimizes mean max adjacent Iso coordinate jump (.96011). Five-linear is a practical compromise, not a human optimum.
- Sparse starts (<8 neighbors, 176 cases) average first-Iso gap 1.413 versus .164 in 124 supported starts. Best case 96 mean gap .040; worst case 218 mean gap 1.016, first-track gap 3.124. Actual selected IDs and coordinates are in `results/final/deam/case_examples.csv`.
- Reproduce success/failure and coverage audit: `python -m scripts.audit_deam_examples --deam-dir data/DEAM --benchmark results/reproduced/deam`.
- Read `docs/course_requirements.md` for the evidence mapping. The supplied course guidance prioritizes learning, exploration, model comparison, explainability and interpretation, not positive human outcomes. It references a separate presentation format not supplied here.
