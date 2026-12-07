# Study protocol v2 — technical pilot only

This is a prospective design revision, not a claim about sessions already completed. See [historical protocol](historical/study_protocol_v1.md) for the original. Formal recruitment is disabled in this candidate pending team/instructor approval, current consent and withdrawal instructions, and real browser/audio verification. Do not relabel historical data or combine versions without a prespecified analysis.

## Research questions
1. How much do feature-based retrieval and constrained allocation improve catalog matching over random selection, and how does allocation order affect quality?
2. How do playlist length and waypoint schedule trade off catalog matching error and coordinate-space smoothness?
3. Does a gradual Iso sequence reduce listeners' distance to a desired mood more than Direct? This remains an empirical human question, not answered by either synthetic benchmark or persona QA.

## Offline experiment (completed on synthetic catalog)
See `final_evaluation.md`. No human participants or audio playback are involved.

## Prospective human pilot design
- Adults 18+, voluntary, no clinical claims; approval and updated consent needed before real enrollment. Stop if uncomfortable. Do not collect data from real participants with this candidate.
- Counterbalance Iso-first and Direct-first; mask condition names in participant UI (not proof of successful blinding). Fix desired target across periods. Five 45-second clips per condition is a pragmatic baseline, not a validated therapeutic optimum; verify actual clip length locally (DEAM includes full songs).
- Initial mood S1 and desired target T; use original balanced joint assignment to reserve A and a provisional B. Listen to A, answer post-mood, fit, satisfaction, recognition, transition naturalness. Three-minute quiet break; obtain fresh S2, replan B with minimum-cost unique assignment excluding all A song IDs, including skips. B may use different songs from the provisional plan. A is never rewritten. This sequential revision does not preserve the global two-playlist optimum; order can influence B's eligible catalog. Log actual match errors and inspect order effects.
- Require confirmation for initial distance <2. Restrict target selection to at least six eligible songs within Euclidean radius 1, disclose coverage. This guarantees neither good initial matches nor 10 near-target tracks.
- Record skipped status/reason, page-open/end timestamps, elapsed seconds, rapid-click flag (<40 seconds), transition naturalness. Elapsed page time is a proxy and not confirmed media playback; resume resets the current observation window. Do not force listening or deny stopping. Browser playback event telemetry remains unimplemented.
- Use `study/data/protocol_v2/pilot` (ignored) and separate checkpoint namespace. All output rows identify technical-pilot source through participant/session metadata. No real data in repo. Technical pilot IDs are distinct from formal IDs.
- Debrief explains conditions; support information is shown. Researcher must still provide the approved stop/support process, updated withdrawal deadline and privacy instructions before formal study.

## Analysis (prospective)
For each condition k, improvement = ||pre_k − T|| − ||post_k − T||. Pair by participant, use D = improvement_Iso − improvement_Direct. Report complete pairs and exclusions, median/mean, paired Wilcoxon two-sided, signed rank-biserial, exploratory bootstrap uncertainty. Inspect first-period, starting distance, order, actual first-Iso waypoint mismatch, retrieval imbalance, skip/exposure sensitivity. Define inclusion/exposure rules before inspecting human outcomes. Do not treat missing telemetry as full listening. If using historic v1 data, label actual protocol, quantify baseline mismatch and report limitations; do not claim B replanned historically. Report aggregate outcomes only, no personally identifying information.
