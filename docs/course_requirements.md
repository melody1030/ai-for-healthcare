# INFO 5600 final project — evidence mapping
Source: supplied `INFO 5600_AI for Healthcare_Final Project (1).docx`, pp. 1–4. The goal is hands-on learning, not positive results or a specified accuracy gain. Existing datasets are explicitly allowed. Final presentation describes results, explainability and interpretation. Separate format referenced but not supplied.

| Course workflow | Evidence |
|---|---|
| Collect data | DEAM supplied archive, source hashes and loader |
| Explore data | 1,802/1,623 counts, scatterplot, correlation, target coverage |
| Prepare data | normalized headers, unique IDs, range/missing and spread checks |
| Questions / hypotheses | exploratory: feature-based selection improves retrieval vs random; length/spacing trade matching against coordinate jumps; human effect remains open |
| Select tools | Euclidean distance, SciPy assignment, randomized and greedy controls |
| Analyze / test hypotheses | real DEAM sweep, 45 designs, 13,500 records; secondary synthetic stress test |
| Explain algorithm | cost equation, assignment constraints, actual success/failure cases with IDs, minimax proof |
| Interpret results | matching trade-offs, sparse-start bias, crowd labels, cultural preferences, historical QA, limits on human inference |

Historical 20 persona cases are real software test executions with generated responses and silent stand-ins, not observed human mood changes. No mandatory real-human experiment is stated in the supplied guidance. Real audio and browser testing are not verified. Do not treat this checklist as a grade guarantee.
