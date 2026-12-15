# Scientific evidence and limitations

These are historical results from successive research versions, not a controlled comparison of all architectures or a fresh run of the hardened release.

| Evaluation | Observed result | Evidence |
|---|---:|---|
| Adaptive orbital (003) | 30/30 | adaptive_results/; seeds 3000–3009 at three noise levels |
| Multi-domain (004) | 106/120 | benchmark004/; seeds 5000–5009 |
| Kinetics follow-up (005) | 17/30 | benchmark005/; seeds 6000–6009 |
| SXM-01 classification | 47/56 (83.93%) | models/training_report.json |
| Live ranking (009 corrected), original order | 2/30 | evaluation009_corrected/report.json |
| Live ranking, neural order | 2/30 | same report |
| Live ranking, known-law classical | 30/30 | same report |
| Blind equation discovery (010) | 1/15 | benchmark010_blind/report.json |

003: 10 episodes per noise level (0, 0.01, 0.05); 115 experiments total. 004: mechanics, thermodynamics and orbital each 30/30; kinetics 16/30. 005: kinetics 6/10, 5/10, 6/10. Physical success uses held-out relative RMSE <= max(1e-8, 2*noise). Repeated seeds across noise conditions are not independent worlds.

SXE: 265 source records, 503 raw examples, 423 unique after removing 78 duplicates and two conflicting identities; seed-group partitions 290/77/56. Labels reflect historical verifier consistency, not independent scientific truth. Repeated expression patterns can cross partitions. SXM-01: 19,457 trainable parameters, best epoch 10, test balanced accuracy 81.75%, 31 TP, 16 TN, 7 FP, 2 FN. Majority and untrained baselines 33/56; linear baseline 47/56. No demonstrated advantage over linear classification.

009: 30 paired kinetics investigations, fixed three observations, five candidate hypotheses maximum. Neural ordering used 146 checks versus 143 in original order; no success gain. Original report misread nested success; corrected report repairs this without new inference. Known-law baseline uses the inverse equation and is not blind discovery.

010: 15 noiseless synthetic investigations, five hidden families, three seeds each, maximum eight experiments and five hypotheses. One linear success, 14 abstentions, no incorrect submissions, 115 experiments, 72 hypotheses. No symbolic-regression baseline. This does not establish general unknown-law discovery.

Reference-solver benchmarks in benchmarks/ and research/ are separate from live AI tests. No real experimental data, independent external replication, calibrated sequential confidence guarantee, or patent novelty is established. The hardened release was regression-tested but historical live benchmarks were not rerun after security changes.
