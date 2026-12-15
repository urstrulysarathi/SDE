# SDE release candidate: technical report

## Question
Can a reference solver identify a hidden function from budget-limited observations and predict unseen inputs?

## Method
Five known basis families with nonzero integer coefficients sampled from {-3,-2,-1,1,2,3}. Each episode allows 12 fixed experimental inputs. The solver uses least squares and held-out observation error for family selection. The evaluator uses 64 separate seeded uniform points. Two conditions use the same 200 seeds (1000–1199), with Gaussian observation noise standard deviation 0 or 0.1. Noiseless prediction RMSE is scored against a threshold of max(1e-6, 2*noise).

## Results
See benchmarks/clean.json and noisy.json. Clean: 200/200 successes, 200/200 family matches. Noisy: 189/200 successes, 137/200 family matches. Mean RMSE approximately 0.06817 in the noisy condition. All 15 unit tests passed, including 50 clean family/seed cases in one test.

## Interpretation and limitations
The reference solver demonstrates a functioning pipeline, not general scientific intelligence. The candidate families are known, the experimental policy is fixed, and the noise-dependent success thresholds differ. The same seeds across conditions are intentional paired tasks, not independent samples. No external model, comparative baseline study, adversarial security audit, independent replication or prior-art review has been completed. Predictive accuracy does not imply identification of the correct law. Future work: isolated evaluator, hidden family structures, adaptive experiments, external model benchmarks and training studies. This is an internal report, not a publication-ready research paper.
