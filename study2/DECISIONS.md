# Study 2 — Learning from teleop-like demonstrations with mistakes

Locked before any Study 2 run touched the evaluation tasks.

## Question

When a share of demonstrations contains operator mistakes, can a training-free,
segment-level weight recover the performance lost by naive behaviour cloning,
and does it beat discarding whole demonstrations?

## Data

- 200 demonstrations per dataset from `TeleopOperator` (omx_il/operator.py).
- Mistake rate p ∈ {0, 0.3, 0.6, 0.9}: share of demos with 1–2 mistakes drawn
  from {hesitate (5–10 step pause), misaim (aim 4–6 cm off, then correct),
  early_close (close 3 cm above the cube, then reopen)}.
- Every step is labelled clean / harmful / recovery by the generator. Labels are
  used only by the oracle rows and for the detection metric.
- Demo set seed = 300 + 10·seed + index(p); a new demo set per training seed.

## Policy and training

chunk 8 + temporal ensembling (k = 0.1), MLP 2×256, 20k Adam steps, lr 1e-3,
batch 256 — identical to Study 1. Training seeds 0, 1, 2.

## Methods

| name | labels? | what it does |
|---|---|---|
| uniform | no | plain BC on all 200 demos |
| loss_filter | no | train uniform, drop the round(p·200) demos with highest mean BC loss, retrain (given the true p — favours this baseline) |
| ours | no | support weight: per sample, distance from its action chunk to the most similar chunk among its 16 nearest states from other demos; w = exp(-(d/τ)²), τ = 3·median(d) |
| ours_median | no | ablation: same, but distance to the neighbours' median chunk (first design) |
| oracle_demo | yes | drop every demo that contains a mistake |
| oracle_harm | yes | weight 0 on harmful steps, keep recovery steps |
| oracle_harm_rec | yes | weight 0 on harmful and recovery steps |

At p = 0 only uniform and ours are run (the others coincide with uniform).

## Evaluation

The locked 200 tasks in eval/eval_tasks.npy (Study 1), each policy once.
Wilson 95 % intervals; exact McNemar on paired tasks pooled over the 3 seeds.
Detection: AUROC of (1 − w) for harmful vs clean steps.

## Hypotheses (decision thresholds)

- H1: at p = 0.9, ours > uniform (pooled McNemar p < 0.05).
- H2: at p = 0.9, ours > oracle_demo and ours > loss_filter (each p < 0.05).
- H3: at p = 0, ours is within 2 percentage points of uniform.
- H4 (two-sided, descriptive): oracle_harm vs oracle_harm_rec — does keeping
  recovery steps help?

## Disclosed development (not evaluation)

The method was designed on development data only: demo seeds 101 and 202,
60 dev tasks from default_rng(555), 12k training steps. Four variants were tried
there: evidence gate (detection AUROC 0.73), progress gate (0.54–0.75), median
consensus (0.90; dev 50.5/60 at p=0.9), support m=1 (0.88; dev 56/60 at p=0.9)
and m=3 (0.92; dev 52/60). m=1 was chosen on dev policy success. No evaluation
task was used for any of this.
