# Phase 1a summary

Numbers are mean [min–max over seeds]. Retrieval = mean R@5 over image→text, text→image, speech→text, sound→text (any caption of the item's group counts). Val = model-selection split; Test = official test (in-distribution); OOD = held-out categories.

## Arm A

| Config | seeds | Val | Test | OOD | Test, codes only | Semantic probe on z2 (test) | Modality probe on z1 (test) |
|---|---|---|---|---|---|---|---|
| B0 | 3 | 0.211 [0.177–0.239] | 0.174 [0.116–0.221] | 0.283 [0.258–0.318] | — | 0.342 [0.335–0.353] | — |
| B0-budget-sq-88bit | 3 | 0.228 [0.177–0.259] | 0.205 [0.177–0.231] | 0.260 [0.227–0.277] | — | 0.276 [0.271–0.284] | — |
| B0-budget-pq-88bit | 3 | 0.191 [0.140–0.232] | 0.172 [0.138–0.201] | 0.256 [0.203–0.300] | — | 0.293 [0.283–0.313] | — |
| B0-budget-sq-continuous-8d | 3 | 0.225 [0.176–0.258] | 0.207 [0.184–0.233] | 0.261 [0.227–0.278] | — | — | — |
| B0lin | 1 | 0.106 | 0.128 | 0.225 | — | 0.357 | — |
| B1 | 3 | 0.130 [0.122–0.144] | 0.118 [0.106–0.130] | 0.237 [0.217–0.267] | 0.154 [0.149–0.161] | 0.265 [0.244–0.300] | 1.000 [1.000–1.000] |
| B2 | 1 | 0.110 | 0.106 | 0.183 | 0.150 | 0.224 | 1.000 |
| B3 | 3 | 0.114 [0.107–0.124] | 0.128 [0.126–0.131] | 0.228 [0.215–0.235] | 0.150 [0.150–0.150] | 0.268 [0.239–0.308] | 0.996 [0.991–1.000] |
| B4 | 1 | 0.101 | 0.108 | 0.205 | 0.156 | 0.261 | 0.996 |
| B4K1024 | 3 | 0.121 [0.115–0.130] | 0.115 [0.068–0.145] | 0.219 [0.210–0.235] | 0.147 [0.135–0.156] | 0.274 [0.264–0.283] | 0.988 [0.977–0.999] |
| B4adv0.1 | 1 | 0.105 | 0.099 | 0.183 | 0.156 | 0.261 | 0.996 |
| B4adv0.3 | 1 | 0.084 | 0.115 | 0.200 | 0.156 | 0.256 | 0.996 |
| B4ell2 | 1 | 0.119 | 0.143 | 0.237 | 0.150 | 0.266 | 0.993 |
| B4noL3 | 1 | 0.099 | 0.104 | 0.175 | 0.156 | 0.261 | 0.997 |

Shared-code metrics (test, seed 0): image–text and sound–text pairs

| Config | L1 same (img–txt) | ×chance | paired − category-matched, L1 (img–txt) | Jaccard L1+L2 | L1 codes used | used by ≥2 modalities | sound–text L1 same | paired − cat-matched (snd–txt) |
|---|---|---|---|---|---|---|---|---|
| B1 | 0.005 | 26.67 | 0.0063 [0.0, 0.0187] | 0.0017 | 74 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B2 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 45 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B3 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 22 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B4 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 42 | 0 | 0.03 | 0.0 [0.0, 0.0] |
| B4K1024 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 28 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B4adv0.1 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 41 | 0 | 0.03 | 0.0 [0.0, 0.0] |
| B4adv0.3 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 40 | 0 | 0.03 | 0.0 [0.0, 0.0] |
| B4ell2 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 33 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B4noL3 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 40 | 0 | 0.025 | 0.0 [0.0, 0.0] |

Gate (worst seed of the shared config better than best seed of the baseline):

- **B3**: test vs B0-budget-sq-88bit: no, ood vs B0-budget-sq-88bit: no, sem vs B0-budget-sq-88bit: no, test vs B0-budget-pq-88bit: no, ood vs B0-budget-pq-88bit: no, sem vs B0-budget-pq-88bit: no, test vs B1: no, ood vs B1: no, sem vs B1: no
- **B4K1024**: test vs B0-budget-sq-88bit: no, ood vs B0-budget-sq-88bit: no, sem vs B0-budget-sq-88bit: no, test vs B0-budget-pq-88bit: no, ood vs B0-budget-pq-88bit: no, sem vs B0-budget-pq-88bit: no, test vs B1: no, ood vs B1: no, sem vs B1: no

## Arm B

| Config | seeds | Val | Test | OOD | Test, codes only | Semantic probe on z2 (test) | Modality probe on z1 (test) |
|---|---|---|---|---|---|---|---|
| B0 | 3 | 0.150 [0.133–0.159] | 0.163 [0.152–0.176] | 0.214 [0.163–0.275] | — | 0.328 [0.291–0.364] | — |
| B0-budget-sq-88bit | 3 | 0.164 [0.134–0.180] | 0.182 [0.172–0.201] | 0.279 [0.205–0.353] | — | 0.260 [0.227–0.303] | — |
| B0-budget-pq-88bit | 3 | 0.171 [0.151–0.188] | 0.159 [0.146–0.170] | 0.217 [0.203–0.228] | — | 0.303 [0.253–0.330] | — |
| B0-budget-sq-continuous-8d | 3 | 0.165 [0.137–0.181] | 0.182 [0.170–0.202] | 0.279 [0.205–0.353] | — | — | — |
| B0lin | 1 | 0.095 | 0.086 | 0.233 | — | 0.322 | — |
| B1 | 3 | 0.140 [0.095–0.166] | 0.126 [0.118–0.134] | 0.224 [0.212–0.237] | 0.149 [0.148–0.151] | 0.296 [0.271–0.311] | 1.000 [1.000–1.000] |
| B2 | 1 | 0.105 | 0.106 | 0.243 | 0.150 | 0.244 | 0.994 |
| B3 | 1 | 0.126 | 0.145 | 0.287 | 0.143 | 0.305 | 0.977 |
| B4 | 1 | 0.140 | 0.163 | 0.265 | 0.135 | 0.273 | 0.975 |
| B4K1024 | 3 | 0.132 [0.104–0.166] | 0.143 [0.114–0.175] | 0.219 [0.180–0.258] | 0.142 [0.138–0.151] | 0.281 [0.266–0.305] | 0.965 [0.953–0.974] |
| B4adv0.1 | 1 | 0.120 | 0.119 | 0.280 | 0.150 | 0.264 | 0.981 |
| B4adv0.3 | 1 | 0.123 | 0.120 | 0.282 | 0.150 | 0.268 | 0.981 |
| B4ell2 | 3 | 0.137 [0.121–0.156] | 0.130 [0.124–0.135] | 0.206 [0.195–0.215] | 0.145 [0.139–0.154] | 0.281 [0.278–0.286] | 0.980 [0.978–0.982] |
| B4noL3 | 1 | 0.121 | 0.114 | 0.258 | 0.150 | 0.271 | 0.981 |

Shared-code metrics (test, seed 0): image–text and sound–text pairs

| Config | L1 same (img–txt) | ×chance | paired − category-matched, L1 (img–txt) | Jaccard L1+L2 | L1 codes used | used by ≥2 modalities | sound–text L1 same | paired − cat-matched (snd–txt) |
|---|---|---|---|---|---|---|---|---|
| B1 | 0.005 | 2.05 | -0.0063 [-0.025, 0.0125] | 0.0017 | 108 | 2 | 0.0 | 0.0 [0.0, 0.0] |
| B2 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 41 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B3 | 0.01 | 2.76 | 0.0 [0.0, 0.0] | 0.0025 | 62 | 1 | 0.02 | 0.0143 [-0.0143, 0.0429] |
| B4 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 69 | 1 | 0.005 | 0.0 [-0.0214, 0.0214] |
| B4K1024 | 0.02 | 6.96 | 0.0187 [0.0, 0.0437] | 0.0063 | 85 | 0 | 0.0 | 0.0 [0.0, 0.0] |
| B4adv0.1 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 75 | 0 | 0.01 | -0.0071 [-0.0357, 0.0214] |
| B4adv0.3 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 74 | 0 | 0.01 | -0.0071 [-0.0357, 0.0214] |
| B4ell2 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 74 | 1 | 0.0 | 0.0 [0.0, 0.0] |
| B4noL3 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 74 | 0 | 0.01 | -0.0071 [-0.0357, 0.0214] |

Gate (worst seed of the shared config better than best seed of the baseline):

- **B4K1024**: test vs B0-budget-sq-88bit: no, ood vs B0-budget-sq-88bit: no, sem vs B0-budget-sq-88bit: no, test vs B0-budget-pq-88bit: no, ood vs B0-budget-pq-88bit: no, sem vs B0-budget-pq-88bit: no, test vs B1: no, ood vs B1: no, sem vs B1: no
- **B4ell2**: test vs B0-budget-sq-88bit: no, ood vs B0-budget-sq-88bit: no, sem vs B0-budget-sq-88bit: no, test vs B0-budget-pq-88bit: no, ood vs B0-budget-pq-88bit: no, sem vs B0-budget-pq-88bit: no, test vs B1: no, ood vs B1: no, sem vs B1: no

## Phase 2 rule (arm B)

Configurations passing every comparison: none. The rule also requires per-level reconstruction to hold; see the reconstruction section of each eval file.
