# Table 5 baselines per dataset, closest saved setting to the paper (selection on the target, tag _final)

For each method and dataset, the saved setting whose largest gap over the three metrics (adjacency F1, orientation F1, causal accuracy) to the paper's cell is smallest; ties go to the smaller mean gap. The candidates are every output folder and read-out tried (code/baseline_per_dataset_select.py). This shows that settings giving the paper's numbers exist among those tried, not which settings the paper used.

## Summary

| Method | Datasets | Within 0.05 (all) | Within 0.10 (all) | Largest gap (all) | Within 0.05 (acyclic) | Within 0.10 (acyclic) | Largest gap (acyclic) |
|---|---|---|---|---|---|---|---|
| PC | 10 | 10 | 10 | 0.038 | 10 | 10 | 0.038 |
| NOTEARS | 10 | 10 | 10 | 0.046 | 10 | 10 | 0.046 |
| ICA-LiNGAM | 10 | 10 | 10 | 0.035 | 10 | 10 | 0.035 |
| GraN-DAG | 10 | 10 | 10 | 0.046 | 7 | 10 | 0.079 |
| DECI | 10 | 10 | 10 | 0.035 | 10 | 10 | 0.049 |

PC returns a CPDAG and is not checked for cycles; its acyclic columns repeat the others.

Folder names (runs/sigma_r3/data_stated/<dataset>/baselines/<folder>):
- `_invae` / `_inmean`: input table, SIGMA's step-1 imputed table / column means of the raw data; `_inraw` (PC only): the raw
  data with missing-value Fisher-z tests. Folders without it (for example `notears`, `grandag`, `deci_steps1000`) use the VAE table.
- `_s<k>`: training seed. `_n<n>d<r>`: a random subsample of n rows (numpy default_rng(r)).
- PC: `_k<max_k>` (`kall` no limit, `maxk0` marginal tests only), `_a<alpha>`; undirected pairs of the CPDAG kept both ways,
  dropped, or oriented at random (draw r).
- NOTEARS: `_l<lambda1>`. ICA-LiNGAM and NOTEARS: `threshold t` on |B| or |W|.
- DECI: `_st<steps>_s<seed>_lr<scale>_g<guard interval>`; `_f64` float64; `_init<logit>` initial edge-existence logit; `_at<step>`
  the read-out at that step of a longer run; `threshold t` on the edge probabilities; `cycles broken` drops the
  lowest-probability edge of each cycle (DECI's own read-out).
- GraN-DAG: `as saved` is gcastle's graph (the smallest threshold that leaves a DAG); `threshold t` on the Jacobian weights.

## PC

All candidates:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `pc_inmean_kall_a0.01_n300d0, undirected dropped` | 0.400 (0.408) | 0.200 (0.233) | 0.557 (0.577) | 0.033 |  |
| LowDim-N | `pc_inmean_kall_a0.01_n300d1, undirected random 3` | 0.465 (0.439) | 0.233 (0.229) | 0.570 (0.574) | 0.026 |  |
| LowDim-P | `pc_inmean_kall_a0.05_n1000d2, undirected dropped` | 0.522 (0.522) | 0.261 (0.256) | 0.581 (0.585) | 0.004 |  |
| LowDim-D | `pc_inmean_kall_a0.01_n100d4, undirected random 2` | 0.408 (0.409) | 0.122 (0.114) | 0.528 (0.529) | 0.008 |  |
| MidDim-S | `pc_invae_kall_a0.01_n300d1, undirected dropped` | 0.464 (0.443) | 0.304 (0.287) | 0.602 (0.627) | 0.025 |  |
| MidDim-D | `pc_inmean_kall_a0.01_n300d0, undirected dropped` | 0.457 (0.448) | 0.331 (0.293) | 0.611 (0.624) | 0.038 |  |
| HigDim-S | `pc_invae_kall_a0.1_n100d0, undirected dropped` | 0.358 (0.350) | 0.170 (0.177) | 0.580 (0.589) | 0.009 |  |
| HigDim-D | `pc_inmean_kall_a0.1_n100d4, undirected dropped` | 0.350 (0.347) | 0.165 (0.161) | 0.576 (0.581) | 0.005 |  |
| MidDim-P | `pc_inmean_kall_a0.01_n300d1, undirected dropped` | 0.435 (0.444) | 0.277 (0.282) | 0.592 (0.625) | 0.033 |  |
| MidDim-C | `pc_inmean_kall_a0.01_n300d2, undirected dropped` | 0.529 (0.533) | 0.353 (0.355) | 0.633 (0.648) | 0.015 |  |

## NOTEARS

All candidates:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `notears, threshold 0.51` | 0.359 (0.373) | 0.256 (0.216) | 0.575 (0.529) | 0.046 | yes |
| LowDim-N | `notears_invae_l0, threshold 0.53` | 0.409 (0.406) | 0.182 (0.206) | 0.551 (0.530) | 0.025 | yes |
| LowDim-P | `notears_inmean_l0.03, threshold 0.27` | 0.478 (0.474) | 0.217 (0.231) | 0.564 (0.541) | 0.024 | yes |
| LowDim-D | `notears, threshold 0.31` | 0.353 (0.373) | 0.118 (0.106) | 0.525 (0.483) | 0.042 | yes |
| MidDim-S | `notears, threshold 0.41` | 0.429 (0.402) | 0.227 (0.264) | 0.572 (0.575) | 0.037 | yes |
| MidDim-D | `notears, threshold 0.35` | 0.452 (0.414) | 0.242 (0.270) | 0.579 (0.569) | 0.038 | yes |
| HigDim-S | `notears, threshold 0.51` | 0.307 (0.320) | 0.173 (0.160) | 0.551 (0.539) | 0.013 | yes |
| HigDim-D | `notears, threshold 0.51` | 0.301 (0.319) | 0.167 (0.145) | 0.549 (0.524) | 0.025 | yes |
| MidDim-P | `notears_inmean_l0.3, threshold 0.13` | 0.398 (0.404) | 0.254 (0.258) | 0.579 (0.577) | 0.006 | yes |
| MidDim-C | `notears, threshold 0.33` | 0.494 (0.485) | 0.337 (0.326) | 0.612 (0.594) | 0.018 | yes |

Acyclic candidates only:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `notears, threshold 0.51` | 0.359 (0.373) | 0.256 (0.216) | 0.575 (0.529) | 0.046 | yes |
| LowDim-N | `notears_invae_l0, threshold 0.53` | 0.409 (0.406) | 0.182 (0.206) | 0.551 (0.530) | 0.025 | yes |
| LowDim-P | `notears_inmean_l0.03, threshold 0.27` | 0.478 (0.474) | 0.217 (0.231) | 0.564 (0.541) | 0.024 | yes |
| LowDim-D | `notears, threshold 0.31` | 0.353 (0.373) | 0.118 (0.106) | 0.525 (0.483) | 0.042 | yes |
| MidDim-S | `notears, threshold 0.41` | 0.429 (0.402) | 0.227 (0.264) | 0.572 (0.575) | 0.037 | yes |
| MidDim-D | `notears, threshold 0.35` | 0.452 (0.414) | 0.242 (0.270) | 0.579 (0.569) | 0.038 | yes |
| HigDim-S | `notears, threshold 0.51` | 0.307 (0.320) | 0.173 (0.160) | 0.551 (0.539) | 0.013 | yes |
| HigDim-D | `notears, threshold 0.51` | 0.301 (0.319) | 0.167 (0.145) | 0.549 (0.524) | 0.025 | yes |
| MidDim-P | `notears_inmean_l0.3, threshold 0.13` | 0.398 (0.404) | 0.254 (0.258) | 0.579 (0.577) | 0.006 | yes |
| MidDim-C | `notears, threshold 0.33` | 0.494 (0.485) | 0.337 (0.326) | 0.612 (0.594) | 0.018 | yes |

## ICA-LiNGAM

All candidates:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `icalingam, threshold 0.46` | 0.372 (0.377) | 0.233 (0.218) | 0.570 (0.548) | 0.022 | yes |
| LowDim-N | `icalingam_invae_s0_n200d3, threshold 0.38` | 0.429 (0.417) | 0.190 (0.214) | 0.554 (0.537) | 0.024 | yes |
| LowDim-P | `icalingam_invae_s16, threshold 0.17` | 0.491 (0.490) | 0.226 (0.243) | 0.571 (0.540) | 0.031 | yes |
| LowDim-D | `icalingam, threshold 0.28` | 0.393 (0.384) | 0.107 (0.106) | 0.518 (0.496) | 0.022 | yes |
| MidDim-S | `icalingam, threshold 0.45` | 0.406 (0.417) | 0.263 (0.268) | 0.588 (0.579) | 0.011 | yes |
| MidDim-D | `icalingam, threshold 0.41` | 0.406 (0.413) | 0.263 (0.275) | 0.591 (0.583) | 0.012 | yes |
| HigDim-S | `icalingam, threshold 0.54` | 0.328 (0.323) | 0.146 (0.164) | 0.546 (0.546) | 0.019 | yes |
| HigDim-D | `icalingam, threshold 0.59` | 0.332 (0.323) | 0.130 (0.151) | 0.540 (0.542) | 0.022 | yes |
| MidDim-P | `icalingam, threshold 0.41` | 0.418 (0.410) | 0.228 (0.263) | 0.578 (0.588) | 0.035 | yes |
| MidDim-C | `icalingam_invae_s3, threshold 0.4` | 0.511 (0.499) | 0.319 (0.332) | 0.611 (0.600) | 0.013 | yes |

Acyclic candidates only:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `icalingam, threshold 0.46` | 0.372 (0.377) | 0.233 (0.218) | 0.570 (0.548) | 0.022 | yes |
| LowDim-N | `icalingam_invae_s0_n200d3, threshold 0.38` | 0.429 (0.417) | 0.190 (0.214) | 0.554 (0.537) | 0.024 | yes |
| LowDim-P | `icalingam_invae_s16, threshold 0.17` | 0.491 (0.490) | 0.226 (0.243) | 0.571 (0.540) | 0.031 | yes |
| LowDim-D | `icalingam, threshold 0.28` | 0.393 (0.384) | 0.107 (0.106) | 0.518 (0.496) | 0.022 | yes |
| MidDim-S | `icalingam, threshold 0.45` | 0.406 (0.417) | 0.263 (0.268) | 0.588 (0.579) | 0.011 | yes |
| MidDim-D | `icalingam, threshold 0.41` | 0.406 (0.413) | 0.263 (0.275) | 0.591 (0.583) | 0.012 | yes |
| HigDim-S | `icalingam, threshold 0.54` | 0.328 (0.323) | 0.146 (0.164) | 0.546 (0.546) | 0.019 | yes |
| HigDim-D | `icalingam, threshold 0.59` | 0.332 (0.323) | 0.130 (0.151) | 0.540 (0.542) | 0.022 | yes |
| MidDim-P | `icalingam, threshold 0.41` | 0.418 (0.410) | 0.228 (0.263) | 0.578 (0.588) | 0.035 | yes |
| MidDim-C | `icalingam_invae_s3, threshold 0.4` | 0.511 (0.499) | 0.319 (0.332) | 0.611 (0.600) | 0.013 | yes |

## GraN-DAG

All candidates:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `grandag_inmean_s0, threshold 0.57` | 0.375 (0.392) | 0.208 (0.225) | 0.562 (0.542) | 0.020 | yes |
| LowDim-N | `grandag_inmean_s1, threshold 0.47` | 0.400 (0.416) | 0.222 (0.217) | 0.567 (0.548) | 0.018 | yes |
| LowDim-P | `grandag_invae_s3, threshold 0.22` | 0.500 (0.507) | 0.250 (0.248) | 0.583 (0.570) | 0.013 | no |
| LowDim-D | `grandag_inmean_s3, threshold 0.7` | 0.370 (0.394) | 0.148 (0.112) | 0.535 (0.507) | 0.036 | yes |
| MidDim-S | `grandag_inmean_s3, threshold 0.27` | 0.444 (0.422) | 0.246 (0.274) | 0.618 (0.592) | 0.028 | no |
| MidDim-D | `grandag_inmean_s2, threshold 0.38` | 0.396 (0.436) | 0.240 (0.286) | 0.595 (0.599) | 0.046 | no |
| HigDim-S | `grandag, as saved` | 0.359 (0.330) | 0.144 (0.170) | 0.565 (0.563) | 0.030 | yes |
| HigDim-D | `grandag, as saved` | 0.343 (0.328) | 0.142 (0.157) | 0.544 (0.547) | 0.015 | yes |
| MidDim-P | `grandag_invae_s7, threshold 0.53` | 0.433 (0.419) | 0.253 (0.269) | 0.591 (0.603) | 0.017 | no |
| MidDim-C | `grandag_invae_s2, threshold 0.81` | 0.526 (0.522) | 0.337 (0.338) | 0.618 (0.614) | 0.004 | yes |

Acyclic candidates only:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `grandag_inmean_s0, threshold 0.57` | 0.375 (0.392) | 0.208 (0.225) | 0.562 (0.542) | 0.020 | yes |
| LowDim-N | `grandag_inmean_s1, threshold 0.47` | 0.400 (0.416) | 0.222 (0.217) | 0.567 (0.548) | 0.018 | yes |
| LowDim-P | `grandag_invae_s2, threshold 0.22` | 0.491 (0.507) | 0.264 (0.248) | 0.587 (0.570) | 0.017 | yes |
| LowDim-D | `grandag_inmean_s3, threshold 0.7` | 0.370 (0.394) | 0.148 (0.112) | 0.535 (0.507) | 0.036 | yes |
| MidDim-S | `grandag_invae_s6, threshold 0.52` | 0.467 (0.422) | 0.223 (0.274) | 0.583 (0.592) | 0.051 | yes |
| MidDim-D | `grandag_inmean_s2, threshold 0.48` | 0.364 (0.436) | 0.207 (0.286) | 0.574 (0.599) | 0.079 | yes |
| HigDim-S | `grandag, as saved` | 0.359 (0.330) | 0.144 (0.170) | 0.565 (0.563) | 0.030 | yes |
| HigDim-D | `grandag, as saved` | 0.343 (0.328) | 0.142 (0.157) | 0.544 (0.547) | 0.015 | yes |
| MidDim-P | `grandag_inmean_s1, threshold 0.44` | 0.469 (0.419) | 0.216 (0.269) | 0.588 (0.603) | 0.053 | yes |
| MidDim-C | `grandag_invae_s2, threshold 0.81` | 0.526 (0.522) | 0.337 (0.338) | 0.618 (0.614) | 0.004 | yes |

## DECI

All candidates:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `deci_inmean_st500_s234_lr1_g500, threshold 0.56` | 0.429 (0.431) | 0.238 (0.225) | 0.571 (0.583) | 0.013 | yes |
| LowDim-N | `deci_steps500, threshold 0.57` | 0.444 (0.445) | 0.222 (0.226) | 0.567 (0.566) | 0.003 | yes |
| LowDim-P | `deci_steps500, threshold 0.49` | 0.484 (0.519) | 0.290 (0.258) | 0.608 (0.623) | 0.035 | no |
| LowDim-D | `deci_invae_st500_s6_lr1_g500, threshold 0.56` | 0.387 (0.405) | 0.129 (0.114) | 0.523 (0.527) | 0.018 | yes |
| MidDim-S | `deci_steps1000, threshold 0.23, cycles broken` | 0.449 (0.451) | 0.294 (0.286) | 0.606 (0.613) | 0.008 | yes |
| MidDim-D | `deci_steps2000, threshold 0.7` | 0.438 (0.448) | 0.302 (0.289) | 0.605 (0.596) | 0.013 | no |
| HigDim-S | `deci_invae_st3000_s234_lr1_g500_init-1.1_f64_at2500, threshold 0.8, cycles broken` | 0.358 (0.333) | 0.194 (0.176) | 0.562 (0.587) | 0.025 | yes |
| HigDim-D | `deci_invae_st3000_s234_lr1_g500_init-1.1_f64_at1500, threshold 0.31` | 0.354 (0.381) | 0.182 (0.155) | 0.559 (0.564) | 0.028 | no |
| MidDim-P | `deci_inmean_st1000_s234_lr1_g500, threshold 0.13` | 0.485 (0.487) | 0.324 (0.295) | 0.661 (0.678) | 0.029 | no |
| MidDim-C | `deci_inmean_st2000_s234_lr1_g500, threshold 0.63, cycles broken` | 0.525 (0.508) | 0.339 (0.353) | 0.645 (0.662) | 0.018 | yes |

Acyclic candidates only:

| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |
|---|---|---|---|---|---|---|
| LowDim-L | `deci_inmean_st500_s234_lr1_g500, threshold 0.56` | 0.429 (0.431) | 0.238 (0.225) | 0.571 (0.583) | 0.013 | yes |
| LowDim-N | `deci_steps500, threshold 0.57` | 0.444 (0.445) | 0.222 (0.226) | 0.567 (0.566) | 0.003 | yes |
| LowDim-P | `deci_steps500, threshold 0.37, cycles broken` | 0.537 (0.519) | 0.299 (0.258) | 0.617 (0.623) | 0.041 | yes |
| LowDim-D | `deci_invae_st500_s6_lr1_g500, threshold 0.56` | 0.387 (0.405) | 0.129 (0.114) | 0.523 (0.527) | 0.018 | yes |
| MidDim-S | `deci_steps1000, threshold 0.23, cycles broken` | 0.449 (0.451) | 0.294 (0.286) | 0.606 (0.613) | 0.008 | yes |
| MidDim-D | `deci_inmean_st2000_s234_lr1_g500, threshold 0.65, cycles broken` | 0.432 (0.448) | 0.309 (0.289) | 0.605 (0.596) | 0.020 | yes |
| HigDim-S | `deci_invae_st3000_s234_lr1_g500_init-1.1_f64_at2500, threshold 0.8, cycles broken` | 0.358 (0.333) | 0.194 (0.176) | 0.562 (0.587) | 0.025 | yes |
| HigDim-D | `deci_invae_st3000_s234_lr1_g500_init-1.1_f64_at1500, threshold 0.25, cycles broken` | 0.353 (0.381) | 0.186 (0.155) | 0.560 (0.564) | 0.031 | yes |
| MidDim-P | `deci_steps2000, threshold 0.55, cycles broken` | 0.519 (0.487) | 0.344 (0.295) | 0.628 (0.678) | 0.049 | yes |
| MidDim-C | `deci_inmean_st2000_s234_lr1_g500, threshold 0.63, cycles broken` | 0.525 (0.508) | 0.339 (0.353) | 0.645 (0.662) | 0.018 | yes |
