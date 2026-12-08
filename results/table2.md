# Table 2 (scalability)

| p | read-out | seeds | Adj F1 | Orient F1 | Path F1 (graph) | Path F1 (PSS>=0.15) | Path F1 (PSS>=0.05) | paper Adj | paper Orient | paper Path |
|---|---|---|---|---|---|---|---|---|---|---|
| 500 | fixed_tau | 9 | 0.216 (0.009) | 0.102 (0.003) | 0.000 (0.000) |  |  | 0.603 (0.044) | 0.541 (0.051) | 0.587 (0.047) |
| 500 | oracle_tau | 9 | 0.013 (0.000) | 0.001 (0.000) | 0.000 (0.000) |  |  | 0.603 (0.044) | 0.541 (0.051) | 0.587 (0.047) |
| 500 | transposed_fixed_tau | 9 | 0.216 (0.009) | 0.113 (0.006) |  |  |  | 0.603 (0.044) | 0.541 (0.051) | 0.587 (0.047) |
| 1000 | fixed_tau | 2 | 0.284 (0.044) | 0.134 (0.017) | 0.000 (0.000) |  |  | 0.548 (0.058) | 0.479 (0.066) | 0.521 (0.062) |
| 1000 | oracle_tau | 2 | 0.006 (0.000) | 0.000 (0.000) | 0.000 (0.000) |  |  | 0.548 (0.058) | 0.479 (0.066) | 0.521 (0.062) |
| 1000 | transposed_fixed_tau | 2 | 0.284 (0.044) | 0.149 (0.027) |  |  |  | 0.548 (0.058) | 0.479 (0.066) | 0.521 (0.062) |
| 2000 | (not run) | 0 |  |  |  |  |  | 0.467 (0.074) | 0.401 (0.083) | 0.429 (0.079) |

### Datasets without a result

- T2-p500_s3: step 2 stopped with a NaN/Inf loss at epoch 994 and wrote no graph
- T2-p1000_s3: step 2 process was terminated (SIGTERM, not by our scripts) at epoch 602 of 1000
- T2-p1000_s4: step 2 process was terminated (SIGTERM, not by our scripts) at epoch 860 of 1000
- p = 1000: 6 dataset(s) generated but not run
- p = 2000: 10 dataset(s) generated but not run