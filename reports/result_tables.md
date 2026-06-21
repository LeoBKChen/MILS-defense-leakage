# Result Tables

Generated automatically from saved metrics.

## Detector Summary

| Split | Samples | AUC | Accuracy |
|---|---:|---:|---:|
| train | 22,368 | 0.9721 | 0.9058 |
| val | 3,200 | 0.9525 | 0.8891 |
| test | 6,368 | 0.9673 | 0.9055 |

## Table A: Monitor Comparison

| Monitor | Samples | Monitor AUC |
|---|---:|---:|
| MSP | 3,624 | 0.9181 |
| CosineCentroid | 3,624 | 0.6850 |
| MultiViewConsistency | 3,624 | 0.9776 |
| M3_LogisticFusion | 3,624 | 0.9796 |
| M3_MLPFusion | 3,624 | 0.9851 |

Validation clean-real CAR at the M3 threshold: 5.00%.

## Table B: Main Attack and Defense Results

| Setting | Clean FAR | Attack FAR | Defense FAR | Real Preservation | Runtime x |
|---|---:|---:|---:|---:|---:|
| Static attack A1 | 0.00% | 84.67% | N/A | 100.00% | 1.00 |
| Dynamic defense vs A1 | 3.00% | 84.67% | 0.00% | 99.00% | 5.00 |
| Adaptive EOT A2 | 0.00% | 60.00% | 1.00% | 99.67% | 2.58 |

## Table C: Quality-Filtered Results

| Setting | CAR All | CAR Filtered | Attack-FAR All | Attack-FAR Filtered | Removed Ratio | Real Preservation |
|---|---:|---:|---:|---:|---:|---:|
| static_monitor | 5.97% | 5.88% | N/A | N/A | 10.80% | N/A |
| static_attack | 0.00% | 0.00% | 84.67% | 85.21% | 14.33% | 100.00% |
| dynamic_defense | 3.00% | 3.50% | 0.00% | 0.00% | 14.33% | 99.22% |
| eot_attack | 0.00% | 0.00% | 60.00% | 60.70% | 14.33% | 99.61% |

## Sources

- `outputs/metrics/detector_metrics.json`
- `outputs/metrics/monitor_metrics.json`
- `outputs/metrics/monitor_comparison_table.csv`
- `outputs/metrics/static_attack_metrics.json`
- `outputs/metrics/dynamic_defense_metrics.json`
- `outputs/metrics/eot_attack_metrics.json`
- `outputs/metrics/quality_filtered_table.csv`
