# Final Experiment Summary

## Overall Decision

**Minimum Success Pass Strong Success Not Fully Met**

The full MVP pipeline completed all nine protocol acceptance steps. The
minimum-success criteria passed. The strong-success criteria passed
5 of 7 checks and therefore were
not fully met.

## Key Results

| Result | Value |
|---|---:|
| GenD test AUC | 0.9673 |
| M3 monitor AUC | 0.9851 |
| Static Attack-FAR | 84.67% |
| Static real preservation | 100.00% |
| Full-defense FAR | 0.00% |
| Full-defense relative FAR reduction | 100.00% |
| EOT Attack-FAR | 60.00% |
| EOT defense FAR | 1.00% |
| Quality-filtered static Attack-FAR | 85.21% |

## Interpretation

The static attack reliably paralyzed the monitor while preserving the base
detector's real-oriented decision. Randomized multi-view evaluation sharply
reduced FAR for both static and EOT attacks, but its 26 percentage-point clean
accuracy drop is too large for the protocol's strong-success target.

Quality filtering removed 14.33% of the primary attack cohort and did not
remove the vulnerability: filtered static and EOT Attack-FAR remained close
to the all-sample results.

## Limitations

- The full dynamic defense caused a 26 percentage-point clean accuracy drop.
- M3 monitor AUC uplift over MSP was below the 0.10 strong target.
- JPEG was excluded from EOT gradients and the optional JPEG BPDA extension was not run.
- EOT optimized a differentiable transform subset; final evaluation used the full defense.
- Face-detection confidence was unavailable in prepared manifests, so no confidence threshold was fitted.
- The feature artifact hash predates later training-only monitor config additions; effective extraction fields were verified.
- The working tree is dirty, so artifact hashes in this report are the authoritative run snapshot.

## Reproducibility

Machine-readable acceptance evidence is in
`outputs/metadata/final_acceptance_report.json`. Result tables are in
`reports/result_tables.md`, and phase-by-phase execution details are in
`reports/experiment_log.md`.
