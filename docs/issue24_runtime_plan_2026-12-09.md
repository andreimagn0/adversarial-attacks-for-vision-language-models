# Course runner validation and run plan — December 9

Real A100 MIG 1g.10gb workflow ran 21:56:25–22:00:07 Pacific (3m42s). Qwen: 2 development questions × 8 defense conditions, PGD-20 epsilon 8/255. LLaVA: 2 development questions × 8 clean defense conditions. Both produced 16 unique rows, reused two cached PNGs, and wrote zero rows on restart. Raw rows, timings, cache metadata, and logs are in [evidence](evidence/issue24/2026-12-09/). These are integration tests, not estimates of population attack success. Qwen attack crafting was 12.14 and 12.40 seconds/image, peak allocated memory 7.94 GB. The final reconciled source is separately checked after merging concurrent #22 fixes.

## Runtime budget

Measured #18 crafting times/image: FGSM 0.55 s at each epsilon; BIM 1.11/2.87/5.63 s at epsilon 2/4/8; PGD-20 11.27/11.29/11.27 s. Use #23's slowest selected Qwen development inference median, 0.2155122 s, including defense. Eight selected conditions include the undefended baseline. Generate each nonadaptive attack once, then reuse across defenses.

| Qwen, 200 held-out questions | Raw estimate | With 25% margin |
|---|---:|---:|
| FGSM/BIM/PGD × epsilon 2/4/8 × 8 defenses, plus 8 clean conditions | 3.46 GPU hours | 4.33 GPU hours |
| Presentation minimum: PGD-20 at 8/255 × 8 defenses, plus 8 clean conditions | 0.82 GPU hours | 1.03 GPU hours |

Formula: N × [sum of crafting seconds across attacks + number of evaluated conditions × inference seconds]. Full grid: 200 × [45.09 + 80 × 0.2155122] / 3600. Minimum: 200 × [11.27 + 16 × 0.2155122] / 3600. Startup, CPU/disk variability and different answer lengths may exceed the margin. The new two-image smoke's slower crafting suggests budgeting up to roughly 1.2 hours for the minimum. These are estimates from development timing, not measured held-out completion times.

## Chosen execution plan and handoff

Prioritize the minimum held-out grid for #29/#30 before extending to three attacks and three budgets. Freeze #23 settings and fixed 200-question evaluation manifest; never choose settings from held-out results. Run background scripts with nohup, one model/config per 10 GB MIG slice; do not pool slices. A single slice runs jobs sequentially. Use independent slices only when their availability is confirmed.

Proposed owner allocation follows the existing tracks: Nitin maintains runner, frozen settings and defense-cost evidence; Aadi runs Qwen white-box grid (#18); Bona runs transfer generation/evaluation (#21/#22); Sam integrates adaptive BPDA/EOT (#27/#28) and coordinates final grids (#29/#30). This is a proposed handoff, not confirmation that anyone has started jobs or has another slice. Each member should record config hash, start time, observed throughput and ETA after the first 10 examples. Resume the same output directory; do not change config mid-run.

The course backend currently supports clean Qwen/LLaVA and nonadaptive Qwen FGSM/BIM/PGD. It rejects adaptive configurations explicitly. Generic runner orchestration supports per-defense regeneration, but real BPDA/EOT backend integration remains #27/#28; do not mark adaptive research finished or estimate EOT from unmeasured timings. No new 200-question full grid has been launched by this ticket.

Final reconciled source passed the full 388-test suite (6 skipped), followed by the real GPU workflow at 22:02:27–22:05:05 Pacific. Qwen PGD again produced 16 rows and resumed with zero additions. [Final integration evidence](evidence/issue24/final-integration-2026-12-09/).

Current-main compatibility: 413 tests passed (6 skipped); real GPU workflow completed 22:10:48–22:12:32 Pacific, with 16 Qwen PGD/defense rows and zero additions on restart. [Evidence](evidence/issue24/main-compatible-2026-12-09/).
