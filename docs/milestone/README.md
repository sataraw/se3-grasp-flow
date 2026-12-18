# Milestone presentation: Generative Networks for Robot Grasping

ADLR WS 2026/27, team 20, topic 4. Georgii Fatakhov and Awar Satar, 17 December 2026.

[![All 16 slides](preview.jpg)](milestone-slides-20.pdf)

| File | What it is |
|---|---|
| [`milestone-slides-20.pdf`](milestone-slides-20.pdf) | The deck as presented (16 slides: 11 talk, 1 Q&A, 4 appendix) |
| [`milestone-slides-20.pptx`](milestone-slides-20.pptx) | Editable source, with the embedded MuJoCo video on slide 9 |
| [`speaker-notes.md`](speaker-notes.md) | Talking points per slide and a Q&A sheet with the backup slide for each question |
| [`speaker-notes-phone.pdf`](speaker-notes-phone.pdf) | The same notes, laid out to read on a phone |
| [`figures/`](figures) | Source images and video used in the slides |

Format: an 8-minute talk followed by 5 minutes of questions.

## Slides

| # | Title | Speaker |
|---:|---|---|
| 1 | Milestone Presentation: Generative Networks for Robot Grasping | Awar |
| 2 | Objective: given an object as a point cloud, find "good" grasps | Awar |
| 3 | Data and performance metrics | Awar |
| 4 | Overview of grasp generation methods | Awar |
| 5 | "EquiGraspFlow" network structure | Awar |
| 6 | GraspMeanFlow attempts to learn the jump directly | Awar |
| 7 | How we train GraspMeanFlow-SG (M3) | Georgii |
| 8 | Quantitative results: coverage, success and latency | Georgii |
| 9 | Physical evaluation in MuJoCo (1-step demo) | Georgii |
| 10 | Qualitative grasps and the EMD paradox | Georgii |
| 11 | Key takeaways and next steps (M4–M6) | Georgii |
| 12 | Questions? | both |
| 13 | Appendix A: training dynamics (100k iterations) | Q&A |
| 14 | Appendix B: per-category and friction results | Q&A |
| 15 | Appendix C: MuJoCo calibration and latency | Q&A |
| 16 | Appendix D: architecture and equivariant lifting | Q&A |

## Headline numbers

GMF-SG is our reimplementation of GraspMeanFlow-SG, warm-started from EquiGraspFlow (EGF). Tested on 83 unseen
objects in 3 rotations, with MuJoCo friction μ = 0.3. At that friction, ground-truth grasps succeed 94.1 % of
the time and random grasps 0.1 %.

| NFE | EMD, GMF-SG | EMD, EGF | MuJoCo success, GMF-SG | MuJoCo success, EGF | Latency, GMF-SG | Latency, EGF |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.352** | 0.781 | 41.3 % | 0.3 % | 37.3 ms | 36.0 ms |
| 2 | 0.368 | 0.421 | 66.2 % | 9.5 % | 38.0 ms | 37.2 ms |
| 5 | 0.377 | 0.419 | **86.3 %** | 57.1 % | 39.9 ms | 40.8 ms |
| 10 | 0.372 | 0.389 | 92.0 % | 90.5 % | 43.1 ms | 46.8 ms |
| 20 | 0.368 | 0.377 | 93.4 % | 93.0 % | 49.3 ms | 58.5 ms |

Latency is for one grasp, with both models timed back-to-back on the same RTX 5070. About 34.4 ms of it is
the point-cloud encoder, which runs once per object. Each extra step costs 0.63 ms for GMF-SG (one network
pass) and 1.19 ms for EGF (two passes, because of classifier-free guidance).

The raw outputs and the full tables are in [`../m3_results`](../m3_results/README.md).

## Figures

| File | Slide |
|---|---|
| `slide7_training_flow.png`, `slide7_gmf_training.png`, `slide7_mujoco_timeline.png` | 7 |
| `slide8_three_panels.png`, `slide8_latency_bar.png`, `m3_comparison_clean.png` | 8 |
| `gmf_one_step_grasps_v2.mp4`, `video_poster_mug.png`, `mujoco_1step_grid2x2.png`, `mujoco_1step_strip.png` | 9, 12 |
| `matched_grasps_clean.png`, `matched_grasps_comparison.png` | 10 |
| `slide11_roadmap.png` | 11 |
| `appendix_a_training.png` … `appendix_d_architecture.png` | 13–16 |
