# Speaker Notes & Q&A Cheat Sheet — Milestone Presentation (Team 20, Topic 4)

> **Presentation files:** `milestone-slides-20.pptx` · `milestone-slides-20.pdf`
> **Format:** **8:00 strict talk limit** (~4:00 Awar on Slides 1–6, ~4:00 Georgii on Slides 7–11) + **5:00 Q&A** (Slide 12 + Appendix Slides 13–16).
> **Delivery rule:** Do **not** read from a script — use the 3–4 anchor bullets per slide and speak in your own words.

---

## Part 1 — Awar Satar (Slides 1–6, ~4:00)

- **Slide 1** — Milestone Presentation: Generative Networks for Robot Grasping
- **Slide 2** — Objective: Given an object as a point cloud, find "good" grasps
- **Slide 3** — Data and performance metrics
- **Slide 4** — Overview of Grasp Generation Methods
- **Slide 5** — "EquiGraspFlow" Network Structure
- **Slide 6** — GraspMeanFlow attempts to learn the jump directly *(smooth handoff into Slide 7: same VN network + one input `h` for jump length)*

---

## Part 2 — Georgii Fatakhov (Slides 7–11, ~4:00)

### Slide 7 — How we train GraspMeanFlow-SG (M3) *(~0:50)*

- **Architecture vs. checkpoint (state clearly upfront):** We keep the **exact same SE(3)-equivariant `VN-DGCNN + VN-MLP` architecture** from EquiGraspFlow, adding only one scalar input channel for jump length `h` (`+512` zero-initialized weights, `+0.08%` params). Warm-starting from the EquiGraspFlow checkpoint is therefore exact at iteration 0.
- **Two-term loss per batch (no expensive JVP):**
  - **25% at `h = 0` (Boundary Flow Matching):** anchors average velocity to instantaneous flow, with classifier-free guidance (`g = 2.0`) **folded into the training target** — so sampling needs only **1 network pass per step** (vs. `2×` in EquiGraspFlow).
  - **75% at `h > 0` (Semigroup Consistency):** one direct jump over `[t, r]` matches the stop-gradient composition of two shorter sub-jumps through `m` on $SO(3) \times \mathbb{R}^3$.
- **Training run:** 100k iterations (~9 h on RTX 5070), Adam `lr = 1e-4`, batch of 4 objects, `EMA 0.999` at inference, `SO(3)` equivariance verified to `< 1e-9`.

---

### Slide 8 — Quantitative results: coverage, success & latency *(~1:00)*

- **Setup:** 4-category ACRONYM test split (`83` held-out test objects × `3` rotations; `Laptop, Mug, Bowl, Pencil`).
- **Headline takeaway (Quality):** **Five sampling steps lift MuJoCo grasp success from `41.3%` to `86.3%` at an additional cost of just `+2.6 ms`**, whereas EquiGraspFlow reaches `0.3%` at 1 step and `57.1%` at 5 steps. At 10–20 steps, GMF-SG approaches ground-truth performance (`92.0–93.4%` vs. `94.1%`).
- **Coverage (EMD):** At `NFE = 1`, GMF-SG reaches `0.352` EMD (vs. `0.781` for EGF, and below the paper's `0.418`, likely aided by warm-starting).
- **Latency (same RTX 5070):** The `VN-DGCNN` point-cloud encoder takes a fixed **`34.4 ms`** once per object and dominates total latency. Each extra sampling step adds only **`0.63 ms`** for GMF-SG (1 pass: `37.3 → 49.3 ms`) vs. **`1.19 ms`** for EquiGraspFlow (`2×` CFG: `36.0 → 58.5 ms`, `~1.9×` more expensive per step).

---

### Slide 9 — Physical evaluation in MuJoCo (1-step demo) *(~0:45)*

- **Video demo (left):** Live MuJoCo replay of **1-step (`NFE = 1`)** GMF-SG grasps on held-out test objects across all 4 categories (`Mug, Laptop, Bowl, Pencil`).
- **4-step physical protocol we built in M2 (replacing deprecated Isaac Gym):**
  1. **CoACD convex decomposition** (`threshold = 0.05`) preserves concave geometry (`~33` parts/mug or bowl, `4`/laptop, `1`/pencil).
  2. **Pre-physics filter (`t = 0`):** open-hand penetration `> 1 mm` or empty closing region between fingertip pads immediately marks the grasp as **failed** (no physics stepped).
  3. **Finger closure (`0.8 s`):** `40 N/finger` with **gravity OFF** (object floats, matching ACRONYM / Isaac Gym).
  4. **Gravity ON (`-9.81 m/s²`) → Lift `15 cm` & Hold `1.0 s`:** **Success iff `Δz > 7.5 cm` AND both fingers still in contact.**
- **Calibration:** At `μ = 0.3`, ground-truth grasps succeed at **`94.1%`** and random grasps at **`0.1%`**.

---

### Slide 10 — Qualitative grasps & the EMD paradox *(~0:50)*

- **Visual check (left):** 1:1 EMD-matched `Generated vs. Ground Truth` pairs on held-out `Mug` and `Laptop` test objects (`NFE = 1` vs. `NFE = 5`).
  - At **1 step**, red colliding grasps sit close to their green GT partner in pose distance, yet penetrate the mesh by `~10–12 mm` (failing MuJoCo's `1 mm` check).
  - By **5 steps**, blue grasps refine cleanly onto rims, handles, and lid/base edges (`Laptop` reaches `98%` success, `1%` collisions).
- **Unexpected finding (`NFE 1 → 5` across test split):** Collisions drop `43.3% → 7.6%` and MuJoCo success jumps `41.3% → 86.3%`, **yet EMD worsens (`0.352 → 0.377`)**.
- **Two explanations (distinguish established fact vs. hypothesis):**
  1. **Established:** EMD measures $SE(3)$ pose distance only and does not check object collision geometry directly.
  2. **Hypothesis (to test):** Folded CFG (`g = 2.0`) may sharpen multi-step trajectories into cleaner, narrower modes with slightly lower coverage (indirect clue: validation 5-step EMD drifted `0.298 → 0.376` during training). We will verify this with a controlled `g = 1.0` ablation.

---

### Slide 11 — Key takeaways & next steps (M4–M6) *(~0:35)*

- **Progress & proposal status:** M1–M3 are done. Our empirical takeaway is that **few-step SE(3) equivariant grasping works** (`86.3%` at 5 steps, `+2.6 ms`). The proposal hypothesis and scope are unchanged (only deviation: warm-starting M3 from EquiGraspFlow).
- **Three prioritized next steps:**
  1. **Eval & training diagnostics:** Run controlled `guidance = 1.0` and from-scratch ablations to test the EMD hypothesis, and seed Open3D so evaluations share strictly paired point clouds.
  2. **Cloud scale-up & sampler (M4–M5 from proposal):** Move sweeps to Google Cloud VM, add an LR schedule, and test the **endpoint sampler** (exponential $SO(3)$ schedule) to push few-step success higher at **`NFE = 5`**.
  3. **Research extension (M6, open to decide with Dominik):** Collision-aware few-step sampling, or proposal options (part/language-conditioned grasping or QDGset data).
- **Close (advance to Slide 12):** "Thank you — happy to take your questions."

---

## Slide 12 — Questions? & 5-Minute Q&A Cheat Sheet

| Likely question | Crisp answer + backup slide |
|---|---|
| **1. Why did latency barely grow with NFE, and how was it measured?** *(Appendix C, Slide 15)* | Timed back-to-back on the same **RTX 5070** (`1` cloud of `1024` pts, `1` grasp, `torch.cuda.synchronize()`, `5` warm-up calls, median of `30` runs). The `VN-DGCNN` encoder takes a fixed **`34.4 ms`** outside the loop (`~92%` of 1-step time). Each step adds **`0.63 ms`** for GMF-SG (1 pass: `37.3 → 49.3 ms`) vs. **`1.19 ms`** for EGF (`2×` CFG: `36.0 → 58.5 ms`). For a 300-grasp batch (`3 × 100`), cost amortizes to **`0.41–0.46 ms/grasp`**. Earlier `NFE = 1` noise (`39.6` vs `37.3 ms`) came from a short 3-call warm-up, and the earlier steep EGF `38 → 116 ms` curve was from a different GPU (RTX 5070 Ti). |
| **2. Is gravity enabled in MuJoCo?** *(Slide 9)* | **Yes** (`-9.81 m/s²` along world `-z`), in two phases: OFF during the `0.8 s` finger closure so the free-floating object doesn't fall before contact (matching ACRONYM / Isaac Gym), then ON before settle (`0.2 s`), `15 cm` lift (`1.0 s`), and hold (`1.0 s`). |
| **3. What happens if a grasp spawns in collision with the object?** *(Slide 9)* | Checked pre-physics at `t = 0` via `mj_forward`: open-hand penetration `> 1 mm` (or empty closing volume between fingertip pads) immediately marks `success = False` and **skips physics** (`simulate_colliding = False`) so we don't measure solver push-out. Passing `t = 0` is necessary, not sufficient — success is only granted after the full lift-and-hold test. |
| **4. How are MuJoCo collision shapes generated?** *(Slide 9, Appendix B)* | **CoACD convex decomposition** (`threshold = 0.05`, cached per mesh) — **not** a single convex hull. Preserves concavities (`~33` parts/mug or bowl, `4`/laptop, `1`/pencil). The Panda hand uses MuJoCo Menagerie collision meshes + fingertip box pads. |
| **5. Is GMF-SG a new architecture or the same checkpoint? How is `h` injected?** *(Slide 7, Appendix D — Slide 16)* | Same `VN-DGCNN` encoder (`0.19M`) + same `VN-MLP` head (`0.44M`). EquiGraspFlow lifts scalar `t` via `t · d` using an equivariant 3D direction `d = VNLinear([z, T]) ∈ ℝ^(1×3)`. GMF-SG reuses the **same `d`** to append `h · d` (`346 → 347` vector channels), adding `+512` zero-init weights (`256` in `map_to_feat` + `256` in `map_to_dir` of the first `VNLinearLeakyReLU`, `+0.08%`). Warm-started from EGF weights; only the objective (average velocity, 25% FM folded CFG + 75% semigroup) and `EMA 0.999` differ. |
| **6. Why does EMD worsen at `NFE > 1` while MuJoCo success rises?** *(Slide 10, Appendix A)* | Two parts: (1) **Established:** EMD compares $SE(3)$ pose distributions only and does not check mesh collisions. (2) **Hypothesis:** folded CFG (`g = 2.0`) may sharpen multi-step samples into cleaner, narrower modes (val 5-step EMD shifted `0.298 → 0.376` over training); we have not yet isolated CFG from training changes and will verify with a `g = 1.0` ablation. |
| **7. Why `μ = 0.3` instead of `1.0` in MuJoCo?** *(Appendix B & C, Slides 14–15)* | Calibrated in M2 against ACRONYM FleX labels: selection rule = highest balanced accuracy with labelled-success pass rate `S ≥ 95%` selects `μ = 0.3` (`S = 95.3%`, `F = 33.6%`, `BA = 80.9%`; held-out `BA = 80.7%` vs. `68.0%` at `μ = 1.0`). Evaluating at `μ = 1.0` shifts all curves up by `+3–6 pp` without changing model rankings. |
| **8. Why does the endpoint sampler target `NFE = 5` and not `NFE = 1`?** *(Slide 11)* | Changing the intermediate step schedule (exponential $SO(3)$ spacing) only affects multi-step trajectories (`NFE > 1`, matching M5 in our proposal for `NFE = 5`); 1-step collisions have no intermediate points and must be addressed via training (LR schedule, guidance ablation) or collision-aware objectives. |

---

## Appendix Slides (13–16) — Quick Reference During Q&A

- **Slide 13 — Appendix A: Training dynamics (100k iters):** `loss_sg` converges smoothly `0.042 → 0.0056` (train & val aligned); `loss_fm` stays noisy around `~5.2` due to folded CFG (`g = 2.0`); 1-step val EMD drops `0.641 → 0.352` (selected checkpoint at iter 90k), while 5-step val EMD drifts `0.298 → 0.376`.
- **Slide 14 — Appendix B: Per-category & friction results:** Concave `Mug` (33 CoACD parts) drives 1-step failures (`23%` success, `65%` collisions) and jumps to `77%` (`17%` collisions) at `NFE = 5`; `Pencil / Bowl / Laptop` reach `89–93%` by `NFE = 5`. Model ranking is identical at `μ = 0.3` and `μ = 1.0`.
- **Slide 15 — Appendix C: MuJoCo calibration & latency:** Full M2 friction sweep (`μ = 0.2..1.0`) showing `S`, `BA`, `F` and selection of `μ = 0.3`; full controlled RTX 5070 single-grasp & 300-grasp batch latency curves for GMF-SG vs. EquiGraspFlow.
- **Slide 16 — Appendix D: Architecture & equivariant lifting:** EquiGraspFlow Fig. 4 diagram showing `VN-DGCNN`, `Lifting layer*` (`t · d`), and `VN-MLP`, plus how GMF-SG appends `h · d` (`346 → 347` vector channels, `+512` zero-init weights in `VNLinearLeakyReLU`, `SO(3)` equivariance `< 1e-9`).
