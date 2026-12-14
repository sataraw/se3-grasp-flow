# Open points

After the first GraspMeanFlow-SG run (`results/train/graspmeanflow_full/sg`, 100k iterations from the
EquiGraspFlow checkpoint).

- **Flow-matching loss is noisy.** `loss_fm` falls on average (5.3 to 5.2) but jumps between iterations. The
  guided target `g u_t + (1 - g) u(null)` with g = 2 is noisy by construction; check whether a larger batch,
  the share of `h = 0` samples, or computing the term on every sample helps.
- **No learning-rate schedule.** Constant 1e-4 as in EquiGraspFlow, no warm-up or decay. The validation EMD at
  one step is flat after 10k iterations (0.364 to 0.353).
- **Grasp figures are hard to read.** `vis/grasps_iter_<n>.html` and the W&B panel: too many hands per object,
  no colour by quality, small scenes.
- **Five-step sampling got worse.** Validation EMD at 5 steps: 0.298 for the initial model, 0.369 after
  training. Check the multi-step sampler and the effect of the folded guidance.
- **W&B through the proxy.** Media files logged while the proxy is down are not uploaded when it returns;
  they had to be uploaded by hand after the run.
- **Still to run:** MuJoCo evaluation at friction 0.3 and 1; a run from scratch; seeding Open3D.
