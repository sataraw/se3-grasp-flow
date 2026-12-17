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
- **Latency profiling on one GPU.** Compare GMF-SG and EquiGraspFlow head-to-head on the same GPU with a
  breakdown of `VNDGCNNEncoder` vs. the ODE sampling loop (current M3 vs. M2 latency tables come from two
  different hosts, RTX 5070 vs. RTX 5070 Ti).
- **Still to run:** a run from scratch (`--init-from none`); a run with `guidance = 1.0` to isolate the
  effect of folded CFG on multi-step EMD; seeding Open3D.

## Making the flow-matching loss readable (ideas, not decided)

- Fix the times, the noise and the split into `h = 0` and `h > 0` samples on the validation set, so that
  `val/loss_fm` is comparable between iterations.
- Also log the error against the unguided target `u_t`; it is comparable with EquiGraspFlow's loss and shows
  whether the base field degrades.
- Compute the flow-matching term on every sample of the batch instead of a quarter, which halves the noise of
  the estimate.
- Measure the floor of the loss, to know how far 5.2 is from it.

## First results (test split, friction 0.3)

EMD is lowest at one step (0.352), but MuJoCo success rises with the number of steps (41 % at one step, 86 % at
five, 92 % at ten): the one-step samples cover the distribution and collide more often. Check with a run at
guidance 1 and by selecting the checkpoint at more than one step.
