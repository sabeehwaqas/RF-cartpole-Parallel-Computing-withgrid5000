# PPO on CartPole-v1 with RLlib: scaling on one and two Grid'5000 nodes

Course: Parallel Programming for the AI Era 2025-2026
Author: Muhammad Sabeeh Waqas
Who did what: <fill in: "I did everything individually" or list each person's contribution>

## 1. Goal and setup

Train PPO on CartPole-v1 with RLlib (Ray) on Grid'5000 and measure how training speed changes with the number of parallel workers, on one node and on two nodes.

- **Platform:** Grid'5000, Grenoble, `dahu` nodes (2x Xeon Gold 6130, 64 hardware threads, 192 GB RAM, 10 Gb Ethernet). CPU only.
- **Software:** Python 3.13, Ray 2.61.0 (new API stack), PyTorch 2.15.0, gymnasium 1.2.2.
- **PPO settings:** lr 3e-4, gamma 0.99, batch 4000 steps, minibatch 128, 10 epochs, one learner. These are common starting values, not tuned, and are the same in all main runs.
- **Stop rule (main runs):** mean episode return >= 475 (maximum is 500).
- **Metrics:** seconds per iteration (main metric), env steps per second, iterations and time to reach 475.

## 2. Method

| Experiment          | What varies                                                  | Runs                      |
| :------------------ | :----------------------------------------------------------- | :------------------------ |
| Main (Section 3)    | 1 to 32 env runners on 1 node; 16, 32, 64 runners on 2 nodes | 1 run each, no fixed seed |
| Extra A (Section 4) | 8 and 32 runners on 1 node, 32 runners on 2 nodes            | 3 seeds each              |
| Extra B (Section 5) | 1 to 12 learners with a larger model                         | 3 seeds each              |

A two-node run uses a Ray cluster: one head node and one worker node (2 x 64 CPUs). The 64-runner main run was restarted once after an SSH disconnection and then launched with `nohup`. In Extra A and B the first iteration is excluded from the averages, because it includes warm-up. For the two-node runs of Extra A and B, `ray_status_session2.log` confirms that the cluster had 2 active nodes and 128 CPUs (`dahu-11` head, `dahu-14` worker).

## 3. Main results

| mode    | nodes | runners | iterations | time_to_475_s | s_per_iter | env_steps_per_s |
| :------ | ----: | ------: | ---------: | ------------: | ---------: | --------------: |
| local   |     1 |       1 |         11 |          80.7 |       7.34 |             545 |
| local   |     1 |       2 |         10 |          55.7 |       5.57 |             719 |
| local   |     1 |       4 |         11 |          49.2 |       4.48 |             893 |
| local   |     1 |       8 |          7 |          26.8 |       3.83 |            1045 |
| local   |     1 |      16 |          9 |          33.8 |       3.75 |            1067 |
| local   |     1 |      32 |         12 |          42.5 |       3.54 |            1129 |
| cluster |     2 |      16 |         14 |          49.9 |       3.56 |            1122 |
| cluster |     2 |      32 |         10 |          34.4 |       3.44 |            1162 |
| cluster |     2 |      64 |         14 |          47.7 |       3.41 |            1173 |

![Learning curves](learning_curves.png)
![Seconds per iteration](time_per_iter.png)

**Findings**

1. **More runners help, with diminishing returns.** From 1 to 8 runners the time per iteration falls from 7.34 s to 3.83 s (1.9x for 8x the runners). From 8 to 32 runners it only falls another 8%. Each iteration has a sampling phase, which parallelizes, and a learning phase (10 epochs over the batch) on a single learner, which does not. This is Amdahl's law.
2. **The second node gave no clear gain.** With the same number of runners, the difference is 3 to 5% (16 runners: 3.75 s vs 3.56 s; 32 runners: 3.54 s vs 3.44 s). Section 4 shows this is within noise. The only cluster run that necessarily needs both nodes is 64 runners (3.41 s, 4% faster than 32 local runners).
3. **Time to target is noisy.** The iterations needed to reach 475 vary between 7 and 14 with identical settings, so it does not order the configurations. Seconds per iteration is the reliable metric.

## 4. Extra A: three seeds

Mean ± standard deviation over seeds 1, 2, 3.

| config  | nodes | runners | s/iter      | sampling (s) | learner (s) | iterations to 475 | time to 475 (s) |
| :------ | ----: | ------: | :---------- | -----------: | ----------: | :---------------- | :-------------- |
| local   |     1 |       8 | 3.84 ± 0.07 |         0.71 |        3.10 | 9.0 ± 1.0         | 34.5 ± 4.0      |
| local   |     1 |      32 | 3.48 ± 0.09 |         0.49 |        3.06 | 12.7 ± 2.5        | 44.2 ± 8.9      |
| cluster |     2 |      32 | 3.48 ± 0.05 |         0.50 |        3.09 | 14.0 ± 4.0        | 48.8 ± 13.2     |

![Seconds per iteration, 3 seeds](seeds_s_per_iter.png)

- Going from 8 to 32 runners saves 9% per iteration. Sampling shrinks from 0.71 s to 0.49 s, but the learner stays at about 3.1 s. So the single learner is the bottleneck, and the profile shows it directly.
- Local and cluster runs with 32 runners are identical (3.48 s). The 3 to 5% "gain" in Section 3 was noise.
- Time to target has a standard deviation of 4 to 13 s, as large as the differences between configurations.

## 5. Extra B: distributed learners

Since the learner is the bottleneck, its work was split over several learners (data parallel: each learner processes part of the batch, then gradients are averaged between learners). To give the learners real work, the model was enlarged to two hidden layers of 1024 units, with a global batch of 24000 steps, minibatch 512, 16 env runners, 8 CPUs per learner, 6 iterations per run, 3 seeds. Up to 4 learners fit on one node next to the runners; 8 and 12 learners need the second node.

| mode    | nodes | learners | s/iter       | sampling (s) | learner (s) | learner speedup | total speedup |
| :------ | ----: | -------: | :----------- | -----------: | ----------: | --------------: | ------------: |
| local   |     1 |        1 | 10.18 ± 0.33 |         3.23 |        7.66 |            1.00 |          1.00 |
| local   |     1 |        2 | 8.43 ± 0.20  |         3.37 |        5.90 |            1.30 |          1.21 |
| local   |     1 |        4 | 6.39 ± 0.01  |         3.30 |        4.02 |            1.91 |          1.59 |
| cluster |     2 |        8 | 5.06 ± 0.04  |         3.23 |        2.45 |            3.13 |          2.01 |
| cluster |     2 |       12 | 4.94 ± 0.12  |         3.22 |        2.27 |            3.37 |          2.06 |

Speedups are relative to 1 learner.

![Learner scaling](learners_scaling.png)

- **Splitting the learner works, but sub-linearly.** On one node, 4 learners cut the learner time 1.9x. Gradient averaging and per-learner overhead keep the efficiency below 100%.
- **Here the second node helps.** 8 learners on two nodes make an iteration 2.0x faster than 1 learner and 21% faster than the best single-node setting (5.06 s vs 6.39 s). With a heavy learner there is enough work to be worth distributing, unlike CartPole in Section 4.
- **The bottleneck moves to sampling.** With the number of runners fixed, sampling stays at about 3.2 s. With 8 learners it is larger than the learner time, so 12 learners add only 2%.
- Each learner has 8 CPUs, so more learners also means more CPUs for learning. The speedup comes from using more cores in parallel, which is what data parallelism is for.

## 6. Limitations

- Main table: one run per configuration. Extra A and B: only 3 seeds, so standard deviations are rough.
- **Placement was not checked.** Ray tends to fill the head node first. With 16 or 32 runners, many or all runners may have run on the head node, so those two-node runs may differ little from single-node runs by construction. Only 64 runners (main) and 8 or 12 learners (Extra B) necessarily used both nodes.
- Extra B has no single-node run with 8 learners (it does not fit on 64 cores with 16 runners), so the network cost of the second node cannot be separated from the benefit of more cores.
- RLlib's sampling and learner timers are running averages and do not add up exactly to the iteration time, so `s_per_iter` is the primary metric.
- CartPole is a very small problem, everything runs on CPU, and the two nodes are of the same type on Ethernet.

## 7. Conclusion

On CartPole, PPO sampling scales up to about 8 env runners (1.9x faster iterations); beyond that the single learner dominates, and a second node adds nothing measurable. Distributing the learner removes this bottleneck: with a larger model, 8 learners on two nodes make iterations 2x faster than one learner, until sampling becomes the limit. A second node pays off only when the work is large enough to fill one node, and the part of the iteration that is the bottleneck is the one that must be scaled.

## 8. Files and how to reproduce

- `ppo_cartpole.py`, `analyze.py`: main experiments. `results_*.csv`, `log_*.txt`, `summary.csv`, `*.png`: their output.
- `ppo_exp.py`, `run_session1.sh`, `run_session2.sh`, `run_session2_auto.sh`, `analyze_extra.py`: Extra A and B. `results_extra/`, `summary_extra*.csv`: their output.

```bash
# environment (on a Grid'5000 frontend, once)
python3 -m venv ~/rl-env && source ~/rl-env/bin/activate
pip install "ray[rllib]" torch gymnasium

# main experiment (on a compute node): one node, or two with a Ray cluster
python ppo_cartpole.py <num_runners> [cluster]
python analyze.py

# extras
python ppo_exp.py --exp seeds --mode local --runners 8 --seed 1
python ppo_exp.py --exp learners --mode cluster --runners 16 --learners 8 \
  --cpus-per-learner 8 --batch 24000 --minibatch 512 --big --iters 6 --target 0 --seed 1
python analyze_extra.py

# Ray cluster: `ray start --head --port=6379` on node 1,
# `ray start --address=<head>:6379` on node 2, `ray stop` on both when done
```

The Grenoble frontend CPU is too old for the installed NumPy, so all Python runs must be done on compute nodes.
