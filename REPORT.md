# PPO on CartPole-v1 with RLlib: scaling on one and two Grid5000 nodes

Course: Parallel Programming for the AI Era 2025-2026
Done by: Muhammad Sabeeh Waqas

## 1. Goal and setup

This project trains PPO on CartPole-v1 using RLlib (Ray) on Grid5000. The goal is to see how training speed changes with more parallel workers, first on one node and then on two.

- **Platform:** Grid5000, Grenoble, `dahu` nodes, CPU only.
- **Software:** Python 3.13, Ray 2.61.0, PyTorch 2.15.0, gymnasium 1.2.2.
- **PPO settings:** `lr 3e-4`, `gamma 0.99`, `batch 4000` steps, `minibatch 128`, `10 epochs`, one learner. These are common starting values, not tuned, and kept the same in all main runs.
- **Stop rule (main runs):** mean episode return >= 475 (the maximum is 500).
- **Metrics:** seconds per iteration (the main one), env steps per second, and the iterations and time needed to reach 475.

## 2. Method

| Experiment          | What varies                                                  | Runs                      |
| :------------------ | :----------------------------------------------------------- | :------------------------ |
| Main (Section 3)    | 1 to 32 env runners on 1 node; 16, 32, 64 runners on 2 nodes | 1 run each, no fixed seed |
| Extra A (Section 4) | 8 and 32 runners on 1 node, 32 runners on 2 nodes            | 3 seeds each              |
| Extra B (Section 5) | 1 to 12 learners with a larger model                         | 3 seeds each              |

The two node runs use a Ray cluster with one head node and one worker node (2 x 64 CPUs). In Extra A and B the first iteration is left out of the averages because it includes warm up. `ray_status_session2.log` confirms that the cluster had 2 active nodes and 128 CPUs for these runs (`dahu-11` as head, `dahu-14` as worker).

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

**Observations**

1. **Adding runners helps, but less and less.** Going from 1 to 8 runners brings an iteration down from 7.34 s to 3.83 s, which is only 1.9x faster for 8x the runners. Going from 8 to 32 saves just another 8%. The reason is that an iteration has two parts. Sampling runs in parallel, but learning (10 epochs over the batch) happens on a single learner and does not.
2. **The second node gave no clear gain.** With the same number of runners the difference is only 3 to 5% (3.75 s vs 3.56 s for 16 runners, 3.54 s vs 3.44 s for 32). Section 4 suggests this is just noise. The only run here that had to use both nodes is the one with 64 runners (3.41 s, 4% faster than 32 local runners).
3. **Time to target is very noisy.** With identical settings, reaching 475 took anywhere from 7 to 14 iterations, so it can't be used to rank the configurations. Seconds per iteration is more reliable.

## 4. Extra A: three seeds

Since one run per setting is not much, some were repeated with seeds 1, 2 and 3. The table shows mean ± standard deviation.

| config  | nodes | runners | s/iter      | sampling (s) | learner (s) | iterations to 475 | time to 475 (s) |
| :------ | ----: | ------: | :---------- | -----------: | ----------: | :---------------- | :-------------- |
| local   |     1 |       8 | 3.84 ± 0.07 |         0.71 |        3.10 | 9.0 ± 1.0         | 34.5 ± 4.0      |
| local   |     1 |      32 | 3.48 ± 0.09 |         0.49 |        3.06 | 12.7 ± 2.5        | 44.2 ± 8.9      |
| cluster |     2 |      32 | 3.48 ± 0.05 |         0.50 |        3.09 | 14.0 ± 4.0        | 48.8 ± 13.2     |

![Seconds per iteration, 3 seeds](seeds_s_per_iter.png)

- Using 32 runners instead of 8 saves 9% per iteration. Sampling drops from 0.71 s to 0.49 s, but the learner stays around 3.1 s. This shows directly that the single learner is the bottleneck.
- With 32 runners, local and cluster give the same time (3.48 s), so the small "gain" in Section 3 was noise.
- The standard deviation of time to target is 4 to 13 s, about as big as the differences between configurations.

## 5. Extra B: distributed learners

Because the learner was the slow part, its work was split across several learners. This is data parallelism: each learner processes part of the batch and the gradients are then averaged. To give them enough work, the model was made bigger (two hidden layers of 1024 units), with a global batch of 24000 steps, minibatch 512, 16 env runners and 8 CPUs per learner. Each run has 6 iterations, with 3 seeds. Up to 4 learners fit on one node next to the runners, while 8 and 12 need the second node.

| mode    | nodes | learners | s/iter       | sampling (s) | learner (s) | learner speedup | total speedup |
| :------ | ----: | -------: | :----------- | -----------: | ----------: | --------------: | ------------: |
| local   |     1 |        1 | 10.18 ± 0.33 |         3.23 |        7.66 |            1.00 |          1.00 |
| local   |     1 |        2 | 8.43 ± 0.20  |         3.37 |        5.90 |            1.30 |          1.21 |
| local   |     1 |        4 | 6.39 ± 0.01  |         3.30 |        4.02 |            1.91 |          1.59 |
| cluster |     2 |        8 | 5.06 ± 0.04  |         3.23 |        2.45 |            3.13 |          2.01 |
| cluster |     2 |       12 | 4.94 ± 0.12  |         3.22 |        2.27 |            3.37 |          2.06 |

Speedups are compared to 1 learner.

![Learner scaling](learners_scaling.png)

- **Splitting the learner works, but not linearly.** On one node, 4 learners make the learner step 1.9x faster. Gradient averaging and the overhead of each learner keep it well below 4x.
- **This time the second node is useful.** With 8 learners on two nodes, an iteration is 2.0x faster than with 1 learner, and 21% faster than the best single node setting (5.06 s vs 6.39 s). The learner is now heavy enough to be worth distributing, which was not the case in Section 4.
- **Sampling becomes the new limit.** The number of runners was fixed, so sampling stays near 3.2 s. At 8 learners it already takes longer than learning, which is why going to 12 only adds 2%.
- Each learner gets 8 CPUs, so adding learners also adds CPUs for learning. The speedup comes from using more cores at once, which is the point of data parallelism.

## 6. Limitations

- The main table has only one run per configuration, and Extra A and B have only 3 seeds, so the standard deviations are rough.
- **Placement was not checked.** Ray tends to fill the head node first. With 16 or 32 runners, many or even all of them may have been on the head node, so those two node runs might not differ much from single node ones. Only 64 runners (main) and 8 or 12 learners (Extra B) definitely used both nodes.
- There is no single node run with 8 learners (it does not fit on 64 cores with 16 runners), so the network cost of the second node can't be separated from the benefit of having more cores.
- RLlib's sampling and learner timers are running averages and don't add up exactly to the iteration time. This is why `s_per_iter` is used as the main metric.
- CartPole is a very small problem, everything runs on CPU, and both nodes are the same type, connected over Ethernet.

## 7. Conclusion

For CartPole, adding env runners helps up to about 8 (1.9x faster iterations). After that the single learner takes most of the time, and a second node gave no measurable benefit. Distributing the learner fixes this: with the larger model, 8 learners on two nodes were 2x faster than one, until sampling became the limit. Overall, a second node only pays off when there is enough work to fill the first one, and the part to scale is the one that is actually the bottleneck.

## 8. Files and how to reproduce

- `ppo_cartpole.py`, `analyze.py`: main experiments. `results_*.csv`, `log_*.txt`, `summary.csv`, `*.png` are their output.
- `ppo_exp.py`, `run_session1.sh`, `run_session2.sh`, `run_session2_auto.sh`, `analyze_extra.py`: Extra A and B. `results_extra/` and `summary_extra*.csv` are their output.

```bash
# environment (on a Grid5000 frontend, once)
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

Disclamer: following help was taken from claude sonnet 5.5:

1. The boilerplate code for ppo*cartpole.py, ppo_exp.py, run_session\*.sh, analyze*\*.py are generated from AI.
2. The issued faced while executing e.g. waiting for reservation script, help was taken from AI.
3. Report was rechecked with AI. (only if analysis makes sense as per data)

Report, the design choices and executing the experiment was solely done by myself (with the help of google search and course material.)
