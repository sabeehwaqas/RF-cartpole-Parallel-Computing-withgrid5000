# PPO on CartPole-v1 with RLlib: single-node vs multi-node scaling

Course: Parallel Programming for the AI Era 2025-2026
Author: Muhammad Sabeeh Waqas
Who did what: <fill in: "I did everything individually" or list each person's contribution>

## 1. Goal

Deploy a reinforcement learning problem with RLlib (Ray) on Grid'5000, and measure how training performance changes with the number of parallel environment runners, first on a single node and then on two nodes.

## 2. Setup

- **Platform:** Grid'5000, Grenoble site, `dahu` cluster. Each node has 2x Intel Xeon Gold 6130 (64 hardware threads reported by `nproc`), 192 GB RAM, 10 Gb Ethernet. CPU only, no GPU.
- **Software:** Python 3.13, Ray 2.61.0 (RLlib new API stack), PyTorch 2.15.0, gymnasium 1.2.2.
- **Environment:** `CartPole-v1` (gymnasium).
- **Algorithm:** PPO with `lr=3e-4`, `gamma=0.99`, `train_batch_size_per_learner=4000`, `minibatch_size=128`, `num_epochs=10`, one learner.
- **Stop criterion:** training stops when the mean episode return reaches 475 (the maximum is 500), or after 100 iterations.
- **Code:** `ppo_cartpole.py` (training, one CSV per run), `analyze.py` (table and plots).

## 3. Method

- **Single node:** 1, 2, 4, 8, 16 and 32 env runners on one `dahu` node (a local Ray instance).
- **Two nodes:** a Ray cluster with one head node and one worker node (2 x 64 CPUs), with 16, 32 and 64 env runners. The script connects with `ray.init(address="auto")`.
- **Metrics:**
  - iterations needed to reach return 475
  - time to reach return 475 (`time_to_475_s`)
  - average seconds per iteration (`s_per_iter`)
  - environment steps per second (`env_steps_per_s` = 4000 x iterations / elapsed time)
- Each configuration was run **once**, without a fixed seed.
- The 64-runner cluster run was restarted once after an SSH disconnection killed the first attempt; the reported result comes from the restarted run (launched with `nohup`).

## 4. Results

| mode    | nodes | runners | iterations | time_to_475_s | s_per_iter | env_steps_per_s |
|:--------|------:|--------:|-----------:|--------------:|-----------:|----------------:|
| local   |     1 |       1 |         11 |          80.7 |       7.34 |             545 |
| local   |     1 |       2 |         10 |          55.7 |       5.57 |             719 |
| local   |     1 |       4 |         11 |          49.2 |       4.48 |             893 |
| local   |     1 |       8 |          7 |          26.8 |       3.83 |            1045 |
| local   |     1 |      16 |          9 |          33.8 |       3.75 |            1067 |
| local   |     1 |      32 |         12 |          42.5 |       3.54 |            1129 |
| cluster |     2 |      16 |         14 |          49.9 |       3.56 |            1122 |
| cluster |     2 |      32 |         10 |          34.4 |       3.44 |            1162 |
| cluster |     2 |      64 |         14 |          47.7 |       3.41 |            1173 |

Learning curves (mean return against elapsed time) for all configurations:

![Learning curves](learning_curves.png)

Seconds per iteration against the number of env runners:

![Seconds per iteration](time_per_iter.png)

Raw data: `results_*.csv` (one file per run), `summary.csv`, and the console logs `log_*.txt`.

## 5. Discussion

**1. Sampling scales sub-linearly and saturates at about 8 runners.**
Going from 1 to 8 env runners on one node reduced the time per iteration from 7.34 s to 3.83 s (a 1.9x speedup with 8x more runners) and raised throughput from 545 to 1045 env steps/s. Beyond 8 runners the gain almost disappears: 16 runners give 3.75 s per iteration and 32 runners 3.54 s, only 8% better than 8 runners. Each PPO iteration has a sampling phase, which parallelizes across runners, and a learning phase (10 epochs over a 4000-step batch) that runs on a single learner and does not get faster with more runners. By Amdahl's law, once sampling is a small part of the iteration, the learner step dominates and extra runners bring almost nothing.

**2. The second node barely helps.**
With the same number of runners, adding a node changes the time per iteration only slightly: 3.75 s to 3.56 s with 16 runners and 3.54 s to 3.44 s with 32 runners, a gain of about 3 to 5%, which is within what I would expect from run-to-run noise with a single run per configuration. Using 64 runners on two nodes (3.41 s per iteration) is only 4% faster than 32 runners on one node while using twice the hardware. CartPole steps are extremely cheap, so extra CPUs have almost nothing to speed up, and with two nodes the sample batches and the updated weights must also travel over the network. The cluster adds communication cost and removes almost no computation, so scaling stops. A heavier environment (for example LunarLander or an Atari game) or a larger network would move more of the time into sampling and make multi-node scaling more worthwhile.

**3. Time to target is dominated by RL variance, not by hardware.**
The number of iterations needed to reach a return of 475 varied between 7 and 14 with identical hyperparameters. For example, 8 local runners needed 7 iterations (26.8 s), whereas 16 cluster runners needed 14 (49.9 s). A separate test run with 1 runner took 8 iterations (62.8 s), against 11 iterations (80.7 s) in the reported run. This is why time to target is not monotonic in the number of runners, while seconds per iteration decreases smoothly. Seconds per iteration and env steps per second are the reliable metrics here; time to target should be read as indicative only.

**4. Limitations.**
- One run per configuration and no fixed seeds, so differences below roughly 5 to 10% should not be considered significant.
- CartPole is a very small problem, and the learner runs on CPU with a single learner.
- Only two nodes of the same cluster were used, over Ethernet; the results may differ for other networks, larger environments, GPU learners (`num_learners > 0`) or other batch sizes.

## 6. Conclusion

On CartPole-v1, PPO with RLlib benefits from parallel sampling up to about 8 env runners (iterations 1.9x faster, throughput about 2x higher), after which the serial learner update dominates. A second Grid'5000 node adds only a few percent (3.54 s to 3.41 s per iteration at best), because the environment is too cheap for extra samplers to matter and inter-node communication offsets their gains. Distributed sampling pays off for expensive environments, not for CartPole. A natural next step would be repeating the experiments with several seeds and a heavier environment.

## 7. How to reproduce

```bash
# on a Grid'5000 frontend (once)
python3 -m venv ~/rl-env && source ~/rl-env/bin/activate
pip install "ray[rllib]" torch gymnasium

# single node (inside a reserved node: oarsub -I -l nodes=1,walltime=1:30)
python ppo_cartpole.py <num_runners>

# two nodes (oarsub -I -l nodes=2,walltime=2:00)
ray start --head --port=6379                           # on node 1
ray start --address=<node1-hostname>:6379              # on node 2
python ppo_cartpole.py <num_runners> cluster           # on node 1
ray stop                                               # on both nodes when done

# analysis (on any machine with pandas, matplotlib, tabulate)
python analyze.py
```

Note: the Grenoble frontend CPU is too old for the NumPy build installed here, so all Python runs must be done on compute nodes.
