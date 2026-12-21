import argparse, csv, os, time, ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True)            # "seeds" or "learners"
p.add_argument("--mode", default="local")         # local or cluster
p.add_argument("--runners", type=int, default=8)
p.add_argument("--learners", type=int, default=0) # 0 = learner in main process
p.add_argument("--cpus-per-learner", type=int, default=1)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--target", type=float, default=475)  # 0 = never stop early
p.add_argument("--batch", type=int, default=4000)    # GLOBAL batch size
p.add_argument("--minibatch", type=int, default=128)
p.add_argument("--big", action="store_true")         # 1024x1024 network
a = p.parse_args()

ray.init(address="auto") if a.mode == "cluster" else ray.init()

cfg = (
    PPOConfig()
    .environment("CartPole-v1")
    .env_runners(num_env_runners=a.runners)
    .debugging(seed=a.seed)
    .training(lr=3e-4, gamma=0.99,
              train_batch_size_per_learner=a.batch // max(1, a.learners),
              minibatch_size=a.minibatch, num_epochs=10)
)
if a.learners > 0:
    cfg = cfg.learners(num_learners=a.learners,
                       num_cpus_per_learner=a.cpus_per_learner)
if a.big:
    cfg = cfg.rl_module(model_config=DefaultModelConfig(fcnet_hiddens=[1024, 1024]))
algo = cfg.build_algo()

os.makedirs("results_extra", exist_ok=True)
tag = f"{a.exp}_{a.mode}_{a.runners}r_{a.learners}l_s{a.seed}"
with open(f"results_extra/{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["iter", "iter_s", "sampling_s", "learner_s", "return_mean"])
    for i in range(a.iters):
        t0 = time.time()
        res = algo.train()
        dt = time.time() - t0
        timers = res.get("timers", {})
        
        if i == 0:
            print("TIMER KEYS:", list(timers.keys()))
        samp = timers.get("env_runner_sampling_timer")
        learn = timers.get("learner_update_timer")
        ret = res["env_runners"].get("episode_return_mean")
        w.writerow([i, round(dt, 2), samp, learn, ret])
        f.flush()
        print(f"{tag} iter {i} total={dt:.1f}s sampling={samp} learner={learn} return={ret}")
        if a.target > 0 and ret is not None and ret >= a.target:
            break
print(f"{tag}: done")
algo.stop()
ray.shutdown()
