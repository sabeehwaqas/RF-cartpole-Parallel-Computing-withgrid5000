import sys, time, csv, ray
from ray.rllib.algorithms.ppo import PPOConfig

num_runners = int(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "local"   # "local" or "cluster"
tag = f"{mode}_{num_runners}runners"

ray.init(address="auto") if mode == "cluster" else ray.init()

config = (
    PPOConfig()
    .environment("CartPole-v1")
    .env_runners(num_env_runners=num_runners)
    .training(lr=3e-4, gamma=0.99,
              train_batch_size_per_learner=4000,
              minibatch_size=128, num_epochs=10)
)
algo = config.build_algo()   # config.build() on older Ray

t0 = time.time()
with open(f"results_{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["iter", "elapsed_s", "return_mean"])
    for i in range(100):
        res = algo.train()
        ret = res["env_runners"]["episode_return_mean"]
        el = time.time() - t0
        w.writerow([i, round(el, 2), ret])
        f.flush()
        print(f"iter {i} return={ret} elapsed={el:.1f}s")
        if ret is not None and ret >= 475:
            break
print(f"{tag}: target reached in {time.time()-t0:.1f}s after {i+1} iterations")
algo.stop()
ray.shutdown()
