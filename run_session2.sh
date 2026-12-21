#!/bin/bash
source ~/rl-env/bin/activate
cd ~/rl-cartpole
for s in 1 2 3; do
  python ppo_exp.py --exp seeds --mode cluster --runners 32 --seed $s
done
for l in 8 12; do
  for s in 1 2 3; do
    python ppo_exp.py --exp learners --mode cluster --runners 16 --learners $l \
      --cpus-per-learner 8 --batch 24000 --minibatch 512 --big --iters 6 --target 0 --seed $s
  done
done
