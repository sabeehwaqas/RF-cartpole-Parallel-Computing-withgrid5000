#!/bin/bash
source ~/rl-env/bin/activate
cd ~/rl-cartpole
for s in 1 2 3; do
  for r in 8 32; do
    python ppo_exp.py --exp seeds --mode local --runners $r --seed $s
  done
done
for l in 1 2 4; do
  for s in 1 2 3; do
    python ppo_exp.py --exp learners --mode local --runners 16 --learners $l \
      --cpus-per-learner 8 --batch 24000 --minibatch 512 --big --iters 6 --target 0 --seed $s
  done
done
