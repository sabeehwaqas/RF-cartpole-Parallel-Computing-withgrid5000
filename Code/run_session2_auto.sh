#!/bin/bash
source ~/rl-env/bin/activate
cd ~/rl-cartpole

HEAD=$(hostname -f)
WORKER=$(uniq $OAR_NODEFILE | grep -v "$(hostname -s)" | head -1)
echo "head=$HEAD worker=$WORKER"

ray start --head --port=6379
ssh $WORKER "source ~/rl-env/bin/activate && ray start --address=$HEAD:6379"
sleep 30
ray status | tee ray_status_session2.log

bash run_session2.sh

ray stop
ssh $WORKER "source ~/rl-env/bin/activate && ray stop"
