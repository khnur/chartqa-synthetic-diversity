import os, subprocess
os.makedirs("/content/logs", exist_ok=True)
env = dict(os.environ, N_TABLES="150", BATCH="16", PYTHONUNBUFFERED="1")
cmd = ("cd /content && SKIP_CHARTQA=1 SYN_CONDS=heldout python colab_baseline_eval.py > logs/heldout.log 2>&1; "
       "python colab_lora_pilot.py > logs/pilot.log 2>&1; "
       "cd /content/out && zip -q -r /content/partial.zip . ; echo ALLDONE > /content/logs/done.flag")
p = subprocess.Popen(["bash", "-c", cmd], env=env, start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("launched pid", p.pid)
