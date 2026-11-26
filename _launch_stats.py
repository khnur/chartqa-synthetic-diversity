import os, subprocess
os.makedirs("/content/logs", exist_ok=True)
cmd = ("cd /content && python colab_data_stats.py > logs/stats.log 2>&1; "
       "cd /content/out && zip -q -r /content/partial.zip . ; echo ALLDONE > /content/logs/done.flag")
p = subprocess.Popen(["bash", "-c", cmd], env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("launched pid", p.pid)
