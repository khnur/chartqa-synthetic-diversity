import os, subprocess, shutil
shutil.rmtree("/content/llm", ignore_errors=True)
os.makedirs("/content/logs", exist_ok=True)
for f in ("/content/logs/llm.done",):
    if os.path.exists(f): os.remove(f)
env = dict(os.environ, PYTHONUNBUFFERED="1", N_TRAIN="2000", N_VAL="100", N_TEST="300")
env.pop("SMOKE", None)
p = subprocess.Popen(["bash", "-c", "cd /content && python llm_datagen.py > logs/llm.log 2>&1; cd /content && zip -q -r llm.zip llm; echo DONE > logs/llm.done"],
                     env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("launched full run", p.pid)
