# VM setup for the accuracy-push runs (jobs_push.json): unpack the bundle, put the Llama data and the
# control adapter in place, install the demo's peft pin, then launch run_queue.py detached.
import os, shutil, subprocess, zipfile
os.chdir("/content")
zipfile.ZipFile("/content/push_bundle.zip").extractall("/content")
os.makedirs("/content/llm", exist_ok=True)
for s in ("train", "val", "test"):
    shutil.copy("/content/llm_data/%s.json" % s, "/content/llm/%s.json" % s)
zipfile.ZipFile("/content/adapter.zip").extractall("/content/ctrl")          # diverse_s0, for the rebuild check
shutil.copy("/content/jobs_push.json", "/content/jobs.json")
subprocess.run("pip install -q peft==0.21.2; pip uninstall -y -q torchao", shell=True)
print(subprocess.run("python -c 'import peft, transformers, torch; print(peft.__version__, transformers.__version__, "
                     "torch.__version__, torch.cuda.get_device_name(0))'", shell=True, capture_output=True, text=True).stdout)
exec(open("/content/_launch_queue.py").read())
