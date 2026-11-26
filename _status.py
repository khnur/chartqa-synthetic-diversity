import glob, os, subprocess
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
print(sh("tail -n 6 /content/logs/queue.log 2>/dev/null"))
cur = sh("grep start /content/logs/queue.log 2>/dev/null | tail -1").split()
if cur:
    print("== current:", cur[-1]); print(sh("tail -n 4 /content/logs/%s.log" % cur[-1]))
print("DONE:", sorted(os.path.basename(p)[:-5] for p in glob.glob("/content/logs/*.done")))
print("FAILED:", sorted(os.path.basename(p)[:-7] for p in glob.glob("/content/logs/*.failed")))
print("IDLE" if os.path.exists("/content/logs/queue.idle") else "BUSY")
print("FINALS:", sorted(p.split("/")[-2] for p in glob.glob("/content/ckpt/*/final")))
print(sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"))
sh("cd /content && zip -q -r -FS results_eval.zip eval logs -x 'logs/llm.log' 2>/dev/null")
