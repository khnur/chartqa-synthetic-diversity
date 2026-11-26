import os, subprocess
running = subprocess.run("pgrep -f '[r]un_queue.py'", shell=True, capture_output=True, text=True).stdout.split()
if running:
    print("queue already running", running)
else:
    if os.path.exists("/content/logs/queue.idle"):
        os.remove("/content/logs/queue.idle")
    p = subprocess.Popen(["python", "/content/run_queue.py"], cwd="/content", start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("queue launched", p.pid)
