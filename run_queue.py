# -*- coding: utf-8 -*-
"""Run GPU jobs one after another on a Colab VM, detached from the CLI session.

Jobs come from /content/jobs.json: [{"name": ..., "script": "train_smol.py", "env": {...}}, ...].
The file is re-read after every job, so jobs can be appended while the queue runs. A job is
skipped when /content/logs/<name>.done exists, so a restarted queue resumes where it stopped.
Each job logs to /content/logs/<name>.log; the queue itself to /content/logs/queue.log.
"""
import json
import os
import subprocess
import time

os.makedirs("/content/logs", exist_ok=True)
qlog = open("/content/logs/queue.log", "a", buffering=1)


def pending():
    jobs = json.load(open("/content/jobs.json"))
    return [j for j in jobs if not os.path.exists("/content/logs/%s.done" % j["name"])
            and not os.path.exists("/content/logs/%s.failed" % j["name"])]


while True:
    todo = pending()
    if not todo:
        qlog.write("%s queue empty\n" % time.strftime("%H:%M:%S"))
        open("/content/logs/queue.idle", "w").write(time.strftime("%H:%M:%S"))
        break
    j = todo[0]
    env = dict(os.environ, PYTHONUNBUFFERED="1", **{k: str(v) for k, v in j.get("env", {}).items()})
    qlog.write("%s start %s\n" % (time.strftime("%H:%M:%S"), j["name"]))
    t0 = time.time()
    with open("/content/logs/%s.log" % j["name"], "a") as f:
        rc = subprocess.run(["python", j["script"]], cwd="/content", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    mark = "done" if rc == 0 else "failed"
    open("/content/logs/%s.%s" % (j["name"], mark), "w").write("%d %.0f\n" % (rc, time.time() - t0))
    qlog.write("%s %s %s (%.0f min)\n" % (time.strftime("%H:%M:%S"), mark, j["name"], (time.time() - t0) / 60))
