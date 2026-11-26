# Runs demo.ipynb's own code (everything except demo.launch) on the VM with the diverse_s0 adapter, and checks that
# its answers agree with the evaluated predictions of the same models on held-out synthetic and ChartQA test questions.
import json, os, shutil, subprocess, sys
os.chdir("/content"); sys.path.insert(0, "/content")
subprocess.run("pip uninstall -y -q torchao; pip show gradio >/dev/null 2>&1 || pip install -q gradio", shell=True)
os.makedirs("/content/demo", exist_ok=True)
if not os.path.isdir("/content/demo/adapter"):
    shutil.copytree("/content/ckpt/diverse_s0/final", "/content/demo/adapter")
nb = json.load(open("/content/demo.ipynb", encoding="utf-8"))
cells = ["".join(l for l in c["source"] if not l.lstrip().startswith("!")) for c in nb["cells"] if c["cell_type"] == "code"]
cells[-1] = cells[-1].replace("demo.launch(share=True, debug=False)", "")
os.chdir("/content/demo")
g = {}
for src in cells:
    exec(compile(src, "demo", "exec"), g)
assert g["tuned"], "adapter not loaded"
import smol_common as sc
N = 40
ev = lambda tag, s: [json.loads(l) for l in open("/content/eval/%s/%s.jsonl" % (tag, s))][:N]
rows = sc.syn_rows("test_heldout")
imgs = sc.ChartQAImages()
for s, getimg in (("syn_test_heldout", lambda r: sc.syn_image(rows[int(r["id"])])),
                  ("chartqa_test", lambda r: imgs.get(*r["id"].rsplit(":", 1)[:1], int(r["id"].rsplit(":", 1)[1])))):
    t, z = ev("diverse_s0", s), ev("zeroshot_r1024", s)
    agree_t = agree_z = 0
    first = None
    for rt, rz in zip(t, z):
        assert rt["id"] == rz["id"] and rt["q"] == rz["q"]
        a0, a1 = g["run"](getimg(rt), rt["q"])
        first = first or (rt["q"], rt["a"], a0, a1)
        agree_z += a0.strip().lower() == rz["pred"].strip().lower()
        agree_t += a1.strip().lower() == rt["pred"].strip().lower()
    print("%s: demo vs evaluated predictions on %d questions: original %d/%d, adapter %d/%d" % (s, N, agree_z, N, agree_t, N))
    print("  e.g. Q: %s | gold %s | demo original: %s | demo adapter: %s" % first)
print("empty input ->", g["run"](None, ""))
print("DEMO TEST DONE")
