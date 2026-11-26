# Zip the 12 final adapters (+ train_info.json, loss log) into /content/adapters.zip; optimizer checkpoints are left out.
import glob, os, zipfile
runs = sorted(d for d in glob.glob("/content/ckpt/*_s[0-9]") if os.path.isdir(d + "/final"))
with zipfile.ZipFile("/content/adapters.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d in runs:
        r = os.path.basename(d)
        for f in glob.glob(d + "/final/*"):
            z.write(f, "%s/%s" % (r, os.path.basename(f)))
        if os.path.exists(d + "/log.json"):
            z.write(d + "/log.json", r + "/log.json")
print(len(runs), "runs:", [os.path.basename(d) for d in runs])
print("adapters.zip %.0f MB" % (os.path.getsize("/content/adapters.zip") / 1e6))
