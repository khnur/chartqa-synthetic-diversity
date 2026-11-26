# Zip the exact held-out test images behind the qualitative-example candidates into /content/examples.zip.
import json, os, zipfile
IDS = [69, 1274, 466, 592, 4, 51, 1177, 1247, 880, 7, 135, 1668]
rows = json.load(open("/content/data/syn/test_heldout/qa.json"))
with zipfile.ZipFile("/content/examples.zip", "w") as z:
    for i in IDS:
        p = os.path.join("/content/data", rows[i]["image"].replace("\\", "/"))
        z.write(p, "q%d.png" % i)
        print(i, rows[i]["image"], rows[i]["q_llm"] if "q_llm" in rows[i] else rows[i].get("q"))
