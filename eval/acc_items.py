"""Fixed accuracy sample (seed 0, drawn before any output was seen): GSM8K 100, CMMLU 2 per subject, HumanEval+ 82, IFEval 64.
acc_items.py <items.json>   needs pyarrow, evalplus, GSM8K in the Hugging Face cache, CMMLU + IFEval files in QUALITY_DATA (paths.py)"""
import csv, glob, io, json, os, random, sys, zipfile
from pathlib import Path
import pyarrow.parquet as pq
from evalplus.data import get_human_eval_plus
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import QUALITY_DATA as D
out = []
g = pq.read_table(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"))[0]).to_pylist()
for i in random.Random(0).sample(range(len(g)), 100):
    out.append({"id": f"gsm8k/{i}", "task": "gsm8k", "prompt": g[i]["question"] + "\n\nEnd your reply with a last line of the form '#### <number>'.",
                "doc": {"answer": g[i]["answer"].split("####")[-1].strip().replace(",", "")}})
z = zipfile.ZipFile(D / "cmmlu/cmmlu_v1_0_1.zip"); r = random.Random(0)
for n in sorted(n for n in z.namelist() if n.startswith("test/") and n.endswith(".csv")):
    s = Path(n).stem
    for q in r.sample(list(csv.DictReader(io.TextIOWrapper(z.open(n), encoding="utf-8"))), 2):
        out.append({"id": f"cmmlu/{s}/{q['']}", "task": "cmmlu", "doc": {"answer": q["Answer"], "subject": s},
                    "prompt": f"以下是关于{s}的单项选择题，请只回答正确选项的字母。\n\n{q['Question']}\nA. {q['A']}\nB. {q['B']}\nC. {q['C']}\nD. {q['D']}\n答案："})
he = get_human_eval_plus()
for t in random.Random(0).sample(sorted(he), 82):
    p = he[t]
    out.append({"id": f"humaneval/{t}", "task": "humaneval", "doc": {"task_id": t, "entry_point": p["entry_point"], "prompt": p["prompt"]},
                "prompt": "Complete the following Python function. Reply with the complete function (including the signature and any imports) "
                          "in a single ```python code block.\n\n```python\n" + p["prompt"] + "```"})
for d in random.Random(0).sample([json.loads(l) for l in open(D / "ifeval/ifeval_input_data.jsonl")], 64):
    out.append({"id": f"ifeval/{d['key']}", "task": "ifeval", "prompt": d["prompt"], "doc": d})
random.Random(1).shuffle(out)   # mixed order, so a partial run is balanced
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False); print(len(out), "items")
