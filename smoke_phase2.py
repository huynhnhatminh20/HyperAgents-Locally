"""Phase 2 smoke test — offline, no API key needed.
Mimics 1 gen factory: creates fake eval + runs SatipatthanaMetaAgent with mocked LLM that does a minimal edit.
Checks: Evidence Bundle in chat_history, syntax OK, 4 gates present.
"""
import os, sys, tempfile, json, shutil, subprocess, pathlib

PYTHON_DIR = os.path.join(os.getcwd(), "python")
sys.path.insert(0, PYTHON_DIR)

tmp_root = tempfile.mkdtemp(prefix="smoke_phase2_")
print(f"[setup] tmp_root={tmp_root}")
os.makedirs(os.path.join(tmp_root, "python"), exist_ok=True)
subprocess.run(["git", "init"], cwd=tmp_root, capture_output=True)
subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=tmp_root, capture_output=True)
subprocess.run(["git", "config", "user.name", "test"], cwd=tmp_root, capture_output=True)
shutil.copy(os.path.join(PYTHON_DIR, "task_agent.py"), os.path.join(tmp_root, "python", "task_agent.py"))
os.makedirs(os.path.join(tmp_root, "python", "domains", "factory"), exist_ok=True)
for f in ["dataset.py", "utils.py"]:
    shutil.copy(os.path.join(PYTHON_DIR, "domains", "factory", f), os.path.join(tmp_root, "python", "domains", "factory", f))
shutil.copy(os.path.join(PYTHON_DIR, "domains", "report.py"), os.path.join(tmp_root, "python", "domains", "report.py"))
subprocess.run(["git", "add", "."], cwd=tmp_root, capture_output=True)
subprocess.run(["git", "commit", "-m", "base"], cwd=tmp_root, capture_output=True)
base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_root, text=True).strip()
print(f"[git] base={base_commit[:8]}")

eval_dir = os.path.join(tmp_root, "outputs_local", "run_test")
os.makedirs(os.path.join(eval_dir, "gen_initial"), exist_ok=True)
import pandas as pd
from domains.factory.dataset import get_split
val = get_split("val")
rows = []
for r in val:
    pred = "optimize_throughput" if r["label"]=="rebalance" else r["label"]
    rows.append({"id": r["id"], "label": r["label"], "scenario": r["scenario"], "prediction": pred})
df = pd.DataFrame(rows)
pred_path = os.path.join(eval_dir, "gen_initial", "predictions.csv")
df.to_csv(pred_path, index=False)
from domains.report import report as gen_report
res, rpath = gen_report(os.path.join(eval_dir, "gen_initial"), "factory")
print(f"[report] accuracy={res['overall_accuracy']} rebalance recall={res['accuracy_by_label']['rebalance']['recall']}")
with open(os.path.join(eval_dir, "archive.jsonl"), "w", encoding="utf-8") as f:
    f.write(json.dumps({"id":"initial","parent":None,"score":res["overall_accuracy"],"gen":0})+"\n")
agent_evals = os.path.join(eval_dir, "gen_initial", "agent_evals")
os.makedirs(agent_evals, exist_ok=True)
with open(os.path.join(agent_evals, "chat_history_v07.md"), "w", encoding="utf-8") as f:
    f.write("LLM reasoning: predicted optimize_throughput because loads looked balanced, missed max-min calc")

import agent.llm as llm_mod
import agent.llm_withtools as lwt_mod

import meta_agent_satipatthana
orig_chat = meta_agent_satipatthana.chat_with_agent

def fake_chat_with_agent(msg, model, msg_history, logging, tools_available):
    logging(f"[MOCK] Prompt length {len(msg)}")
    for gate in ["Than gate", "Tho gate", "Tam gate", "Phap gate"]:
        logging(f"[MOCK] gate {gate}: {gate in msg}")
    for pha in ["Pha 1", "Pha 2", "Pha 3", "Pha 4"]:
        logging(f"[MOCK] {pha}: {pha in msg}")
    for fid in ["v07","v08","v09"]:
        logging(f"[MOCK] evidence {fid}: {fid in msg}")
    task_path = os.path.join(tmp_root, "python", "task_agent.py")
    with open(task_path, encoding="utf-8") as f:
        content = f.read()
    old_str = "        instruction = f\"\"\"You are a reasoning agent."
    new_str = "        # Satipatthana fix: explicitly calculate max-min load >0.55 for rebalance before other rules\n        instruction = f\"\"\"You are a reasoning agent."
    if old_str in content:
        content2 = content.replace(old_str, new_str)
        with open(task_path, "w", encoding="utf-8") as f:
            f.write(content2)
        logging(f"[MOCK] editor str_replace done on {task_path}")
    else:
        logging("[MOCK] old_str not found!")
    logging("Pha 1 - Quan Than: v07 pred optimize_throughput gt rebalance...\nPha 2 - Quan Tho: rebalance recall 0.0 systematic...\nPha 3 - Quan Tam: no prior patches...\nPha 4 - Quan Phap: root cause rule_order, fix max-min calc, falsification rebalance recall>0.5")
    return []

meta_agent_satipatthana.chat_with_agent = fake_chat_with_agent

repo_path = os.path.join(tmp_root, "python") + "/"
chat_history_file = os.path.join(tmp_root, "meta_agent_chat_history.md")
agent = meta_agent_satipatthana.SatipatthanaMetaAgent(model="mock", chat_history_file=chat_history_file, ablation="full")
agent.forward(repo_path=repo_path, eval_path=eval_dir, iterations_left=3)
print(f"[agent] forward done")

with open(chat_history_file, encoding="utf-8") as f:
    chat = f.read()
checks = {
    "Evidence Bundle": "Evidence Bundle" in chat or "Quan Than" in chat,
    "Signal Map": "Quan Tho" in chat or "Signal Map" in chat,
    "Mind Audit": "Quan Tam" in chat,
    "Root Cause": "Quan Phap" in chat,
    "v07 in history": "v07" in chat,
    "4 gates logged": "Than gate" in chat,
}
for k,v in checks.items():
    print(f"[check] {k}: {v}")

import ast
task_path = os.path.join(tmp_root, "python", "task_agent.py")
try:
    with open(task_path, encoding="utf-8") as f:
        ast.parse(f.read())
    print("[check] syntax: OK")
except SyntaxError as e:
    print(f"[check] syntax: FAIL {e}")

diff = subprocess.check_output(["git", "diff", base_commit], cwd=tmp_root, text=True)
print(f"[check] diff lines: {len(diff.splitlines())}, has Satipatthana fix: {'Satipatthana fix' in diff}")
print(diff[:800])

from utils.failure_analysis import gather_kaya, analyze_vedana, reflect_citta
kaya = gather_kaya(eval_dir, repo_path)
print(f"[check] kaya failed samples: {len(kaya['failed_samples'])} ids={[s['id'] for s in kaya['failed_samples']]}")
ved = analyze_vedana(kaya["report_data"], eval_path=eval_dir)
print(f"[check] vedana systematic: {ved['systematic_labels']}")
cit = reflect_citta(eval_dir)
print(f"[check] citta patches: {len(cit['patches'])}")

print(f"[done] tmp_root kept at {tmp_root} for inspection")
# shutil.rmtree(tmp_root)
