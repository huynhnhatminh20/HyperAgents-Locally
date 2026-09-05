# Copyright (c) Meta Platforms, Inc. and affiliates.
# Satipatthana (Tu Niem Xu) MetaAgent — 4-phase reflective optimizer

import os
import json

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent
from utils.failure_analysis import (
    gather_kaya,
    analyze_vedana,
    reflect_citta,
    contemplate_dhamma,
)


class SatipatthanaMetaAgent(AgentSystem):
    """
    MetaAgent thuc hanh Tu Niem Xu:
      Than (kaya)  -> Evidence Bundle
      Tho (vedana) -> Signal Map
      Tam (citta)  -> Mind Audit
      Phap (dhamma)-> Root Cause + Fix Plan

    4 Gate truoc khi edit:
      1. Than gate: moi claim phai co id trong Evidence Bundle
      2. Tho gate: chi sua label co recall<0.5 va n>=2 failed (systematic)
      3. Tam gate: diff moi Jaccard <0.8 so voi 3 patch cu
      4. Phap gate: fix phai neu falsification
    """

    def __init__(self, model, chat_history_file="./outputs/chat_history.md", ablation="full"):
        super().__init__(model=model, chat_history_file=chat_history_file)
        self.ablation = ablation

    def forward(self, repo_path, eval_path, iterations_left=None):
        # -- 1. Gather Than --
        kaya = gather_kaya(eval_path, repo_path)
        report_data = kaya.get("report_data")

        # -- 2. Analyze Tho --
        if self.ablation in ("kaya",):
            vedana = {"summary_text": "(ablation: Tho disabled)", "systematic_labels": [], "accuracy_by_label": {}}
        else:
            vedana = analyze_vedana(report_data, eval_path=eval_path)

        # -- 3. Reflect Tam --
        if self.ablation in ("kaya", "kaya+vedana"):
            citta = {"summary_text": "(ablation: Tam disabled)", "patches": [], "bias_hint": ""}
        else:
            citta = reflect_citta(eval_path)

        # -- 4. Contemplate Phap --
        if self.ablation in ("kaya", "kaya+vedana", "kaya+vedana+citta"):
            dhamma = {"summary_text": "(ablation: Phap disabled)", "hypothesis": "Ablation - no dhamma", "falsification": "N/A", "root_cause_label": "unknown", "root_cause_type": "unknown"}
        else:
            domain_context = ""
            if report_data:
                domain = report_data.get("domain", "unknown")
                ds_path = os.path.join(repo_path, "domains", domain, "dataset.py")
                if os.path.exists(ds_path):
                    try:
                        with open(ds_path, encoding="utf-8") as f:
                            domain_context = f.read()[:1500]
                    except Exception:
                        pass
            dhamma = contemplate_dhamma(kaya, vedana, domain_context)

        task_agent_source = ""
        task_agent_path = os.path.join(repo_path, "task_agent.py")
        if os.path.exists(task_agent_path):
            try:
                with open(task_agent_path, encoding="utf-8") as f:
                    src = f.read()
                # Keep under 1200 chars for 4GB Ollama context (4096 limit)
                if len(src) > 1200:
                    src = src[:1200] + "\n# ... truncated for context\n"
                task_agent_source = f"\n## Current `task_agent.py`:\n```python\n{src}\n```"
            except Exception as e:
                task_agent_source = f"\n(Error reading task_agent.py: {e})"

        domain_context_block = ""
        if report_data:
            domain = report_data.get("domain", "unknown")
            dataset_path = os.path.join(repo_path, "domains", domain, "dataset.py")
            if os.path.exists(dataset_path):
                try:
                    with open(dataset_path, encoding="utf-8") as f:
                        domain_context_block = f"\n## Domain Dataset (`{domain}`):\n```python\n{f.read()[:1500]}\n```"
                except Exception:
                    pass

        def _fmt_samples(samples):
            if not samples:
                return "(none)"
            out = []
            for s in samples:
                out.append(
                    f"- id={s['id']} pred={s['prediction']} gt={s['ground_truth']}\n"
                    f"  scenario/code: {s['scenario_or_code'][:300]}\n"
                    f"  reasoning: {s['reasoning_snippet'][:300]}"
                )
            return "\n".join(out)

        kaya_block = (
            f"\n## 1. QUAN THAN (Evidence Bundle) — chi ghi nhan su kien tho, khong dien giai\n"
            f"Report: {kaya.get('report_path') or '(none)'} | domain={kaya.get('domain')} | predictions={kaya.get('predictions_path') or '(none)'}\n"
            f"Failed ({len(kaya['failed_samples'])}):\n{_fmt_samples(kaya['failed_samples'])}\n"
            f"Passed ({len(kaya['passed_samples'])}):\n{_fmt_samples(kaya['passed_samples'])}\n"
        )

        vedana_block = (
            f"\n## 2. QUAN THO (Signal Map) — phan biet kho he thong vs nhieu\n"
            f"{vedana.get('summary_text','')}\n"
        )

        citta_block = (
            f"\n## 3. QUAN TAM (Mind Audit) — soi tam tham/san/si cua optimizer\n"
            f"{citta.get('summary_text','')}\n"
        )

        dhamma_block = (
            f"\n## 4. QUAN PHAP (Root Cause + Fix Plan) — nhan duyen & gia thuyet duy nhat\n"
            f"{dhamma.get('summary_text','')}\n"
        )

        gate_block = (
            "\n## 4 GATES (bat buoc truoc khi edit — neu vi pham se bi bac):\n"
            "1. Than gate: moi claim ve loi PHAI trich dan id trong Evidence Bundle tren (vd f09, v07).\n"
            "2. Tho gate: CHI duoc sua label co recall <0.5 va failed >=2 (systematic). Khong sua label nhieu.\n"
            f"   Systematic hien tai: {', '.join([s['label'] for s in vedana.get('systematic_labels',[])]) or '(none — neu none thi chon label co recall thap nhat nhung phai neu ly do)'}\n"
            "3. Tam gate: diff moi PHAI co Jaccard <0.8 so voi 3 patch cu (khong lap lai).\n"
            "4. Phap gate: fix PHAI neu falsification (lam sao biet sai neu gia thuyet sai). Mot fix toi thieu, mot gia thuyet duy nhat.\n"
        )

        patch_history_summary = ""
        patches = citta.get("patches", [])
        if patches:
            parts = []
            for pt in patches:
                parts.append(f"### Patch from {pt['gen_label']}:\n```diff\n{pt['diff'][:1200]}\n```")
            patch_history_summary = "\n## Previous Patches (da thu — CAM lap Jaccard>0.8):\n" + "\n".join(parts) + "\n"

        feedback_summary = ""
        if report_data:
            score = report_data.get("overall_accuracy", "N/A")
            feedback_summary = f"\n## Latest Evaluation Score: {score}\nReport snippet:\n```json\n{json.dumps(report_data, indent=2)[:1200]}\n```\n"

        iters = iterations_left if iterations_left is not None else "unknown"
        ablation_note = f" | ablation={self.ablation}" if self.ablation != "full" else ""

        instruction = (
            f"You are a Meta-Agent practicing Satipatthana (Tu Niem Xu) — structured reflection.{ablation_note}\n"
            f"You have {iters} iteration(s) left. Maximise evaluation score with ONE minimal targeted fix.\n"
            f"{feedback_summary}"
            f"{kaya_block}"
            f"{vedana_block}"
            f"{citta_block}"
            f"{dhamma_block}"
            f"{gate_block}"
            f"{patch_history_summary}"
            f"{domain_context_block}"
            f"{task_agent_source}\n\n"
            "## Required 4-Phase Reasoning (phai lam truoc khi goi tool):\n"
            "Pha 1 - Quan Than: Liet ke 2-3 failed nguyen van voi id, pred, gt, trich reasoning (<=50 tu moi mau).\n"
            "Pha 2 - Quan Tho: Bang per-label, chi ra label kho he thong (recall<0.5, n>=2) vs nhieu, delta vs parent.\n"
            "Pha 3 - Quan Tam: 3 patch truoc da thu gi, bias gi, cam ket khong lap lai (Jaccard<0.8).\n"
            "Pha 4 - Quan Phap: Phan loai loi (parse_error/rule_order/instruction_following/reasoning), chon 1 can nguyen duy nhat, de xuat 1 fix toi thieu + falsification cu the.\n"
            "Moi pha PHAI trich dan id/bang chung tu Evidence Bundle. Khong hallucinate.\n\n"
            "## Rules\n"
            f"1. ONLY modify `task_agent.py` at: `{task_agent_path}`\n"
            "2. Do NOT delete the repository or run destructive commands.\n"
            "3. Your edit MUST produce valid Python — a syntax check runs after your tool call.\n"
            "4. Dung lap lai patch cu (Tam gate). Chi 1 fix toi thieu (Phap gate).\n\n"
            "## How to edit (editor tool)\n"
            "For SMALL models (llama3.2:3b) PREFER `create` (rewrite whole file) — easier than finding exact old_str:\n"
            "<json>\n"
            "{\n"
            '  "tool_name": "editor",\n'
            '  "tool_input": {\n'
            '    "command": "create",\n'
            f'    "path": "{task_agent_path}",\n'
            '    "file_text": "# complete new task_agent.py as plain string (use task_agent.py above as base, apply ONE minimal fix)"\n'
            "  }\n"
            "}\n"
            "</json>\n\n"
            "If you use `str_replace`, old_str MUST be verbatim from `task_agent.py` above (at least 20 chars, copy-paste). Valid examples:\n"
            "- `        instruction = f\"\"\"You are a reasoning agent.`\n"
            "- `        prediction = \"None\"`\n"
            "- `            extracted_jsons = extract_jsons(last_msg)`\n"
            "- `Respond in JSON format:`\n"
            "INVALID (will fail): `\\\"anger\\\"`, `systematic: none`, `self.model = model` — not in file!\n\n"
            "Prefer `str_replace` only if you can copy exact block; otherwise use `create`.\n"
            "<json>\n"
            "{\n"
            '  "tool_name": "editor",\n'
            '  "tool_input": {\n'
            '    "command": "str_replace",\n'
            f'    "path": "{task_agent_path}",\n'
            '    "old_str": "exact existing text (must be unique in the file, copy from task_agent.py above)",\n'
            '    "new_str": "replacement text"\n'
            "  }\n"
            "}\n"
            "</json>\n\n"
            "BAT BUOC: Truoc khi edit, hay viet ra 4 pha suy luan trong response text, sau do moi goi editor tool. "
            "Moi claim phai co id. Chi sua systematic label. Neu falsification. "
            "LUU Y: Model nho hay hallucinate old_str — neu dung str_replace, HAY COPY NGUYEN VAN TU task_agent.py O TREN.\n"
        )

        chat_with_agent(
            instruction,
            model=self.model,
            msg_history=[],
            logging=self.log,
            tools_available="all",
        )
