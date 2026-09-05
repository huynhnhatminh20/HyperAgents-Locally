"""
Failure analysis utilities for Satipatthana (Tứ Niệm Xứ) MetaAgent.

Implements 4 pure functions mapping to the 4 foundations:
  Thân (kaya)  -> gather_kaya
  Thọ (vedana) -> analyze_vedana
  Tâm (citta)  -> reflect_citta
  Pháp (dhamma)-> contemplate_dhamma

All functions are deterministic, local-only, and degrade gracefully
when files are missing (empty evidence -> still returns valid structure).
Reference plan: docs/satipatthana-plan.md:35-113
"""

import json
import os
import glob
import re
from collections import Counter, defaultdict


# ------------------------------------------------------------------ utils
def _find_latest_report(eval_path):
    """Find latest report.json under eval_path (same logic as meta_agent.py:24-31)."""
    if not os.path.exists(eval_path):
        return None, None
    reports = []
    for root, _, files in os.walk(eval_path):
        if "report.json" in files:
            reports.append(os.path.join(root, "report.json"))
    if not reports:
        return None, None
    latest = max(reports, key=os.path.getmtime)
    try:
        with open(latest, "r", encoding="utf-8") as f:
            data = json.load(f)
        return latest, data
    except Exception:
        return latest, None


def _find_predictions_csv(report_path, eval_path):
    """Find predictions.csv sibling to report, or search nearby."""
    candidates = []
    if report_path:
        d = os.path.dirname(report_path)
        for suffix in ["", "_train", "_val"]:
            p = os.path.join(d, f"predictions{suffix}.csv")
            if os.path.exists(p):
                candidates.append(p)
        p = os.path.join(d, "predictions.csv")
        if os.path.exists(p) and p not in candidates:
            candidates.append(p)
    if not candidates and os.path.exists(eval_path):
        for root, _, files in os.walk(eval_path):
            for fname in files:
                if fname.startswith("predictions") and fname.endswith(".csv"):
                    candidates.append(os.path.join(root, fname))
    if candidates:
        candidates.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return candidates[0]
    return None


def _load_dataset_map(domain, repo_path):
    """Return {id -> row} for joining predictions with scenario/code."""
    if not domain or domain == "unknown":
        return {}
    try:
        import importlib
        if domain == "factory":
            from domains.factory.dataset import get_split
        elif domain == "rust":
            from domains.rust.dataset import get_split
        elif domain == "emotion":
            from domains.emotion.dataset import get_split
        elif domain == "text_classify":
            from domains.text_classify.dataset import get_split
        else:
            return {}
        rows = {}
        for split in ["train", "val", "test"]:
            try:
                for r in get_split(split):
                    rows[str(r["id"])] = r
            except Exception:
                pass
        return rows
    except Exception:
        return {}


def _truncate(s, max_len=200):
    if s is None:
        return ""
    s = str(s).strip().replace("\n", " ")
    if len(s) > max_len:
        return s[:max_len] + "…"
    return s


def _jaccard(a: str, b: str) -> float:
    """Token Jaccard similarity for diff dedup detection (plan §2.2c)."""
    if not a or not b:
        return 0.0
    ta = set(a.split())
    tb = set(b.split())
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0


# ------------------------------------------------------------------ 1. Thân
def gather_kaya(eval_path, repo_path, max_failed=3, max_passed=2, max_chars_per_sample=400):
    """
    Quán Thân: collect raw evidence without interpretation.

    Returns dict with keys:
      report_path, report_data, predictions_path,
      failed_samples, passed_samples, task_agent_excerpt
    Each sample: {id, scenario/code, prediction, ground_truth, reasoning_snippet}
    """
    report_path, report_data = _find_latest_report(eval_path)
    domain = (report_data or {}).get("domain", "unknown")

    task_agent_path = os.path.join(repo_path, "task_agent.py")
    task_agent_excerpt = ""
    if os.path.exists(task_agent_path):
        try:
            with open(task_agent_path, encoding="utf-8") as f:
                src = f.read()
            task_agent_excerpt = src[:1500]
        except Exception as e:
            task_agent_excerpt = f"(error reading task_agent.py: {e})"

    pred_path = _find_predictions_csv(report_path, eval_path)
    dataset_map = _load_dataset_map(domain, repo_path)

    question_id_col = "id"
    gt_col = "label"
    try:
        import importlib
        utils_mod = importlib.import_module(f"domains.{domain}.utils")
        question_id_col = getattr(utils_mod, "QUESTION_ID", "id")
        gt_col = getattr(utils_mod, "GROUND_TRUTH_KEY", "label")
    except Exception:
        pass

    failed_samples = []
    passed_samples = []

    if report_data and pred_path and os.path.exists(pred_path):
        try:
            import pandas as pd
            df = pd.read_csv(pred_path, dtype=str).fillna("")
            if "prediction" in df.columns:
                df["prediction"] = df["prediction"].astype(str).str.strip().str.lower()
            if gt_col in df.columns:
                df[gt_col] = df[gt_col].astype(str).str.strip().str.lower()
            if gt_col in df.columns and "prediction" in df.columns:
                df["__match"] = df[gt_col] == df["prediction"]
            else:
                df["__match"] = False

            ids_failed = set(str(x) for x in (report_data.get("ids_failed") or []))
            ids_passed = set(str(x) for x in (report_data.get("ids_passed") or []))

            if not ids_failed and "__match" in df.columns:
                ids_failed = set(df[~df["__match"]][question_id_col].astype(str)) if question_id_col in df.columns else set()
            if not ids_passed and "__match" in df.columns:
                ids_passed = set(df[df["__match"]][question_id_col].astype(str)) if question_id_col in df.columns else set()

            pred_lookup = {}
            if question_id_col in df.columns:
                for _, row in df.iterrows():
                    pred_lookup[str(row[question_id_col])] = {
                        "prediction": str(row.get("prediction", "")).strip(),
                        gt_col: str(row.get(gt_col, "")).strip(),
                    }

            def _build_sample(sid):
                sid = str(sid)
                row = dataset_map.get(sid, {})
                df_row = None
                if question_id_col in df.columns:
                    m = df[df[question_id_col].astype(str) == sid]
                    if len(m) > 0:
                        df_row = m.iloc[0].to_dict()

                scenario = row.get("scenario") or row.get("code") or (df_row.get("scenario") if df_row else "") or (df_row.get("code") if df_row else "") or ""
                scenario = _truncate(scenario, max_chars_per_sample)

                pred = pred_lookup.get(sid, {}).get("prediction", "")
                gt = pred_lookup.get(sid, {}).get(gt_col, row.get("label", ""))

                reasoning = ""
                chat_path = None
                if os.path.exists(eval_path):
                    for root, _, files in os.walk(eval_path):
                        cand = os.path.join(root, f"chat_history_{sid}.md")
                        if os.path.exists(cand):
                            chat_path = cand
                            break
                    if not chat_path:
                        for root, _, files in os.walk(eval_path):
                            for fname in files:
                                if fname == f"chat_history_{sid}.md":
                                    chat_path = os.path.join(root, fname)
                                    break
                if chat_path and os.path.exists(chat_path):
                    try:
                        with open(chat_path, encoding="utf-8", errors="ignore") as f:
                            txt = f.read()
                        reasoning = _truncate(txt[-800:], 500)
                    except Exception:
                        reasoning = ""
                return {
                    "id": sid,
                    "scenario_or_code": scenario,
                    "prediction": _truncate(pred, 80),
                    "ground_truth": _truncate(str(gt).lower(), 80),
                    "reasoning_snippet": reasoning,
                }

            for sid in list(ids_failed)[:max_failed]:
                failed_samples.append(_build_sample(sid))
            for sid in list(ids_passed)[:max_passed]:
                passed_samples.append(_build_sample(sid))

        except Exception as e:
            failed_samples = failed_samples or []
    else:
        if report_data:
            for sid in (report_data.get("ids_failed") or [])[:max_failed]:
                row = dataset_map.get(str(sid), {})
                failed_samples.append({
                    "id": str(sid),
                    "scenario_or_code": _truncate(row.get("scenario") or row.get("code") or "", max_chars_per_sample),
                    "prediction": "(unknown - no predictions.csv)",
                    "ground_truth": _truncate(str(row.get("label", "")), 80),
                    "reasoning_snippet": "",
                })

    return {
        "report_path": report_path,
        "report_data": report_data,
        "predictions_path": pred_path,
        "failed_samples": failed_samples,
        "passed_samples": passed_samples,
        "task_agent_excerpt": task_agent_excerpt,
        "domain": domain,
        "question_id_col": question_id_col,
        "ground_truth_col": gt_col,
    }


# ------------------------------------------------------------------ 2. Thọ
def analyze_vedana(report_data, archive_path_or_data=None, eval_path=None):
    """
    Quán Thọ: distinguish systematic suffering vs noise.
    """
    if not report_data:
        return {
            "overall_accuracy": None,
            "random_guess_accuracy": None,
            "accuracy_by_label": {},
            "systematic_labels": [],
            "noise_labels": [],
            "delta_vs_parent": None,
            "summary_text": "(no report_data)",
        }

    overall = report_data.get("overall_accuracy")
    random_baseline = report_data.get("random_guess_accuracy")
    by_label = report_data.get("accuracy_by_label", {})

    systematic = []
    noise = []
    for label, stats in by_label.items():
        recall = stats.get("recall", 0) if isinstance(stats, dict) else 0
        total = stats.get("total", 0) if isinstance(stats, dict) else 0
        correct = stats.get("correct", 0) if isinstance(stats, dict) else 0
        failed = total - correct
        if recall < 0.5 and failed >= 2:
            systematic.append({"label": label, "recall": recall, "failed": failed, "total": total, "precision": stats.get("precision", 0)})
        elif recall < 1.0 and failed >= 1:
            noise.append({"label": label, "recall": recall, "failed": failed, "total": total})

    systematic.sort(key=lambda x: x["recall"])
    noise.sort(key=lambda x: x["recall"])

    delta_vs_parent = None
    parent_score = None
    if eval_path:
        archive_candidates = []
        for root, _, files in os.walk(eval_path):
            if "archive.jsonl" in files:
                archive_candidates.append(os.path.join(root, "archive.jsonl"))
        direct = os.path.join(eval_path, "archive.jsonl")
        if os.path.exists(direct) and direct not in archive_candidates:
            archive_candidates.append(direct)
        if archive_candidates:
            archive_candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            try:
                with open(archive_candidates[0], encoding="utf-8") as f:
                    lines = [json.loads(l) for l in f if l.strip()]
                if len(lines) >= 2:
                    scores = [x.get("score") for x in lines if x.get("score") is not None]
                    if len(scores) >= 2:
                        delta_vs_parent = scores[-1] - scores[-2] if scores[-1] is not None and scores[-2] is not None else None
                        parent_score = scores[-2]
                    elif len(scores) == 1 and overall is not None:
                        delta_vs_parent = overall - scores[0]
                        parent_score = scores[0]
            except Exception:
                pass

    if delta_vs_parent is None and isinstance(archive_path_or_data, list) and len(archive_path_or_data) >= 1:
        scores = [x.get("score") for x in archive_path_or_data if x.get("score") is not None]
        if scores and overall is not None:
            delta_vs_parent = overall - scores[-1]
            parent_score = scores[-1]
    if delta_vs_parent is None and isinstance(archive_path_or_data, str) and os.path.exists(archive_path_or_data):
        try:
            with open(archive_path_or_data, encoding="utf-8") as f:
                lines = [json.loads(l) for l in f if l.strip()]
            scores = [x.get("score") for x in lines if x.get("score") is not None]
            if scores and overall is not None:
                delta_vs_parent = overall - scores[-1]
                parent_score = scores[-1]
        except Exception:
            pass

    lines = []
    lines.append(f"overall_accuracy={overall} random_baseline={random_baseline}")
    if delta_vs_parent is not None:
        lines.append(f"delta_vs_parent={delta_vs_parent:+.3f} (parent {parent_score})")
    if systematic:
        sys_parts = []
        for s in systematic:
            sys_parts.append(f"{s['label']} recall {s['recall']:.2f} {s['failed']}/{s['total']}")
        lines.append("systematic (kho): " + ", ".join(sys_parts))
    else:
        lines.append("systematic: none (no label with recall<0.5 and failed>=2)")
    if noise:
        noise_parts = []
        for n in noise:
            noise_parts.append(f"{n['label']} recall {n['recall']:.2f}")
        lines.append("noise (xa): " + ", ".join(noise_parts))
    if by_label:
        per_parts = []
        for k, v in by_label.items():
            per_parts.append(f"{k} p={v.get('precision',0):.2f} r={v.get('recall',0):.2f} {v.get('correct',0)}/{v.get('total',0)}")
        lines.append("per-label: " + "; ".join(per_parts))

    return {
        "overall_accuracy": overall,
        "random_guess_accuracy": random_baseline,
        "accuracy_by_label": by_label,
        "systematic_labels": systematic,
        "noise_labels": noise,
        "delta_vs_parent": delta_vs_parent,
        "parent_score": parent_score,
        "summary_text": "\n".join(lines),
    }


# ------------------------------------------------------------------ 3. Tâm
def reflect_citta(eval_path, max_patches=3):
    """
    Quán Tâm: audit optimizer state - what was tried, bias, repetition warning.
    """
    patches = []
    if os.path.exists(eval_path):
        patch_files = []
        for root, _, files in os.walk(eval_path):
            if "model_patch.diff" in files:
                p = os.path.join(root, "model_patch.diff")
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    patch_files.append(p)
        if patch_files:
            patch_files.sort(key=os.path.getmtime)
            recent = patch_files[-max_patches:]
            for p in recent:
                try:
                    with open(p, encoding="utf-8", errors="ignore") as f:
                        diff = f.read(3000)
                    gen_label = os.path.basename(os.path.dirname(os.path.dirname(p)))
                    if not gen_label or gen_label == "outputs_local":
                        gen_label = os.path.basename(os.path.dirname(p))
                    patches.append({"path": p, "gen_label": gen_label, "diff": diff})
                except Exception:
                    pass

    bias_hint = ""
    if patches:
        prompt_edits = sum(1 for pt in patches if "instruction" in pt["diff"].lower() or "prompt" in pt["diff"].lower())
        if prompt_edits >= 2:
            bias_hint = "Bias: tham sua prompt lien tuc (>=2 gen). Can nhac kiem tra parser/extract_jsons hoac rule order."
        elif prompt_edits == len(patches) and len(patches) > 0:
            bias_hint = "Bias: chi sua prompt, bo qua parser/logic."
        if len(patches) >= 2:
            sim = _jaccard(patches[-1]["diff"], patches[-2]["diff"])
            if sim > 0.8:
                bias_hint += f" | Si: patch lap Jaccard {sim:.2f}>0.8 voi gen truoc - CAM lap lai."

    archive_hint = ""
    if os.path.exists(eval_path):
        for root, _, files in os.walk(eval_path):
            if "archive.jsonl" in files:
                ap = os.path.join(root, "archive.jsonl")
                try:
                    with open(ap, encoding="utf-8") as f:
                        lines = [json.loads(l) for l in f if l.strip()]
                    if lines:
                        last = lines[-1]
                        archive_hint = f"Archive: {len(lines)} entries, last {last.get('id')} score {last.get('score')}"
                    break
                except Exception:
                    pass

    parts = []
    if patches:
        for pt in patches:
            parts.append(f"Patch {pt['gen_label']}: {pt['diff'][:400]}…")
    else:
        parts.append("(no prior patches found)")
    if bias_hint:
        parts.append(f"Mind Audit -> {bias_hint}")
    if archive_hint:
        parts.append(archive_hint)

    return {
        "patches": patches,
        "bias_hint": bias_hint,
        "archive_hint": archive_hint,
        "summary_text": "\n".join(parts),
        "jaccard_fn": _jaccard,
    }


# ------------------------------------------------------------------ 4. Pháp
def contemplate_dhamma(kaya, vedana, domain_context=""):
    """
    Quán Pháp: root cause taxonomy + single hypothesis + falsification.
    """
    systematic = vedana.get("systematic_labels", []) if vedana else []
    failed_samples = kaya.get("failed_samples", []) if kaya else []
    domain = kaya.get("domain", "unknown") if kaya else "unknown"

    error_types = Counter()

    for s in failed_samples:
        pred = (s.get("prediction") or "").lower().strip()
        gt = (s.get("ground_truth") or "").lower().strip()
        if not pred or pred in ("none", "null", ""):
            error_types["parse_error"] += 1
        elif len(pred.split()) > 4:
            error_types["instruction_following"] += 1
        elif domain == "factory" and gt == "rebalance":
            error_types["rule_order"] += 1
        elif domain == "rust" and gt in ("borrow_error", "type_error"):
            error_types["reasoning"] += 1
        else:
            error_types["reasoning"] += 1

    if not error_types and systematic:
        error_types["reasoning"] = len(systematic)
    if not error_types:
        error_types["reasoning"] = 1

    most_common_error = error_types.most_common(1)[0][0] if error_types else "reasoning"

    root_cause_label = systematic[0]["label"] if systematic else (failed_samples[0].get("ground_truth") if failed_samples else "unknown")
    root_cause_type = most_common_error

    if domain == "factory":
        if root_cause_type == "rule_order" or root_cause_label == "rebalance":
            hypothesis = "Them explicit check 'calculate max-min load first' trong prompt TaskAgent; dam bao rule rebalance (max-min >0.55) duoc kiem tra truoc batch_production/optimize_throughput."
            falsification = "Neu fix dung, rebalance recall phai >0.5 o gen sau; neu van 0/3 thi bac bo gia thuyet rule_order."
        elif root_cause_type == "parse_error":
            hypothesis = "Sua extract_jsons / instruction de LLM luon tra ve JSON voi response la label don, tranh truncation."
            falsification = "Kiem tra predictions.csv gen sau: ty le prediction == 'none' phai giam ve 0."
        else:
            hypothesis = f"Tang cuong vi du minh hoa cho label '{root_cause_label}' trong prompt, chi sua 1 label systematic."
            falsification = f"Per-label recall cua '{root_cause_label}' phai tang >=0.2, neu khong thi bac bo."
    elif domain == "rust":
        hypothesis = f"Tang phan biet borrow_error vs type_error cho label '{root_cause_label}': them rule-of-thumb (borrow/move vs type/trait) vao prompt."
        falsification = f"Recall cua '{root_cause_label}' phai tang, va confusion giua borrow_error/type_error phai giam."
    else:
        hypothesis = f"Tap trung sua duy nhat label kho nhat '{root_cause_label}' ({root_cause_type}), 1 fix toi thieu."
        falsification = f"Neu gia thuyet sai, per-label recall cua '{root_cause_label}' khong doi hoac giam."

    summary = (
        f"Taxonomy counts: {dict(error_types)}\n"
        f"Can nguyen: {root_cause_type} tren label '{root_cause_label}'\n"
        f"Gia thuyet: {hypothesis}\n"
        f"Falsification: {falsification}"
    )

    return {
        "error_taxonomy": dict(error_types),
        "root_cause_type": root_cause_type,
        "root_cause_label": root_cause_label,
        "hypothesis": hypothesis,
        "falsification": falsification,
        "summary_text": summary,
    }
