# Kế hoạch: MetaAgent Tứ Niệm Xứ (Satipatthana) cho HyperAgents-Locally

> Mục tiêu: Chứng minh ý tưởng "phản tỉnh 4 niệm xứ" cải thiện hiệu suất thực tế, chỉ test local, mỗi niệm xứ có định nghĩa vận hành đo được và không vô ích.

**Ngày:** 2026-09-04 | **Tác giả:** đề xuất từ lý thuyết Tứ Niệm Xứ -> áp dụng kỹ thuật | **Trạng thái:** Draft plan (chưa code)

---

## 1. Vấn đề hiện tại (tại sao cần phản tỉnh)

### 1.1 MetaAgent hiện tại làm gì

- File: `python/meta_agent.py:6-144` class `MetaAgent.forward()`
- Input duy nhất:
  - `report.json` cắt 2000 chars `python/meta_agent.py:35` -> chỉ `overall_accuracy` + JSON thô
  - 3 patch gần nhất `python/meta_agent.py:43-68`
  - `domains/{domain}/dataset.py` cắt 3000 chars
  - `task_agent.py` source đầy đủ
- Prompt: `python/meta_agent.py:99-136` single-shot "study score and make ONE targeted improvement" -> không ép phân tích failure case
- Tool: chỉ `editor` (str_replace/create) via `python/agent/llm_withtools.py:146 chat_with_agent`

### 1.2 Hệ quả: "sửa sai" và "không biết cần sửa gì"

| Triệu chứng | Ví dụ factory | Nguyên nhân kỹ thuật |
|---|---|---|
| Sửa theo nhiễu | Chỉ 1 mẫu `rebalance` sai nhưng rewrite cả prompt | Không có `accuracy_by_label` + confusion matrix (`python/domains/report.py:32-44` tính sẵn nhưng không đưa cho MetaAgent) |
| Lặp lại patch thất bại | 2 gen liên tục thêm "respond with ONLY label" | `patch_history_summary` chỉ show diff, không phân tích hiệu quả |
| Sửa ngọn, bỏ gốc | Đổi wording instruction trong khi lỗi là `extract_jsons` parse hoặc thứ tự rule `overdue>0` vs `urgent>=3` (`python/domains/factory/utils.py:19-27`) | Không đọc `predictions.csv` + `chat_history_{id}.md` (`python/domains/harness.py:46`) |
| Không grounding | Hallucinate "model hay nhầm joy/fear" dù data không nói vậy | Không join `prediction` vs `ground_truth` per sample |

Kết luận: MetaAgent thiếu **quán chiếu có cấu trúc** -> cần 4 niệm xứ như 4 lớp filter.

---

## 2. Định nghĩa vận hành Tứ Niệm Xứ (phải đo được)

> Yêu cầu của bạn: chưa rõ thân/thọ/tâm/pháp là gì -> chốt định nghĩa dưới đây sao cho mỗi xứ tạo ra 1 artifact khác, bỏ đi thì metric giảm (falsifiable).

### 2.1 Tổng quan ánh xạ

```
Tứ Niệm Xứ (Phật học)  ->  Thành phần tối ưu ML  ->  Artifact trong code
Thân (kāya)            ->  Data / Evidence       ->  Evidence Bundle
Thọ (vedanā)           ->  Loss / Reward Signal  ->  Signal Map
Tâm (citta)            ->  Optimizer State       ->  Mind Audit
Pháp (dhamma)          ->  Hypothesis Space      ->  Root Cause + Fix Plan
```

### 2.2 Chi tiết từng niệm xứ

#### a) Quán Thân (kāyānupassanā) - Quan sát thân như nó là

- **Tinh thần:** Chỉ ghi nhận sự kiện thô, không diễn giải, không suy đoán.
- **Trong HyperAgents:**
  - Đọc `report.json` đầy đủ (`python/domains/report.py:51-60` có `ids_failed`, `ids_passed`, `accuracy_by_label`)
  - Đọc `predictions.csv` (`python/domains/harness.py:148` lưu) -> join với `get_split()` để lấy `scenario/text`, `prediction`, `label`
  - Đọc 3-5 `agent_evals/chat_history_{id}.md` của failed samples (LLM reasoning thực)
  - Đọc `task_agent.py` + AST check (`python/run_meta_agent.py:42 ast.parse`)
- **Output:** `Evidence Bundle` (JSON, <1500 tokens):
  ```json
  {
    "failed_samples": [{"id":"f09","scenario":"...","pred":"optimize_throughput","gt":"rebalance","reasoning":"..."}],
    "passed_samples": [...],
    "task_agent_excerpt": "forward() lines 16-70"
  }
  ```
- **Tiêu chí "không vô ích":** Nếu bỏ Thân, MetaAgent hallucinate nguyên nhân (vd đoán nhầm `emotion fear` dù evidence không có). Ablation phải tăng hallucination rate.

#### b) Quán Thọ (vedanānupassanā) - Quán cảm thọ lạc/khổ/xả

- **Tinh thần:** Phân biệt cảm thọ nào là tín hiệu (dukkha có hệ thống) vs xả (nhiễu ngẫu nhiên).
- **Trong HyperAgents:**
  - `overall_accuracy` vs `random_guess_accuracy` (`report.py:48 sum(p^2)`)
  - `accuracy_by_label` precision/recall per label (`report.py:32-44`)
  - Delta vs parent gen (`loop.py:352 archive` history)
  - Confusion matrix suy ra từ `df[ground_truth] vs prediction`
- **Output:** `Signal Map`:
  ```
  - Label khổ nhất: rebalance recall 0.0 (0/3), systematic
  - Label xả: joy precision 0.6 recall 0.5, nhiễu (chỉ 1 mẫu sai)
  - Delta vs parent: -0.07 (giảm) -> thọ khổ cần quán
  ```
- **Tiêu chí "không vô ích":** Nếu bỏ Thọ, MetaAgent sửa đều tất cả label hoặc sửa label ít sai nhất -> overfit. Ablation phải tăng `sửa sai rate`.

#### c) Quán Tâm (cittānupassanā) - Quán tâm tham/sân/si

- **Tinh thần:** Soi chính tâm người quán: có tham (muốn sửa nhiều), sân (ghét 1 class), si (lặp lại vô minh).
- **Trong HyperAgents:**
  - Patch history 3 gen (`meta_agent.py:50-68` đã có nhưng chưa phân tích)
  - Lineage `loop.py:240 select_parent` + `archive.jsonl`
  - Tự vấn: "2 gen trước đều sửa prompt, hiệu quả 0 -> tâm đang si (chấp vào 1 giả thuyết)"
- **Output:** `Mind Audit`:
  ```
  - Đã thử: gen1 thêm "ONLY label" (score 0.53->0.60 +), gen2 thêm ví dụ fear (0.60->0.55 -)
  - Bias hiện tại: tham sửa prompt, bỏ qua parser
  - Cảnh báo: không lặp lại diff Jaccard >0.8 với gen2
  ```
- **Tiêu chí "không vô ích":** Nếu bỏ Tâm, tỷ lệ `patch lặp lại` và `git apply fail` (`loop.py:375`) tăng.

#### d) Quán Pháp (dhammānupassanā) - Quán pháp nhân duyên

- **Tinh thần:** Thấy quy luật: 5 triền cái, 12 nhân duyên -> trong code là taxonomy lỗi và nhân quả.
- **Trong HyperAgents:**
  - Phân loại lỗi: `parse_error` (JSON không trích được `python/task_agent.py:59 extract_jsons`), `rule_order` (factory rule `overdue>0` phải trước), `instruction_following` (trả lời dài), `reasoning` (hiểu sai scenario)
  - Nhân duyên: `instruction mơ hồ -> LLM hedges -> extract_jsons lấy sai -> prediction None`
  - Nguyên tắc: vô thường (đừng chấp patch cũ tốt), vô ngã (lỗi có thể ở `task_agent.py` hoặc `dataset.py` hoặc `harness`)
- **Output:** `Root Cause + Fix Plan`:
  ```
  - Căn nguyên: rule_order, 3/3 failed rebalance do model không check max-min load >0.55
  - Giả thuyết duy nhất: thêm explicit check "calculate max-min load first" trong prompt TaskAgent
  - Falsification: nếu fix đúng, rebalance recall phải >0.5 ở gen sau, nếu không thì bác bỏ
  ```
- **Tiêu chí "không vô ích":** Nếu bỏ Pháp, fix sẽ sửa ngọn (đổi ví dụ) không chạm gốc -> delta ~0. Ablation phải cho delta thấp hơn.

---

## 3. Kiến trúc đề xuất

### 3.1 File mới / sửa

```
python/
  meta_agent.py                    # giữ nguyên làm baseline
  meta_agent_satipatthana.py       # mới, class SatipatthanaMetaAgent(AgentSystem)
  utils/
    failure_analysis.py            # mới, pure functions: gather_kaya, analyze_vedana, reflect_citta, contemplate_dhamma
  run_meta_agent.py                # sửa: thêm --reflection {baseline,satipatthana}

docs/
  satipatthana-plan.md             # file này
```

### 3.2 Luồng `SatipatthanaMetaAgent.forward()`

```
forward(repo_path, eval_path, iterations_left)
  │
  ├─ 1. gather_kaya(eval_path, repo_path)
  │     -> Evidence Bundle (failed/passed samples + reasoning + task_agent.py)
  │
  ├─ 2. analyze_vedana(report_data, archive)
  │     -> Signal Map (per-label khổ, systematic vs noise)
  │
  ├─ 3. reflect_citta(eval_path, archive)
  │     -> Mind Audit (patch history + bias)
  │
  ├─ 4. contemplate_dhamma(kaya, vedana)
  │     -> Root Cause + 1 hypothesis + falsification
  │
  └─ 5. build_4phase_prompt(kaya, vedana, citta, dhamma, task_agent_source, iterations_left)
        -> chat_with_agent(...) với 4 cửa kiểm (gate) ép LLM trích dẫn id
        -> editor tool như cũ (str_replace/create)
```

**4 Gate trước khi edit (chống sửa sai):**
1. Thân gate: mọi claim phải có `id` trong Evidence Bundle
2. Thọ gate: chỉ sửa label có `recall < 0.5` và `n>=2` failed (systematic)
3. Tâm gate: diff mới Jaccard <0.8 so với 3 patch cũ
4. Pháp gate: fix phải nêu `falsification` (làm sao biết sai nếu giả thuyết sai)

### 3.3 Prompt 4 pha (ép grounding)

```
Bạn là MetaAgent tu tập Tứ Niệm Xứ.

# Pha 1 - Quán Thân: Liệt kê 3 failed nguyên văn (id, input, pred, gt, reasoning trích)
# Pha 2 - Quán Thọ: Bảng per-label, chỉ ra khổ hệ thống vs nhiễu, delta vs parent
# Pha 3 - Quán Tâm: 3 patch trước đã thử gì, bias gì, cấm lặp lại
# Pha 4 - Quán Pháp: Phân loại lỗi, chọn 1 căn nguyên duy nhất, đề xuất 1 fix tối thiểu + cách kiểm chứng

Sau đó mới được gọi editor tool. Mỗi pha phải trích dẫn id/bằng chứng.
```

Token ước tính: +1200-1500 tokens so với baseline, chấp nhận được với `openrouter/nidia/menetron-3.5` (limit >8k, Ollama cũ 4096 `python/agent/llm.py:208`).

### 3.4 Tích hợp loop

- `python/loop.py:395 run_meta_agent()` truyền thêm `--reflection` env var
- `python/run_meta_agent.py:29` chọn class theo flag
- Rust: chưa cần port ngay, chỉ Python để chứng minh; nếu hiệu quả sẽ port sang `rust/src/agent/meta_agent.rs:17`

---

## 4. Thực nghiệm local để chứng minh cải thiện

### 4.1 Domain chọn

> **Chốt:** Chạy OpenRouter `nidia/menetron-3.5` (free, 20 req/min) nên ưu tiên domain **khó với model 4B**, không cho headroom ảo.
- **Chính: `rust`** (`python/domains/rust/dataset.py:1` 20 train/15 val, 3 label `compiles/borrow_error/type_error`): phải hiểu borrow checker, không có rule liệt kê sẵn trong prompt. Baseline 4B thường 0.45-0.55, headroom lớn, phù hợp chứng minh Tứ Niệm Xứ.
- **Phụ: `factory`** (5-class rule-based, `python/domains/factory/dataset.py:6`) giữ để đối chứng — rule đã nằm trong prompt (`factory/utils.py:19`) nên model mạnh dễ đạt 0.7-0.8, dễ bão hòa, chỉ dùng để test ablation nếu cần.
- **Dự phòng công khai:** `arc_challenge` (sẽ tạo `python/domains/arc_challenge/` nhúng 50 mẫu public AllenAI ARC nếu cần domain hoàn toàn công khai, MIT license).

Cả 3 chạy local không cần CSV ngoại trừ ARC nhúng sẵn, `harness.py:15 get_dataset` hỗ trợ.

### 4.2 Cấu hình OpenRouter Nidia Menetron 3.5

- **Model:** `openrouter/nidia/menetron-3.5` (chốt theo yêu cầu, free tier, thay `ollama/llama3.2` trong plan cũ)
  - `.env`: `OPENROUTER_API_KEY=sk-or-...` + `MODEL_NAME=openrouter/nidia/menetron-3.5`
  - `python/agent/llm.py:193` tự set `api_base=OPENROUTER_BASE_URL` khi prefix `openrouter/`
- **Rate limit free:** 20 req/min -> **bắt buộc `--num-workers 1`** (README khuyến nghị)
- `max_generation=4`, `num_samples=15` (rẻ, đủ pattern), `subset=_train` cho `rust`/`factory`
- 2 run A/B cùng model, cùng seed, khác `reflection` mode

```bash
# Baseline (rust, Nidia Menetron 3.5)
python python/loop.py --domain rust --model openrouter/nidia/menetron-3.5 --max-generation 4 --num-samples 15 --num-workers 1 --verbose

# Satipatthana (sau khi code xong)
python python/loop.py --domain rust --model openrouter/nidia/menetron-3.5 --max-generation 4 --num-samples 15 --num-workers 1 --verbose
# Hoặc standalone: python python/run_meta_agent.py --reflection satipatthana --model openrouter/nidia/menetron-3.5 ...
```

### 4.3 Metric thành công

| Metric | Định nghĩa | Nguồn | Tiêu chí pass |
|---|---|---|---|
| **A. Delta accuracy** | `overall_accuracy_satipatthana - overall_accuracy_baseline` ở gen tốt nhất | `archive.jsonl` + `report.json:52` | > +0.05 trên factory hoặc emotion (ít nhất 1 domain) |
| **B. Tỷ lệ sửa sai** | `số gen score < parent` / `tổng gen` | `loop.py:452 delta` | Giảm >= 30% so với baseline |
| **C. Patch lặp** | Jaccard diff >0.8 với 3 patch cũ | `model_patch.diff` | Giảm về 0 |
| **D. Ablation** | Tắt từng xứ (chỉ Thân, chỉ Thân+Thọ, full 4) | 3 run ablation | Mỗi xứ thêm vào phải tăng A hoặc giảm B, chứng minh không vô ích |

### 4.4 Quy trình ablation (chứng minh không vô ích)

1. Run A0: baseline (`meta_agent.py`)
2. Run A1: chỉ Thân (evidence bundle)
3. Run A2: Thân+Thọ (evidence + signal map)
4. Run A3: Thân+Thọ+Tâm (thêm mind audit)
5. Run A4: full 4 (thêm pháp)

Kỳ vọng: A1>A0, A2>A1, A4>A3, nếu xứ nào không tăng thì định nghĩa vô ích -> sửa lại.

### 4.5 Thời gian & tài nguyên

- Mỗi run 4 gen x 15 samples x 2 workers ~ 10-15 phút trên Ollama local (tùy model)
- Tổng 6 run (2 domain x 3 ablation) ~ 90 phút, có thể chạy qua đêm
- Lưu output `outputs_local/run_*` để so sánh `best_task_agent.py` và `archive.jsonl`

---

## 5. Rủi ro & giảm thiểu

| Rủi ro | Giảm thiểu |
|---|---|
| Token vượt limit (`llm.py:208 max_tokens 4096` cho Ollama) | Cắt Evidence Bundle 3 failed + 2 passed, mỗi sample <200 chars; OpenRouter Nidia limit cao hơn nên an toàn |
| LLM yếu, không làm được 4 pha reasoning | Nidia Menetron 3.5 đã test tool-use tốt; nếu fail thì fallback `openrouter/qwen/qwen3-8b:free` |
| Factory/Emotion bão hòa với model free mạnh (>0.8) | Chuyển sang `rust` (không có rule sẵn, baseline 0.45-0.55) làm domain chính |
| OpenRouter free rate-limit 20 req/min | Bắt buộc `--num-workers 1`, không chạy song song 2 run cùng lúc |
| Patch vẫn fail syntax `run_meta_agent.py:42 ast.parse` | Gate 4 ép fix tối thiểu, chỉ `str_replace` 1 đoạn |
| Rust port lệch | Chỉ chứng minh Python trước, Rust sau |

---

## 6. Lộ trình

- [x] **Plan này** (`docs/satipatthana-plan.md`)
- [ ] **Phase 1 - Code:** `utils/failure_analysis.py` + `meta_agent_satipatthana.py` + patch `run_meta_agent.py`
- [ ] **Phase 2 - Smoke test:** 1 gen factory local, check Evidence Bundle in `meta_agent_chat_history.md`
- [ ] **Phase 3 - A/B test:** 2 run factory 4 gen baseline vs satipatthana, so sánh metric A/B/C
- [ ] **Phase 4 - Ablation:** 3 run tắt từng xứ, chứng minh không vô ích
- [ ] **Phase 5 - Tổng kết:** `docs/satipatthana-results.md` + quyết định có merge / port Rust không

---

## 7. Quyết định cần chốt trước khi code

1. Đồng ý 4 định nghĩa vận hành ở §2.2? Nếu muốn đổi tên (ví dụ Thọ = confidence calibration) thì sửa plan trước.
2. Chốt domain chính `rust` + phụ `factory` (hoặc thêm `arc_challenge` public)?
3. Chốt model `openrouter/nidia/menetron-3.5` với `--num-workers 1`?
4. Cho phép MetaAgent dùng thêm `bash` tool để tự test hypothesis trước khi patch? (hiện chỉ `editor`)

> Sau khi chốt, sẽ tiến hành Phase 1 và chạy smoke test ngay.
