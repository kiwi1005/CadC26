# CadC26 / HCFP-5090

本專案是 ICCAD 2026 FloorSet Challenge 的研究型 floorplanning solver，目標依序為：提升 strict FloorSet QoR、改善 106–120 blocks 高權重案例、增加穿越官方 cost cap 的案例，同時維持 hard feasibility。

這不是通用 floorplanning framework。研究預設採用「矛盾 → 假設 → 最小實驗 → 指標 → KEEP / MODIFY / REJECT」，正式 submission 路徑只接納通過 exact gate 的方法。

## 目前狀態

- 正式入口為 [`submission/optimizer.py`](submission/optimizer.py) 的 `solve()`；JSON stdin/stdout 包裝為 [`submission/binary_main.py`](submission/binary_main.py)。
- 預設 runtime 使用 verified analytic lane，候選失敗或違反 hard constraints 時保留 hard-feasible fallback；learned checkpoint 為明確 opt-in。
- P12 model-first direct generation 已收斂為 **REJECT**：strict G1A 為 `0/2048`；修正後的小型診斷仍未達 frozen 80% compile gate，partial-context fine-tune 也沒有增加 raw compile success。該路徑未接入 submission。
- deterministic group-first tail 為 **KEEP**：S6 後接既有 sparse-region 與 boundary operator，large15 mean capped cost `8.523840 → 7.884219`，hard feasible `15/15`，capped cases `5 → 4`；Case92 跨至 `9.789544`。
- CCRL 已完成研究仲裁：Gate D 證明模型具 repair-action generalization，但 P8 solver states 的 canonical order 中位數只需 2 次 decode，因此排序整合與資料 scaling 為 **REJECT**。

完整指標與決策索引見 [`docs/research/README.md`](docs/research/README.md)；目前程式資料流與邊界見 [`docs/architecture.md`](docs/architecture.md)。

## 最小執行

需求：Python 3.11+、PyTorch 2.11+。

```bash
PYTHONPATH=src python -m hcfp demo --device cpu --json
PYTHONPATH=src python -m pytest -q tests/test_cli.py tests/test_submission.py
```

安裝為本地 CLI 後可改用：

```bash
python -m pip install -e .
hcfp demo --device auto --json
```

正式 optimizer 可直接 import：

```python
from submission.optimizer import solve
```

需要獨立程序時：

```bash
python submission/binary_main.py < case.json
```

輸入欄位依序為 `block_count`、`area_targets`、`b2b_connectivity`、`p2b_connectivity`、`pins_pos`、`constraints`、`target_positions`；輸出為 `{"placements": [[x, y, w, h], ...]}`。

## 目錄入口

| 路徑 | 用途 |
| --- | --- |
| `src/hcfp/` | solver、geometry、candidate generation、exact verification 與研究模型 |
| `submission/` | 官方 `solve()` 與 JSON binary 入口 |
| `scripts/` | benchmark、training、audit 與一次性研究 runner |
| `tests/` | solver 邊界與各研究元件的定向測試 |
| `artifacts/` | dataset、checkpoint、benchmark 與實驗證據；不納入文件重排 |
| `docs/research/active/` | 仍在使用的研究紀錄 |
| `docs/research/archive/2026-08/` | 已結案計畫、ablation 與 negative results |
| `docs/archive/design-2026-08-01/` | 舊 greenfield 設計包，僅供歷史參考 |

## 不變條件

- 保持官方 `solve()` contract。
- 保持合法面積與 non-overlap。
- preplaced `(x, y, w, h)` 必須逐值保留。
- fixed-shape `(w, h)` 必須逐值保留。
- 不以 validation case ID 或 solution fingerprint 特化 solver，也不使用官方 validation solutions 訓練。
- 已知可行 incumbent / fallback 不因實驗候選而退化。

本機研究以 RTX 5090 為主；contest-safe 路徑以官方 A100 環境為邊界，不依賴網路、FP8、persistent worker、CUDA Graph、Shapely 或 SciPy。
