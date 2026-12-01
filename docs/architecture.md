# CadC26 實作架構

本文件描述目前 live code，不把歷史設計提案當成已實作功能。研究結論與指標另見 [`research/README.md`](research/README.md)。

## 執行資料流

```text
official tensors / JSON
  → submission/optimizer.py 或 submission/binary_main.py
  → hcfp.runtime.HCFPRuntime
      ├─ 先建立並驗證 safe fallback
      ├─ 無 checkpoint：hcfp.analytic.solve
      │    → official case normalization
      │    → safe_shelf incumbent
      │    → collective dynamics candidate population
      │    → disjunctive projection / BDP
      │    → exact feasibility + incumbent selection
      │    → denormalize + replay hard targets
      └─ HCFP_CHECKPOINT 有效：hcfp.learned.solve
           → learned candidate generation
           → analytic / exact tail
  → runtime 再做 hard-feasibility check
  → candidate 或執行失敗時回傳 verified fallback
```

runtime 的權威邊界位於 [`src/hcfp/runtime.py`](../src/hcfp/runtime.py)；analytic candidate 與 exact incumbent 路徑位於 [`src/hcfp/analytic.py`](../src/hcfp/analytic.py)。研究 runner 不等於正式 promotion。

## 目錄與角色

```text
CadC26/
├── README.md                 中文專案入口
├── AGENTS.md                 英文 Agent 執行契約
├── CONTEXT.md                英文領域術語與邊界
├── src/hcfp/                 solver implementation
│   ├── runtime.py            official contract、fallback、最終 hard gate
│   ├── analytic.py           incumbent、dynamics、projection、exact selection
│   ├── case.py               official input normalization
│   ├── geometry.py           geometry primitives
│   ├── verify.py             hard / soft exact checks
│   ├── learned.py            opt-in learned candidate lane
│   ├── topology/             Sequence-Pair 與 packing primitives
│   ├── constraints/          boundary、contact、MIB construction primitives
│   └── repair/               CCRL state、action、decoder、model sidecar
├── submission/               official optimizer 與 binary wrapper
├── scripts/                  benchmark、audit、training、experiment runners
├── tests/                    定向與整合測試
├── artifacts/                大型資料、checkpoint、結果與圖像
└── docs/
    ├── architecture.md       本文件
    ├── research/
    │   ├── README.md         當前研究結論與決策索引
    │   ├── active/           仍在使用的研究紀錄
    │   └── archive/2026-08/  已結案的計畫與證據
    ├── archive/              歷史設計包
    ├── assets/               文件圖片
    └── evidence/             小型、可版本化證據
```

## 元件責任

| 元件 | 已實作責任 | 不負責 |
| --- | --- | --- |
| `runtime.py` | 官方輸入契約、solver 選擇、fallback、最終 hard gate | 研究方法 promotion 決策 |
| `analytic.py` | safe incumbent、collective dynamics、BDP、exact candidate selection | P12 direct generation |
| `learned.py` | checkpoint 載入後的 opt-in candidate lane，large-case seed families | 無 checkpoint 時的預設執行 |
| `verify.py` | 面積、non-overlap、preplaced、fixed-shape 與 soft violation 計量 | learned proxy 的替代品 |
| `topology/` | Sequence-Pair、longest-path packing 等研究 primitive | 保證 model-only direct compile 成功 |
| `constraints/` | boundary、contact、MIB 的 deterministic construction primitive | 已升級的通用 constraint expert 系統 |
| `repair/` | CCRL 的 state/action/decoder/model 實驗表面 | 正式 solver 的 repair ordering policy |
| `scripts/` | 可重現 audit、training、benchmark 與 bounded experiment | 官方 submission API |

## Solver 邊界不變條件

1. `solve()` 的輸入與輸出形狀保持官方契約。
2. placement 必須滿足合法面積與 non-overlap。
3. preplaced blocks 的 raw `(x, y, w, h)` 在輸出前逐值重放。
4. fixed-shape blocks 的 raw `(w, h)` 在輸出前逐值重放。
5. learned 或 analytic candidate 只有通過 exact hard gate 才能取代 incumbent。
6. 不以 validation case ID、solution fingerprint 或官方 validation solution 特化／訓練。

## 已實作與目前邊界

已實作：

- dependency-light analytic submission lane 與兩層 safe fallback。
- candidate dynamics、BDP / component projection、exact incumbent manager。
- opt-in checkpoint loader，以及 topology、constraint、B*-Tree、contact、boundary 等研究 candidate primitives。
- BFOD / frame-core、CCRL、direct-generation 的 bounded sidecar 與證據 runner。

尚未 promotion／已關閉：

- P12 anchor-only model-first one-shot direct generation 未達 compile gate，未接入 runtime。
- CCRL repair ordering 在真 solver states 沒有可量測紅利，未接入 runtime；不再擴資料。
- deterministic group-first S6 後接 bounded S7 sparse-region / boundary tail，已把 large15 capped cases 從 `5` 降至 `4`；Case92 為新增 cap crossing，整條路徑仍是研究 sidecar。
- boundary、MIB、topology repair experts 與 learned tree policy 並非目前 production 功能。
- official hidden checker、provider runtime 與 submission qualification 不由本機 hard-feasible / QoR 結果取代。

## 穩定路徑

`src/`、`scripts/`、`submission/`、`tests/` 與 `artifacts/` 是現有程式、測試及實驗證據的固定位置；本次文件整理不移動它們。`artifacts/` 可很大且含不可由 Markdown 取代的原始證據，不應因文件歸檔而清理或改名。
