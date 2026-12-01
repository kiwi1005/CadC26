# 研究狀態與決策索引

本頁只保留目前仍會影響下一輪實驗的結論。完整計畫、ablation、失敗證據與歷史數值保留在 [`archive/2026-08/`](archive/2026-08/)；仍在使用的紀錄位於 [`active/`](active/)。

## 當前結論

### 1. Deterministic QoR tail：KEEP

group-first BFOD 先執行既有 `frame_core_lns` 的 bounded S6，再以 S7 重用 sparse-region 與 boundary operator；所有候選仍須 hard feasible、boundary / grouping / MIB 不回退且 uncapped cost 嚴格下降。

- 五案診斷（70、89、90、94、97）：全部 KEEP、全部 hard feasible，cost 均下降。
- integrated large15：mean capped cost `8.523840 → 7.884219`；mean uncapped cost `14.339405 → 10.780229`；hard feasible `15/15`。
- capped cases `5 → 4`：Case92 從 S6 的 uncapped `10.192877` 降至 `9.789544`，形成新增 cap crossing。

證據：[`active/autonomous_qor_loop_2026-08-20.md`](active/autonomous_qor_loop_2026-08-20.md)。下一個問題限縮為 capped IDs 89、90、94、99 的 residual debt，一次只測一個既有 deterministic operator。

### 2. P12 model-first direct generation：REJECT，路徑關閉

- frozen strict G1A：anchor-only、K=4、512 sources，共 `0/2048` hard-feasible programs；主要為 `ANCHOR_CONTRADICTION`。
- corrected relation-extension 小型診斷：raw compile `2/8`；repair-assisted `8/8` 需 0–72 次 topology flips，屬 search，不能計入 one-shot gate。
- `t=0.6` partial-context fine-tune：source success `2/4 → 2/4`、program success `8/16 → 8/16`，loss 下降但 exact compile 未改善。

結論是 global relation / anchor consistency representation ceiling。未達 frozen 80% direct-compile floor前，不啟動 Phase 3 preference、更多資料、更多 steps、fallback 或 topology adaptation。

證據：[`p12_g1a_direct_generation_compile_decision_2026-08-15.md`](archive/2026-08/p12_g1a_direct_generation_compile_decision_2026-08-15.md)、[`p12_relation_extension_direct_pilot_2026-08-18.md`](archive/2026-08/p12_relation_extension_direct_pilot_2026-08-18.md)、[`p12_t06_partial_reconstruction_pilot_2026-08-18.md`](archive/2026-08/p12_t06_partial_reconstruction_pilot_2026-08-18.md)。

### 3. CCRL repair ordering：模型有效，但 runtime 整合 REJECT

- corrected Gate D：Top-4 inverse-action recall `91.81%`、hard-feasible decode `96.96%`；歷史 99% gate 仍記為 REJECT，使用者裁定的研究門檻 95% 為 PASS。
- corruption states 確有排序能力，但 P8 incumbent states 的 deterministic canonical order 首次成功中位數只有 2 次 decode；CCRL 在各 budget 只與 canonical 打平。
- 因真 solver state 不存在足夠排序紅利，停止 CCRL 排序整合與 10K / 50K scaling；`ContactRepairModel` 僅保留為 residual head / curriculum 起點。

證據：[`ccrl_gate_d_decision_provenance_2026-08-15.md`](archive/2026-08/ccrl_gate_d_decision_provenance_2026-08-15.md)、[`ccrl_solver_state_battle_2026-08-15.md`](archive/2026-08/ccrl_solver_state_battle_2026-08-15.md)、[`ccrl_p8_state_battle_2026-08-15.md`](archive/2026-08/ccrl_p8_state_battle_2026-08-15.md)。

## 精簡決策索引

| 主題 | 決策 | 關鍵證據 |
| --- | --- | --- |
| pool-100K structure scaling | KEEP 作為 G1 起點 | large15 `8.822391 → 8.720192`，uncapped `8/15 → 10/15`；[紀錄](archive/2026-08/phase1_data_scaling_decision_2026-08-15.md) |
| P12 strict direct generation | REJECT | `0/2048` compile；[紀錄](archive/2026-08/p12_g1a_direct_generation_compile_decision_2026-08-15.md) |
| relation-extension probe | KEEP AS DIAGNOSTIC，production REJECT | raw `2/8`，repair `8/8` 依賴 search；[紀錄](archive/2026-08/p12_relation_extension_direct_pilot_2026-08-18.md) |
| partial-context fine-tune | REJECT | exact compile 無改善；[紀錄](archive/2026-08/p12_t06_partial_reconstruction_pilot_2026-08-18.md) |
| CCRL Gate D | PASS（95% 研究門檻） | historical 99% 仍 REJECT；[紀錄](archive/2026-08/ccrl_gate_d_decision_provenance_2026-08-15.md) |
| CCRL solver integration | REJECT | P8 canonical median 2 decodes；[紀錄](archive/2026-08/ccrl_p8_state_battle_2026-08-15.md) |
| Case70 P10 / BFOD | KEEP deterministic operator，HOLD promotion | Case70 P10 winner `8.642094`；[active 紀錄](active/hcfp5090_bfod_v1_p10_progress_2026-08-14.md) |
| post-winner MIB local repair | REJECT | `generated=0`、`admitted=0`；同上 |
| group-first S6 frame tail | KEEP sidecar | large15 QoR 改善，cap count 不變；[active 紀錄](active/autonomous_qor_loop_2026-08-20.md) |
| S7 sparse-region + boundary tail | KEEP sidecar | large15 `5 → 4` capped，Case92 `9.789544`；[active 紀錄](active/autonomous_qor_loop_2026-08-20.md) |

## 下一個可證偽問題

目前最小且資訊量最高的下一步，是對仍 capped 的 89、90、94、99 各自沿已量測 residual debt 測一個既有 deterministic operator；不新增 learned expert、通用 repair framework 或 production integration。

每輪報告維持：Hypothesis、Changed、Experiment、Result、Decision、Next experiment；`exit 0` 不等於 QoR 成功，本機 hard-feasible / benchmark 也不等於官方 hidden-checker qualification。
