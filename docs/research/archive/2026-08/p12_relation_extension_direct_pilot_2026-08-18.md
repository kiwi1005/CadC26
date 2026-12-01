# P12 relation-extension direct-generation diagnostic

## Hypothesis

檢查 G1A 的 0/2048 有多少來自三層 protocol 缺陷：sampler 吃錯了介面
（Sinkhorn assignment matrix 只被 induced relation NLL 間接監督）、compile 用
spacing=0（與 repo incumbent 的 1e-5 慣例衝突，float32 接觸誤差被 float64
verifier 讀成 overlap）、one-shot exact pack 對 SP 完美性零容忍（無 bounded
cleanup）。Strict G1A 歸因只計 `max_flips=0` 的 raw compile；relation flip repair
結果只作診斷，不得覆蓋 frozen gate。

## Changed

- `src/hcfp/topology/longest_path_pack.py`：新增 `AnchorContradiction(ValueError)`
  （攜帶 offending chain），三處失敗點改 raise 此型別；message text 不變，
  `_classify_value_error` 分類語義不變。additive，測試全過。
- `scripts/probe_direct_generation_map.py`：MAP（K=1 無 Gumbel）compile 診斷。
- `scripts/probe_direct_generation_relations.py`：從受訓的 `precedence_logits`
  （L/R/U/D）以 Copeland linear extension 建 Γ+/Γ−；preplaced-preplaced 關係由
  exact 座標強制；spacing=1e-5；anchor contradiction 時做 bounded lookahead
  relation flip repair（以模型自身 per-pair confidence 選 edge、一階 lookahead
  選 flip、preplaced 序不變守衛、flip 耗盡單次清空重試）；compiled placement
  以 `exact_metrics` + `attribute_score` 記分。
- 未改模型、未改訓練、未改 decoder 主語義。

## Experiment

前 8 個 source-heldout 106–120 cases（seed 6501），clean 與 anchor-only 兩種輸入，
K=1 MAP。先跑 strict `max_flips=0`，再以 `max_flips=120` 測量 repair ceiling。

## Result

| 指標 | G1A (舊 protocol) | 本次 (clean) | 本次 (masked) |
| --- | --- | --- | --- |
| strict raw compile (`max_flips=0`) | 0/512 sources | **2/8** | **2/8** |
| repair-assisted compile | — | **8/8** | **8/8** |
| 所需 flips | — | 0–48 | 0–72 |
| head top-1 relation acc | — | 0.974–0.981 | 0.976–0.981 |
| induced SP relation acc | — | 0.974–0.980 | 0.971–0.980 |

失敗解剖（G1A 1,644 個 ANCHOR_CONTRADICTION 全部同文）：「fixed coordinates
contradict sequence constraints」= sampled SP 與 preplaced 座標的確定性順序矛盾，
不是 area/aspect/fixed-shape。G1A 的 K=4 樣本平均 LL −981.9（uniform baseline
約 −551）→ temperature-1.0 Gumbel 在 log-prob 空間產生近隨機排列；「0% 重複
topology」是隨機性證據而非多樣性證據。masked 與 clean 的 head 準確度幾乎相同
→ masked input 不是 G1A 的失敗原因。

QoR（uncapped log cost，8 cases）：

- 本方案 2.40–2.75；fp_sol reference 0.61–1.29。
- 組成：hpwl_gap +0.32–0.61、bbox area_gap +1.0–2.1、soft violations 52–74
  （fp_sol 22–44）。官方空間 verify 全過（hard feasible）。

## Decision

**REJECT（strict direct generation）；KEEP AS DIAGNOSTIC（relation probe）。**
sampler 與 spacing 修正把 raw compile 提到 25%（2/8），但仍低於 G1 預凍結的
80% floor。8/8 來自 0–72 次 model-guided topology flips；這是 topology
adaptation/search，不是 one-shot model compile，不能推翻 G1A REJECT 或授權
Phase 3 preference training。它只證明 precedence head 含有可供 repair 使用的
局部訊號。

歸因：bbox gap（+1.0–2.1）最大——one-shot pack 在無界畫布上取 longest-path
下包絡，outline head 預測完全未被 compile 消費（dead path）；HPWL gap 隨之；
soft violations 來自 generation 端未消費 boundary/grouping/MIB heads。

## Follow-up ablation（同 8 cases）

| 變體 | 說明 | area_gap | uncapped |
| --- | --- | --- | --- |
| A | model topology + model aspect + repair | +1.04–2.10 | 2.40–2.75 |
| B | model topology + oracle aspect（label 形狀） | +1.63–2.49 | 2.62–2.83 |
| K4 | temp=0.5 relation-noise 4 樣本取 best | +1.45–1.82 | 2.56–2.67 |

- **Aspect 不是瓶頸**：oracle shapes（B）幾乎不改善 area——bbox spread 來自
  topology 品質。outline compaction 方向撤案（lower envelope 對固定 SP 已是
  最緊 packing，平移壓縮無空間）。
- **採樣多樣性不是槓桿**：K=4 best-of-K 只改善 0.00–0.10；4/4 樣本是在
  repair-assisted 路徑 compile，不能計入 strict model-only rate。
- **fp_sol 參考本身非法**：label placements 有 59–128 對 overlapping blocks
  （fp_sol 非 official-feasible；`raw_preplaced_validated` 管道容忍）。直接
  lane 必須產出合法 placement，其 bbox 下限高於 fp_sol 的非法緊湊解，兩者
  比較非 like-for-like。
- Oracle-topology ceiling 測量受阻：label relation graph 因 diagonal pairs
  的 L∪U 雙向合法（非偏序）與 overlap pairs 無 relation，無法構造唯一 oracle
  SP；（x-sort, y-sort）導出 SP 在 anchor 鏈上矛盾。留待 anchor-forced
  linear extension + strict-gap movable relations 重構。

診斷歸因：repair-assisted placement 的 **area gap = topology 品質 bound**
（induced relation acc 97.5% 對 lower-envelope decoder 仍太鬆）。這不改變 strict
gate 的首要失敗：raw hard-feasible rate 只有 25%。

## Next experiment（更新）

回到 frozen 順序：只做既定的最小 `t=0.6` partial-context fine-tune，先過同一
四-source raw compile kill gate；不得使用 relation flips 計成功。未達 80% 前，
不啟動 Phase 3 exact-score preference、512-case repair gate 或其他模型擴張。

收斂後已移除 relation-repair probe 與其 production-side chain instrumentation；
本文件保留 strict/raw 與 repair-assisted 結果，避免 rejected 診斷路徑成為常駐 API。

未解決（記錄不阻斷）：G1 10K/2K manifest 未接進 `iter_floorset_lite`（無
manifest/denylist 參數）；CCRL corruption 語言只有 C0/C1/C2（mask block/
subtree/aspect/shuffle 未實作）；P12 t=0.6 舊 pilot 的「pure overlap」失敗與
exact packer 的數學性質矛盾，疑似 proxy 路徑 artifact，其 REJECT 需複查。
