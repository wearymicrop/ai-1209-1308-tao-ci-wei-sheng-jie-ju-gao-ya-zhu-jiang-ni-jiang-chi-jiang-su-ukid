# `slipcast_sync` 数据契约与接口规范

## 1. 核心数据契约

### 1.1 `CalibrationProfile` (`kiln_checkpoint.contracts`)

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `profile_id` | `str` | 标定版本标识（如 `cal-2026-r1`） |
| `rev_seq` | `int` | 乐观锁单调修订序号 |
| `gravity_base` | `float` | 泥浆比重参考中心（g/cm3） |
| `thixotropy_base` | `float` | 泥浆触变指数参考中心 |
| `pressure_base` | `float` | 高压注浆压差参考中心（bar） |
| `channel_spans` | `tuple[float, float, float]` | 三个工艺通道的标准缩放跨度 |
| `span_floor` | `float` | 零方差保护阈值 |
| `step_eta` | `float` | 基础梯度学习步长 |
| `decay_beta` | `float` | 随累计步数衰减的系数（0 < beta <= 1） |
| `clip_radius` | `float` | 梯度范数裁剪上限 |
| `crack_residual_cap` | `float` | 模腔微裂残差告警门限 |
| `thick_wall_bar_min` | `float` | 厚壁高压合法工况最低压力阈值（bar） |

### 1.2 `StationReading` (`slurry_intake.contracts`)

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `reading_key` | `str` | 采集帧唯一主键（用于确定性排序） |
| `bench_id` | `str` | 注浆台架编号 |
| `mold_slot` | `str` | 模具工位号（空槽标记 `EMPTY`） |
| `epoch_sec` | `int` | 采样秒级时间戳 |
| `specific_gravity` | `float` | 泥浆比重（g/cm3） |
| `thixotropy_idx` | `float` | 触变性指标 |
| `injection_bar` | `float` | 注浆压差（bar） |
| `absorption_rate` | `float` | 实测吃浆速率（mm/min^0.5） |
| `slot_empty` | `bool` | 是否为空模填充槽位 |
| `batch_lot` | `str` | 所属泥浆注浆批次分片 |

### 1.3 `MoldAggregateReport` (`mold_combine.contracts`)

包含 `profile_id`、`batch_lots`、`valid_rows`、`weight_total`、`feat_means`、`feat_variances`、`rate_mean`、`rate_variance`、`grad_coeffs`、`grad_offset` 与 `weighted_mse`，内部附带可结合的 `ScaledMomentBlock` 供跨微批无损合并。

## 2. SQLite WAL 表设计 (`kiln_checkpoint`)

- `cast_calibration_vers`：保存标定版本配置、当前激活标志与 `rev_seq` 乐观锁字段；同一 `profile_id` 升版时主行保存当前激活修订的规格。
- `cast_calibration_revisions`：**同名标定的每一代修订不可变留存**（主键 `(profile_id, rev_seq)`），含 `range_fingerprint`（基准中心 + 通道跨度 + 零方差门限的规范哈希）与状态 `ACTIVE/STAGED/RETIRED/ABANDONED`。同名改量程不再覆盖旧量程规格，旧版可精确回切。
- `cast_ckpt_snapshots`：保存按递增序号排列的模型系数、截距、衰减步数、已见样本数与提交/撤回状态；每条快照带 `rev_seq`，检查点链按 `(profile_id, rev_seq)` 隔离，回切某修订即恢复该链队首的原权重与步数。
- `cast_receipt_log`：记录提交键、载荷摘要与检查点指针，保证重复提交幂等。
- `cast_isolated_molds`：记录因微裂泄压被隔离或降权的工位与残差评分。
- `cast_event_journal`：记录版本发布、量程迁移、影子证据、版本切换、灰度晋升、切换驳回、检查点推进与撤回回滚的审计事件。
- `cast_rollout_evidence`：按 `(profile_id, rev_seq)` 累积 STAGED 修订的影子预测误差证据（样本数、加权绝对/平方误差、旧版基线误差）。
- `cast_switch_log`：记录每次切换/晋升/中止/驳回的动作、方向（from/to rev）、成败、原因与完整判定依据（门限检查、恢复快照、量程指纹、对齐变换）。
- `cast_meta`：保存全局在线指针 `active_pointer = {profile_id, rev_seq}`。指针翻转、主行规格更新与修订状态变更在同一 SQLite 事务内完成；任一前置校验失败或语句异常均整体回滚，旧版继续在线。

## 3. HTTP 接口规范

- `GET /healthz` -> `200 {"healthy": true, "profile_id": "...", "rev_seq": N, "snapshot_id": "...", "decay_step": N, "range_fingerprint": "..."}`
- `GET /routes` -> `200 {"endpoints": [...]}`
- `GET /api/calibration` -> `200 {CalibrationProfile JSON}`；支持查询参数 `?profile_id=...&rev_seq=N` 读取任意历史修订规格。
- `GET /api/calibration/versions`（别名 `/api/calibration/list`）-> `200 {"active_pointer": {...}, "versions": [{profile_id, rev_seq, range_fingerprint, status, spec, head_snapshot, rollout_evidence}], "switch_log": [...]}`
- `GET /api/calibration/switch-log`、`GET /api/events`（别名 `/api/journal`）-> 切换日志与完整事件流水。
- `GET /api/molds/isolated` -> `200 {"total": N, "molds": [...]}`
- `POST /api/calibration/publish` -> 请求体为 `CalibrationProfile` JSON，可附加 `expected_rev`、`activate`（默认 true）、`stage`（true 时登记为 STAGED 影子灰度且不改动在线版本）、`port_weights`（默认 true，跨量程仿射迁移前驱权重）；返回发布结果、迁移快照与变换依据。
- `POST /api/calibration/switch`（别名 `/api/calibration/activate`）-> `{profile_id, rev_seq?（缺省取该名最新修订）, expected_profile_id?, expected_rev_seq?, reason?, basis?}`；原子切换到指定修订并恢复其检查点权重与步数；目标缺失 `404 RESOURCE_MISSING`，乐观锁冲突 `409 LOCK_CONFLICT`，失败均保留旧版并写 `CALIBRATION_SWITCH_REJECTED`。
- `POST /api/calibration/evaluate` -> `{profile_id, rev_seq, thresholds?}` 返回证据门限报告（每项检查的 actual/threshold/passed/detail 与 `decision=PROMOTE|HOLD`）。
- `POST /api/calibration/promote` -> `{profile_id, rev_seq, force?, thresholds?, reason?}`；门限未过且未 `force` 时返回 `decision=HELD` 且不切换（记录 ok=false 的 PROMOTE 日志）；通过后执行与 switch 相同的原子切换并写 `CALIBRATION_PROMOTED`。
- `POST /api/calibration/abort` -> 将 STAGED 修订置为 `ABANDONED`，在线版本不变。
- `POST /api/cast/submit` -> 提交 `submit_id`, `cutoff_start`, `cutoff_end`, `readings`，可选 `chunk_size`、`profile_id`、`rev_seq`、`rollout_thresholds`；返回合并统计、衰减更新参数与快照 ID。对 STAGED 修订提交时额外返回 `rollout`（累积证据、旧版基线与门限报告），证据经同一批次入口累积。
- `POST /api/cast/predict` -> 只读预测探针：`{cutoff_start, cutoff_end, readings, profile_id?, rev_seq?}`，返回逐帧 `z_vector`、预测/实测速率、加权 MAE/MSE 与锚点权重步数，不写检查点。
- `POST /api/cast/audit` -> 提交 `cutoff_start`, `cutoff_end`, `readings`（可选 `profile_id`）；返回五态等价误差与吃浆速率对账结果。
- `POST /api/cast/rollback` -> 提交 `batch_lot`, `reason`（可选 `profile_id`, `rev_seq`）；撤回异常分片并返回回滚后检查点。

## 4. 同名改量程的切换与灰度协议

1. **升版留痕**：同名标定以更大 `rev_seq` 发布；旧规格进入 `cast_calibration_revisions` 不可变留存，每个修订拥有独立检查点链。
2. **量程对齐**：若新修订仅改变基准中心/通道跨度，系统按
   `c'_i = c_i · s_new_i / s_old_i`、`o' = o + Σ c_i · (b_new_i − b_old_i) / s_old_i`
   将前驱权重仿射迁移到新坐标，迁移快照继承原衰减步数；同一物理读数在新旧量程下的预测保持一致（误差仅浮点级）。朴素地用旧权重配新跨度会产生约一个数量级的 MAE 漂移。
3. **影子取证**：新量程可先以 `STAGED` 运行，生产预测仍走在线旧修订；新样本通过既有 `/api/cast/submit`（或 CLI `cal-*` 等价流程）进入新修订链训练，同时累积带权重的预测误差与旧版基线误差。
4. **门限切换**：晋升门限默认要求 `samples ≥ 8`、`weight_total ≥ 1`、加权 MAE ≤ 0.25、相对旧版 MAE 比 ≤ 1.25（均可按请求覆盖）。门限报告逐项给出依据；不满足则 `HOLD`，旧版继续出数，避免“等齐全部新样本”的延迟与“过早启用”的估错。
5. **回切续训**：对任意历史修订执行 switch 即事务性翻转在线指针并恢复该链队首快照的 `coeffs/offset/decay_step`；后续提交的 `prior_coeffs/prior_offset/prior_decay_step` 与回切前完全一致，步数在原值上 +1。
6. **可查与性能**：所有切换决策的依据（门限检查、证据统计、对齐变换、恢复快照、操作者原因）落 `cast_switch_log` 与 `cast_event_journal`，经 `GET /api/calibration/versions`、`GET /api/events` 或 CLI `cal-events`/`cal-replay` 核查。切换/证据逻辑不在 `bench` 热路径上，O(N) 复杂度与峰值内存与既有基准持平（`bench --items 2000 --batches 20` 约 70–80 ms、峰值约 104 KB traced）。

CLI 对应入口：`cal-publish`（`--stage` 灰度发布）、`cal-versions`、`cal-switch`、`cal-evaluate`、`cal-promote`（`--force`）、`cal-abort`、`cal-events`、`cal-replay`（端到端故障/切换回放，全部检查通过时退出码 0）。
