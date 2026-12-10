> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 陶瓷卫生洁具高压注浆泥浆吃浆速率微批梯度累积与批不变 (`slipcast_sync`)

面向陶瓷卫生洁具高压注浆成型车间（多工位树脂模具注浆台架）的泥浆吃浆速率特征标定、多工位精确归约与微批梯度累积引擎。全工程仅依赖 Python 3.11 标准库，支持单条、微批、整批、乱序重排与空模位填充五种形态下严格批不变的统计汇总与参数更新，并通过 SQLite WAL 管理标定版本乐观锁、检查点快照、幂等提交与撤回回滚。

## 快速开始（本机 Python 3.11 直跑）

在项目根目录直接执行标准库测试与命令行工具：

```bash
# 运行 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行 pytest 回归
PYTHONPATH=src pytest -q

# 运行高压注浆工位演示流程
PYTHONPATH=src python3 -m slipcast_sync.cli demo

# 回放同名标定改量程：证据灰度 -> 晋升 -> 回切旧版恢复权重/步数 -> 失败保留旧版
PYTHONPATH=src python3 -m slipcast_sync.cli cal-replay

# 标定修订管理（同名升版保留历代量程规格，原子切换/灰度晋升/审计查询）
# 多命令串联时用 SLIPCAST_WAL_DB 指向同一个持久库（默认 :memory: 每进程独立）
export SLIPCAST_WAL_DB=/tmp/slipcast_demo.sqlite3
rm -f "$SLIPCAST_WAL_DB"*
PYTHONPATH=src python3 -m slipcast_sync.cli cal-versions
# data/slurry_policy_range_r2.json 是同名 cal-2026-r1 改量程（压力跨度 4.0 -> 8.0 bar）的 r2
PYTHONPATH=src python3 -m slipcast_sync.cli cal-publish --file data/slurry_policy_range_r2.json --stage
PYTHONPATH=src python3 -m slipcast_sync.cli cal-switch --profile-id cal-2026-r1 --rev-seq 1
PYTHONPATH=src python3 -m slipcast_sync.cli cal-events
# 不想手工串联时，cal-replay 在单进程内完整回放“升版-取证-晋升-回切-失败保留-分块一致”
PYTHONPATH=src python3 -m slipcast_sync.cli cal-replay

# 运行五态批不变、大偏移与乐观锁回滚故障回放
PYTHONPATH=src python3 -m slipcast_sync.cli fault-replay

# 运行 O(N) 吞吐与内存峰值基准
PYTHONPATH=src python3 -m slipcast_sync.cli bench --items 2000 --batches 20

# 启动 HTTP 诊断与注浆提交服务
PYTHONPATH=src python3 -m slipcast_sync.cli serve --host 127.0.0.1 --port 8000
```

## 子系统分层与依赖方向

七个业务子包按单向无环图组织，所有跨包引用严格收敛至 `contracts` 与 `service` 门面：

- `kiln_checkpoint` (M6)：SQLite WAL 标定版本管理、乐观锁修订校验、检查点持久化、幂等去重与撤回回滚。
- `slurry_intake` (M1)：多工位泥浆压力/流量微批接入、未来时间窗截断与空模位零贡献掩码。
- `viscosity_norm` (M2)：泥浆比重、触变指数与注浆压差按标定版本中心化缩放、指数防溢出与哨兵隔离。
- `mold_combine` (M3)：基于规范主键排序与 `math.fsum` 精确求和的多工位归约及缩放范数统计。
- `cast_accum` (M4)：吃浆速率回归模型微批梯度累积、指数衰减步长调度与标定版本强绑定。
- `crack_gate` (M5)：模腔微裂与泄压异常工位降权或隔离裁决，同时保护厚壁高压成型合法工况。
- `wall_audit` (M7)：坯体壁厚吃浆速率批前批后对账、五态等价回放及线性复杂度基准探针。

## 诊断接口一览

- `GET /healthz`：服务健康检查与最新检查点序号。
- `GET /routes`：列出当前暴露的全部 HTTP 路由。
- `GET /api/calibration`：获取当前激活的高压注浆标定版本（支持 `?profile_id=&rev_seq=` 读取历史修订）。
- `GET /api/calibration/versions`：列出同名标定的全部修订、量程指纹、各修订检查点队首、灰度证据与切换日志。
- `POST /api/calibration/publish`：发布标定修订；`stage=true` 进入影子灰度且不改动在线版本，默认按量程仿射迁移前驱权重。
- `POST /api/calibration/switch`：原子切换到指定修订并恢复该修订链的原权重与衰减步数；失败整体回滚、旧版保留并记录驳回依据。
- `POST /api/calibration/evaluate` / `POST /api/calibration/promote` / `POST /api/calibration/abort`：证据门限评估、达标晋升（未达标返回 `HELD`）与中止灰度。
- `GET /api/events`：查询事件流水与切换审计日志（切换依据逐项可查）。
- `GET /api/molds/isolated`：查询因微裂泄压被隔离的模具工位记录。
- `POST /api/cast/submit`：接入一批高压注浆采集数据并执行微批梯度累积与检查点提交；可选 `rev_seq` 提交到指定标定修订，STAGED 修订会回传影子证据与门限报告。
- `POST /api/cast/predict`：只读预测探针，按指定修订量程输出逐帧预测与误差，不写检查点。
- `POST /api/cast/audit`：执行五态批不变校验与坯体吃浆残差对账。
- `POST /api/cast/rollback`：撤回指定异常批次工位并回滚至上一稳定检查点。

标定升版、同名改量程、证据灰度切换与回切续训的完整协议见 `docs/SPEC.md` 第 2、4 节。

接口契约与系统边界详见 `docs/SPEC.md` 与 `docs/DESIGN.md`。

## 可选容器部署

容器部署映射宿主机 `18517` 端口至容器 `8000` 端口，仅包含单一 `app` 服务：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18517/healthz
docker compose down --remove-orphans
```
