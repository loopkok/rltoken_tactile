# AGENTS.md — SO-101 视触融合 RL-Token (π0.5) 项目长期规则

本项目基于开源 **RL-Token (π0.5)** 与 **SO-101** 机械臂，集成双指 **Paxini MC-M2020-Elite（3×3×3D 力触觉阵列）**，在不改动冻结 3B π0.5 主干的前提下，实现云边协同推理、视触融合表征压缩（Stage 1）与接触阶段在线 RL 后训练（Stage 2）。

---

## 1. 三端运行环境与常用命令

### 1.1 主机与 Python 环境

| 角色 | 主机 / 访问方式 | 仓库路径 | Conda 环境 | Python 绝对路径 | 同步方式 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **本地开发机 (Mac)** | 本机（无 CUDA/torch） | `/Users/a1234/RL-Token-Pi05-open` | `base`（无 torch）<br>`touchsim`（Py3.8 触觉调试） | `/opt/anaconda3/bin/python`<br>`/opt/anaconda3/envs/touchsim/bin/python` | `git push origin main` |
| **机器人控制机 (CPU)** | `robot@192.168.50.3`（无 GPU，接双臂/双目/双帕西尼） | `/home/robot/loopkok/RL-Token-Pi05-open` | `rlt` (Py3.12, `torch+cpu`, 无 `pytest`) | `/home/robot/anaconda3/envs/rlt/bin/python` | `git pull --ff-only origin HEAD` |
| **公网 GPU 主机** | `loopkok@180.163.75.205` (`-p 6024`, 4× RTX 3090) | `~/rltoken_tactile`<br>大产物目录 `/work/loopkok/` | `rlt` (Py3.12, `torch+cu128`, 含 `pytest`) | `/home/loopkok/anaconda3/envs/rlt/bin/python` | 无法直连 GitHub；使用 `git bundle` 同步 |

> **多机运维纪律**：
> - 严禁在仓库文件、日志或聊天回复中输出任何 SSH 密码或凭据。
> - GPU 主机端口 `6024` 存在防爆破限频，避免 60 秒内多次重复建连；尽量合并为单次 SSH 命令执行。
> - GPU 主机为多人共用，启动推理/训练前必须先跑 `nvidia-smi`，**只使用完全空闲的显卡（`< 1000 MiB`）**，严禁触碰他人进程或显存；跑单测务必加 `CUDA_VISIBLE_DEVICES=""`。

### 1.2 常用验证命令

```bash
# 1) Mac 本地：语法编译 + 4 份触觉 JSONC 键校验
/opt/anaconda3/bin/python -m py_compile \
  lerobot/src/lerobot/policies/pi05_rlt/critical.py \
  scripts/train_rlt_stage2_pi05.py scripts/infer_rlt_stage2_pi05.py

# 2) 机器人机 (192.168.50.3)：核心单测 + 远端连通探针 + 真机 dry_run 预检
PY=/home/robot/anaconda3/envs/rlt/bin/python
$PY -m unittest tests/test_critical_classifier.py tests/test_train_rlt_stage2_pi05.py -v
$PY scripts/rlt_remote_server.py --probe tcp://127.0.0.1:18090
$PY scripts/train_rlt_stage2_pi05.py --config configs/stage2_pi05_tactile_remote.json \
  --auto_critical --critical_classifier outputs/critical_clf_vt_notac_030000.pt --dry_run
$PY scripts/infer_rlt_stage2_pi05.py --config configs/infer_pi05_tactile_remote.json \
  --auto_critical --critical_classifier outputs/critical_clf_vt_notac_030000.pt --dry_run

# 3) GPU 主机 (180.163.75.205)：全量 7 组 pytest 回归（验收基准：57 passed, 0 failed）
CUDA_VISIBLE_DEVICES="" /home/loopkok/anaconda3/envs/rlt/bin/python -m pytest \
  tests/test_remote_pi05.py tests/test_paxini_tactile.py \
  tests/test_pi05_rlt_paper_heads.py tests/test_pi05_rlt_paper_stage1.py \
  tests/test_critical_classifier.py tests/test_rlt_core_journal.py \
  tests/test_export_helpers.py -v
```

### 1.3 常用云边启动命令

```bash
# GPU 主机：在空闲卡（先 nvidia-smi 确认，下例为 GPU 1）启动 V3 远程推理服务
# （跑 V1 纯视觉对照时，把 --rlt_checkpoint 换成 rlt_stage1_vis_030000/best_checkpoint.pt）
cd ~/rltoken_tactile && tmux new-session -d -s rlt_server \
  "export CUDA_VISIBLE_DEVICES=1; /home/loopkok/anaconda3/envs/rlt/bin/python scripts/rlt_remote_server.py \
  --pi05_path /work/loopkok/outputs/pi05_merged_030000/pretrained_model \
  --rlt_checkpoint /work/loopkok/outputs/rlt_stage1_vt_030000/best_checkpoint.pt \
  --tokenizer_path /work/loopkok/models/paligemma_tokenizer \
  --port 18090 --warmup 2>&1 | tee /tmp/rlt_server_v3.log"

# 机器人机：拉起 SSH 端口转发隧道（127.0.0.1:18090 -> GPU:18090）
bash so101_tools/run_remote_tunnel.sh
```

---

## 2. 项目核心目录与架构约定

```text
lerobot/src/lerobot/
  policies/pi05_rlt/
    configuration_pi05_rlt.py   # PI05RLTConfig（含 vt_paper_v1 与触觉超参，默认关闭触觉）
    modeling_pi05_rlt.py        # RLTokenEncoder(V1/V3)、PaxiniTactileEncoder、Zero-Init FiLM Actor & Twin Critic
    critical.py                 # CriticalPhaseClassifier & CriticalPhaseDetector（平滑 OFF + block_off 门控）
    vla_compat.py               # 冻结 π0.5 前向与跳过扩散嵌入提取（匹配动作块长度）
  robots/so_follower/
    paxini_tactile.py           # 双指 100 Hz 共享多线程驱动（按序列号绑定，含物理特征与 tare）
scripts/
  rlt_remote_pi05.py            # 零 pickle 二进制 TCP 协议 RLTP v1 与客户端
  rlt_remote_server.py          # GPU 端冻结 π0.5 + Stage-1 推理服务端与 --probe 探针
  precompute_pi05_embeddings.py # 双卡分片 fp16 mmap 缓存预计算（含 tactile.mmap）
  train_rlt_stage1_pi05.py      # Stage-1 压缩训练（paper_v1 纯视觉 / vt_paper_v1 视触重建）
  precompute_critical_zrl.py    # 关键阶段分类器特征提取（对齐 quantile 归一化）
  train_critical_classifier.py  # 关键阶段 MLP 分类器训练（含时序 TV 约束）
  train_rlt_stage2_pi05.py      # Stage-2 在线 HIL-TD3 训练（本地 30 Hz + 触觉护盾 + 异步更新）
  infer_rlt_stage2_pi05.py      # Stage-2 冻结部署评测与 rollout 录数（默认自动解锁 Actor）
configs/                        # 触觉标定 JSONC + 本地/远程 Stage-2 与部署 JSONC 模板
so101_tools/                    # 相机叠图回正 align_top_camera.py、隧道、采数与硬件体检脚本
tests/                          # 双层单测（协议/驱动/模型/分类器/回放/导出）
docs/TACTILE_RLTOKEN_DEV_GUIDE.zh-CN.md  # 完整设计文档、消融路线与每轮真机实验实录
```

### 核心架构约定

1. **绝不污染冻结 3B π0.5 主干**：`observation.tactile`（54D）与 `observation.tactile_physics`（16D）仅作为辅助观测，在构造 π0.5 输入前自动剔除；触觉仅在 Stage-1 跨模态重建、关键阶段物理门控与 Stage-2 轻量 Actor/Critic 旁路接入。
2. **严格向后兼容**：默认 `use_tactile=False`、`auto_critical_tactile_hold_fz=0.0`，不得破坏纯视觉 `paper_v1` / `paper_full_output_v1` 权重键名与 18 字段 `replay_journal.pkl` 格式。
3. **JSONC 配置与 CLI 严格对齐**：向 `train_rlt_stage2_pi05.py` 或 `infer_rlt_stage2_pi05.py` 新增参数后，须同步检查 4 份触觉 JSONC 配置（`configs/{stage2,infer}_pi05_tactile{,_remote}.json`），确保零未知键。
4. **文档路径规范**：仓库内所有 Markdown 文档仅使用相对路径链接，禁止写入本机绝对磁盘路径。

---

## 3. 硬性约束

### 3.1 已验证/标定核心文件（未经明确讨论禁止随意修改）

- `configs/tactile_paxini_so101.json`：实机标定的左右指序列号（`5AA9025858` / `5AA9026104`）、`rot90=1`、归一化尺度（`fxy=20.0`, `fz=160.0`）、安全护盾（`215.0`）与偏载基线（`42.0 / 25.0`）。
- `lerobot/src/lerobot/robots/so_follower/paxini_tactile.py`：已验证 100 Hz 零错帧协议与线程安全读取。
- `scripts/rlt_remote_pi05.py` 与 `scripts/rlt_remote_server.py`：已验证零 pickle `RLTP v1` 协议与低延迟云边通信。
- `lerobot/src/lerobot/policies/pi05_rlt/modeling_pi05_rlt.py` 与 `configuration_pi05_rlt.py`：已与 GPU 端 30k Stage-1 权重及 provenance digest 强绑定，修改层结构会破坏现有权重加载。
- 机器人机 `192.168.50.3` 上 `configs/stage2_pi05_tactile_remote.json` 与 `configs/infer_pi05_tactile_remote.json` 本地保持 `"dry_run": false`（Git 仓库内保持 `"dry_run": true`）；每次在机器人机 `git pull` 前注意不要意外覆盖或提交该本地改动。
- 严禁覆盖历史实验输出目录（新实验必须按 `docs/TACTILE_RLTOKEN_DEV_GUIDE.zh-CN.md` `5.4.4` 规范新建目录）。

### 3.2 开发与改动流程约束

1. **先确认计划再改代码**：涉及控制循环、安全护盾、关键阶段判定、网络结构或训练超参的改动，动代码前必须先向用户说明改动方案、涉及文件与风险点，确认后再执行。
2. **改完必须运行验证**：每次改动后必须完成语法编译、相关单测（GPU 主机全量 7 组 `pytest` 或机器人机 `unittest`），若改动影响真机脚本或配置，必须在机器人机通过 `--dry_run` 预检后才允许上实机。
3. **实机安全优先**：涉及电机限幅（`actor_max_relative_target`）、触觉硬护盾（`tactile_max_peak_fz`）、复位或 HIL 接管的逻辑，必须保留安全回退（HOLD / 软力矩 / 急停 `e`），禁止放开无限幅随机探索。

---

> **交接提示**：接手最新开发进度、当前最终拍板参数、已验证避坑清单以及紧接着的第一步操作，请同步阅读根目录的 `HANDOFF.md`。
