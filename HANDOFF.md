# HANDOFF.md — 当前开发状态与交接文档

> **最后更新**：2026-12-23  
> **仓库同步基线**：分支 `main`（`v0.2.0`，Mac 与 GPU 主机 `180.163.75.205` 已同步至最新 `HEAD`；机器人机 `192.168.50.3` 处于 `0a3991b` 代码完全一致，下次开机后顺手 `git pull --ff-only origin HEAD` 拉取本次文档/Changelog 提交即可）  
> **回归测试状态**：GPU 机全量 7 组 `pytest` **`57 passed, 0 failed, 0 skipped`**；机器人机 `train` & `infer` 实机配置 `--dry_run` 均通过  
> **当前算力状态**：GPU 主机 `rlt_server` 已释放（GPU 1 显存 `15 MiB`），开工前按 `AGENTS.md` 命令在空闲卡重新拉起即可

---

## 1. 已就绪且无需重训的离线基座资产

当前任务固定 prompt：`"Pick up the black test tube and insert it into the hole in the white rack"`。以下离线基座均在原始第三人称相机视角（参考帧 `ep00_start.jpg`）下完成并验证，**无需重采、无需重训**：

| 资产 | 所在主机与路径 | 关键指标 / 结论 |
| :--- | :--- | :--- |
| **80 条双指触觉遥操数据集 + 标注** | GPU `/work/loopkok/outputs/critical_annotations.json`<br>机器人机 `outputs/critical_annotations.json` | 80/80 回合完整标注；关键阶段最早始于帧 `130`（`4.33 s`），最短持续 `57` 帧（`1.9 s`），中位数 `93` 帧（`3.1 s`） |
| **冻结 π0.5 LoRA SFT 基座 (30k)** | GPU `/work/loopkok/outputs/pi05_merged_030000/pretrained_model` | 双卡 DDP+LoRA 合并独立权重；原视角纯视觉 `V0` 首轮实测 **`13/16 = 81.25%`**（`0` 护盾误触发） |
| **Stage-1 视触压缩编码器 (V3)** | GPU `/work/loopkok/outputs/rlt_stage1_vt_030000/best_checkpoint.pt` | `vt_paper_v1`，30k 步，25% 腕部遮挡 + 54D 触觉自监督重建，best loss `0.2420` |
| **Stage-1 纯视觉对照编码器 (V1)** | GPU `/work/loopkok/outputs/rlt_stage1_vis_030000/best_checkpoint.pt` | `paper_v1`，30k 步，best loss `0.2559`（供阶段一 V1 消融对照） |
| **关键阶段分类器（3 组留出消融）** | 机器人机 `outputs/critical_clf_{vt_notac,vt,vis}_030000.pt` | 主用 **`critical_clf_vt_notac_030000.pt`**（8 回合留出 Val IoU **`0.900`**，50.3 CPU **`0.379 ms`**）；V1 对照用 `vis_030000.pt`（`0.885`） |
| **原始训练集第三人称参考帧** | 机器人机 `outputs/ref_frames/ep00_start.jpg`（另备 `ep35_start.jpg`） | 用于 `so101_tools/align_top_camera.py` 将 `/dev/cam_top` 像素级回正到原始训练视角 |

> **历史 Stage-2 产物说明**：机器人机上的 `outputs/stage2_v3_vt_fixed*`（Run 1 / Run 2 / Run 2b）是在第三人称相机偏移 `+98 px / +72 px` 状态下采集训练的（尽管 Run 2b 前半程 `checkpoint_ep60.pt` 仍在歪视角下打出了 `7/7 = 100%` 自主 RL）。**相机回正后请新开目录重跑 Stage-2，不要直接拿歪机位 checkpoint 作为最终同分布对比成绩。**

---

## 2. 当前最终拍板的设计决策与核心参数

### 2.1 云边协同拓扑（`RLTP v1` 零 pickle TCP）
- GPU 机（RTX 3090）托管冻结 `π0.5` + 冻结 Stage-1 `RLTokenEncoder`（`--port 18090`），机器人机经加密 `ssh -L 127.0.0.1:18090:127.0.0.1:18090` 隧道访问。
- 机器人机（8 核 CPU）负责：30 Hz 伺服控制、100 Hz 双指帕西尼采集、`< 1 ms` 本地峰值 $F_z$ 硬护盾、Leader HIL 接管、本地轻量 Actor/Critic（`256×2` MLP，异步 TD3 `batch_size=128`）与 `640×480` 录制。
- 远端传输参数：`remote_jpeg_quality=85`、`remote_timeout_s=5.0`、`remote_max_consecutive_errors=3`（断连自动 HOLD 保护），实测 `skip_diff` 通道 `p50_rtt ≈ 161.5 ms`、完整扩散 `~440–474 ms`。

### 2.2 触觉融合与安全参数（`v0.1.2` 标定最终值）
- **编码与融合**：`use_tactile=true`、`tactile_dim=54`、`tactile_embed_dim=64`、`tactile_fusion="gated"`（共享 3×3 `Conv2d` + 16D 物理特征 → Zero-Init FiLM 调制；Twin Critic 独立触觉编码器防 Q 过估计）。
- **归一化与护盾**：`tactile_fxy_scale=20.0`、`tactile_fz_scale=160.0`、`tactile_max_peak_fz=215.0`（硬护盾 HOLD）、`tactile_overload_peak_fz=185.0`、`tactile_tare_between_episodes=true`。
- **接触偏载自适应 BC + 单指停流保护**：`contact_adaptive_bc=true`、`contact_bc_min=5.5`、`contact_imbalance_baseline=42.0`、`contact_imbalance_scale=25.0`（HIL 人工步始终锁定 `beta_max=10.0`；若任一指触觉停流 `fresh=False`，运行时告警并强制锁定 `beta=bc_max`）。

### 2.3 Stage-2 控制、学习与复位最终参数（`configs/{stage2,infer}_pi05_tactile_remote.json`）
- **平滑执行**：`replan_every_window=false`（复用 50 步缓存 chunk，关键阶段前零 RPC 复用）、`actor_execute_mean=true`、`actor_noise_std=0.01`（部署 `0.0`）、`actor_max_relative_target={"shoulder_pan":4.0, "shoulder_lift":5.0, "elbow_flex":5.0, "wrist_flex":5.0, "wrist_roll":3.0, "gripper":3.0}`。
- **在线学习**：`steps_per_episode=500`、`warmup_episodes=20`、`actor_start_updates=1000`、`utd_ratio=5`、`critic_per_actor=2`、`batch_size=128`、`online_q_weight=0.5`、`delta_weight=0.02`、`reference_dropout=0.5`、`replay_stride=1`（关闭重叠 stride-2 回填，消除按 `y` 后 45 s 卡顿）、HIL 后台增量物化。
- **复位与 HIL**：启动采集 **Follower 自身初姿** 作为回合间复位目标（`reset_steps=45, reset_dt=0.04, reset_tolerance_deg=8.0`，约 `1.85 s` 完成复位并触发空载 `tare_tactile()`）；按 `h` 进 HIL 时夹爪偏移锚定到 `last_valid_target["gripper.pos"]` 保留夹紧预紧力。
- **部署自动解锁**：`infer_rlt_stage2_pi05.py` 在非 `--vla_only` 模式下启动自动置 `ACTOR_ENABLED=True`（无需手按 `a`）；`train_rlt_stage2_pi05.py` 训练启动后仍需手动按一次 `a` 武装 Actor。

### 2.4 关键阶段 4 层防早退 + 触觉物理门控 OFF（commit `0f40b44` 定稿）
- **单窗单次同步判定 + 每回合 `reset()`**：移除推理前错位 `(z_rl[t-10], proprio[t])` 的 `early` 调用，每 10 步窗仅在推理后用同步 `(z_rl[t], proprio[t])` 调 1 次 `critical_detector.update()`。
- **平滑 OFF + 准确最小驻留**：`auto_critical_threshold_on=0.60`、`off=0.40`、`smooth_steps=5`、`start_delay_steps=90`（`3.0 s` 屏蔽抓取尖峰）、`min_on_chunks=6`（从 ON 起点严格计满 `60` 步 = `2.0 s`，正常插完后无额外拖尾）、`off_confirm_chunks=2`（连续 2 窗 `<= 0.40` 或均值达标才退出）。
- **双指触觉物理门控 OFF**：`auto_critical_tactile_hold_fz=30.0`、`auto_critical_tactile_max_hold_steps=160`（`5.3 s` 安全上限）——双指健康且实时 `peakFz >= 30`（说明仍紧握试管未松爪）时直接拦截自动 OFF，并打印 `[CRITICAL] 触觉门控保持关键阶段`。

---

## 3. 最终留存的文件改动清单（自 `v0.1.0` `50e225e` 至 `0a3991b`）

| 模块 / 文件路径 | 最终改动目的 |
| :--- | :--- |
| `lerobot/src/lerobot/policies/pi05_rlt/configuration_pi05_rlt.py` | 扩展 `vt_paper_v1` 架构及触觉融合、归一化、自适应 BC、护盾配置项（默认关闭触觉） |
| `lerobot/src/lerobot/policies/pi05_rlt/modeling_pi05_rlt.py` | 实现 `PaxiniTactileEncoder`、Zero-Init FiLM Actor、独立触觉编码 Twin Critic 与 Stage-1 视触重建头 |
| `lerobot/src/lerobot/policies/pi05_rlt/critical.py` | 视触分类器、`CriticalPhaseDetector` 平滑 OFF（`off_confirm_chunks`）、ON 起点计时 `min_on_chunks`、`block_off` 物理门控与完整 `reset()` |
| `lerobot/src/lerobot/policies/pi05_rlt/vla_compat.py` | 修复跳过扩散特征提取时噪声张量长度按 `actions.shape[1]` 匹配 |
| `lerobot/src/lerobot/robots/so_follower/paxini_tactile.py` | 双指帕西尼 100 Hz 多线程共享驱动（序列号绑定、`rot90=1`、物理特征、空载 `tare`） |
| `lerobot/src/lerobot/scripts/lerobot_record.py` | 遥操采数链路自动记录 `observation.tactile` / `tactile_physics`，修 `RESUME=true` 自动设 `dataset.root` 与 0 帧保护 |
| `scripts/rlt_remote_pi05.py`、`scripts/rlt_remote_server.py` | 新增零 pickle 二进制 TCP 协议 `RLTP v1`、远端 π0.5 + Stage-1 服务端、客户端与 `--probe` 延迟探针 |
| `scripts/train_rlt_stage1_pi05.py` | 支持 `vt_paper_v1` 25% 腕部遮挡 + 54D 触觉自监督重建训练 |
| `scripts/precompute_critical_zrl.py`、`scripts/train_critical_classifier.py`、`scripts/evaluate_critical_classifier.py` | 对齐 quantile 本体归一化、mmap 快速 `z_rl` 预计算、修本地目录 `root=` 读取并支持 3 组分类器训练与留出评测 |
| `scripts/train_rlt_stage2_pi05.py` | 接入远端模式、HOLD 看门狗、Follower 初姿复位、HIL 夹爪预紧力保留、后台增量 HIL 物化、`--replay_stride`、单指停流保护、完整 50 步 `skip_diff` 传参、4 层防早退 + 触觉物理门控 OFF、终端实时 `[RL]`/`[CRITICAL]` 状态提示 |
| `scripts/infer_rlt_stage2_pi05.py` | 同上接入远端模式、Follower 初姿复位、HIL 夹爪预紧力保留、完整 50 步 `skip_diff` + 关键前零 RPC 复用、4 层防早退 + 触觉物理门控 OFF，以及部署模式自动开启 `ACTOR_ENABLED=True` |
| `scripts/export_rlt_pretrained.py` | 兼容导出含触觉配置的原生部署元数据 |
| `configs/tactile_paxini_so101.json` | 实机标定双指序列号、归一化尺度、偏载基线与 215 硬护盾参数 |
| `configs/stage2_pi05_tactile_remote.json`、`configs/infer_pi05_tactile_remote.json`、`configs/stage2_pi05_tactile.json`、`configs/infer_pi05_tactile.json` | 固化远程与本地 Stage-2 / 部署最终调优参数与 4 层关键阶段门控参数 |
| `so101_tools/align_top_camera.py` | 新增第三人称相机实时 Web/GUI 半透明叠图、绿/品红重影、绿线轮廓与 `(Δx, Δy)` 相位偏移回正工具 |
| `so101_tools/run_remote_tunnel.sh`、`so101_tools/paxini_tactile.py`、`so101_tools/run_so101_record_tactile.sh`、`so101_tools/run_so101_teleop_headless.sh` | 新增隧道脚本、双指体检/3D 可视化工具与遥操/采数启动脚本 |
| `tests/test_remote_pi05.py`、`tests/test_paxini_tactile.py`、`tests/test_critical_classifier.py` | 覆盖 `RLTP v1` 协议/回环/dry_run、触觉标定/编码器/FiLM、以及 4 项防早退与触觉门控 OFF 单测（全量 57 项通过） |
| `docs/TACTILE_RLTOKEN_DEV_GUIDE.zh-CN.md`、`CHANGELOG.md` | 完整技术文档、三阶段实验路线、命名规范及 `5.4.1–5.4.7` 实测复盘 |

---

## 4. 已踩过坑、绝对不要再走的死胡同

1. **第三人称相机偏移导致全链路 OOD**：`/dev/cam_top` 偏了 `+98.2 px / +72.4 px` 时，VLA 会从 81% 暴跌且持续把黑管往白架右外沿拽，分类器也高频误跌 `P=0.000`。**严禁在未对齐 `ep00_start.jpg` 时跑任何训练或评测**；调完务必锁死支架并贴美纹纸。
2. **腕部相机与触觉传感器共用无源 USB Hub**：腕部 `YUYV 640×480@30fps` 占 147 Mbps 带宽，与帕西尼共用 Hub 会直接引发相机 `errno=19` 掉线和右指冻死全零（Run 1 连续 43 回合虚假偏载 `p50=131`，把 BC 权重压到 `3.2` 崩掉策略）。**腕部相机必须直连主机独立 USB 口**。
3. **远程 Stage-2 开 `replan_every_window=true` 或无约束采样噪声**：`replan_every_window=true` 每 10 步急刹等远端 `0.5 s` 彻底破坏 VLA 节奏；`actor_execute_mean=false + std=0.05 + 无限幅` 会让步进跳变高达 `27°` 直接甩飞试管。保持 `replan_every_window=false + actor_execute_mean=true + 4/5/5/5/3/3 限幅`。
4. **`skip_diff` 传截断的 leftover 动作块**：远端/本地跳过扩散嵌入提取必须传完整 50 步 `action_cache.raw_actions`，传截断块会触发 `size of tensor a (50) must match tensor b (10)`。
5. **关键阶段早退 OFF 与重复调用**：严禁恢复推理前用上一窗旧 `_last_z_rl[t-10]` 做 `early` 检测，也严禁改回单帧 `<= threshold_off` 退出或让 `_on_since_update` 每步重置（后者会导致 `min_on_chunks=6` 在插完后额外拖尾 2 秒）。
6. **Leader 初姿复位 & HIL 夹爪实测偏移**：不要用塌在限位上的无力 Leader 做复位目标（否则每局报 `Reset failed 13°` 且跳过 `tare_tactile()`）；HIL 切入时夹爪偏移必须锚定 `last_valid_target["gripper.pos"]`，不能用被试管顶住的实测角（否则突弹 `+5°` 掉管）。
7. **训练忘按 `a` 或开 `replay_stride=2`**：`train_rlt_stage2_pi05.py` 开跑后务必按一次 `a` 解锁 Actor（否则全程 `rl_steps=0`）；不要改回 `replay_stride=2`（会引发按 `y` 后长达 45 s 的远端补算等待）。
8. **阶段二压力工况顺序不可颠倒**：严禁先做“孔口内壁贴电工胶带（工况 C）”，否则会提前永久改变原始孔壁摩擦与间隙，破坏阶段一及工况 A/B 的可比性。

---

## 5. 待办清单与紧接着的第一步操作

### 紧接着的第一步（唯一前置动作）

1. **回正第三人称相机（约 30 秒）**：在机器人机 `192.168.50.3` 运行：
   ```bash
   cd /home/robot/loopkok/RL-Token-Pi05-open && conda activate rlt
   python so101_tools/align_top_camera.py --ref outputs/ref_frames/ep00_start.jpg --camera /dev/cam_top --port 8088
   ```
   浏览器打开 `http://192.168.50.3:8088`，切到 **「2. 绿/品红重影」** 或 **「3. 绿线轮廓对准」**，调整相机支架使**白架四角 + 绿底座 + 背景墙缝**重合至 **`|Δx| <= 5 px, |Δy| <= 5 px`**，锁紧支架贴美纹纸，摆好黑管点「保存核验图」，`Ctrl+C` 释放相机。
2. **拉起 GPU 空闲卡服务 + 机器人机隧道**（见 `AGENTS.md` 1.3 节），在机器人机跑 `python scripts/rlt_remote_server.py --probe tcp://127.0.0.1:18090` 确认通畅。
3. **5 局纯视觉 `V0` 快速同分布复验**（目标恢复 `4/5` 或 `5/5`）：
   ```bash
   python scripts/infer_rlt_stage2_pi05.py \
     --config configs/infer_pi05_tactile_remote.json \
     --vla_only --output_dir outputs/eval_v0_realigned_check --max_episodes 5
   ```

### 后续尚未完成的待办清单（按顺序推进并回填 `docs/TACTILE_RLTOKEN_DEV_GUIDE.zh-CN.md` `5.4.4`）

- [ ] **阶段一（固定孔位闭环，同分布公平三方对比）**：
  - [ ] 新开目录 `outputs/stage2_v3_vt_fixed_clean` 干净跑 1 轮 V3 视触在线 RL（50 回合，`warmup=20`，开跑按一次 `a`）；
  - [ ] 用 `infer_rlt_stage2_pi05.py` 冻结评测 V3 20 局（`outputs/eval_fixed_v3_clean`，自动开 Actor）；
  - [ ] GPU 切 `rlt_stage1_vis_030000`，机器人机传 `--no-use_tactile --critical_classifier outputs/critical_clf_vis_030000.pt --auto_critical_tactile_hold_fz 0` 跑纯视觉对照 V1（50 回合训 `stage2_v1_vis_fixed_clean` + 20 局测 `eval_fixed_v1_clean`）；
  - [ ] 补满 V0 纯视觉 SFT 20 局基准（或直接重测 20 局对齐后基线）。
- [ ] **阶段二（三大压力工况：零样本抗扰 + `--resume_from` 在线适应，严格按 A → B → C 顺序）**：
  - [ ] **工况 A（白架微扰 ±8–15 mm / 偏转 5°–10°）**：V0 / V1 / V3 零样本评测 + V3 续训适应；
  - [ ] **工况 B（腕部相机半遮 / 全遮）**：V0 / V1 / V3 零样本评测（突出 `vt_paper_v1` 遮挡重建与双指触觉 FiLM）；
  - [ ] **工况 C（孔内贴 1–2 圈电工胶带缩紧公差，最后做）**：V0 / V1 / V3 零样本 + V3 续训（突出偏载自适应 BC 与峰值力护盾）。
- [ ] **阶段三（多位置 / 多孔位泛化升级）**：
  - [ ] 在原 80 条基础上增量补采 80–120 条（优先 3A：黑管在 `10×10 cm` 区域随机摆放；进阶 3B：多孔位语言指令），复用离线流水线合并重训 `pi05_merged_gen_v2` → Stage-1 → 分类器 → Stage-2。
