# SO-101 双指帕西尼触觉 × RL-Token (π0.5) 开发文档与实验指南

> **文档版本**：v1.0（2026-12-08）  
> **代码基线**：`RL-Token-Pi05-open` commit `e3c1f45`  
> **参考论文**：*RL Token: Bootstrapping Online RL with Vision-Language-Action Models*（arXiv:2604.23073v2）  
> **目标硬件**：SO-101 机械臂（6 自由度：5 关节 + 1 夹爪）+ 2× 帕西尼 Paxini MC-M2020-Elite（3×3×3D 力触觉阵列）  
> **典型任务**：接触密集型精细操作——试管抓取与插架（`"Pick up the black test tube and insert it into the hole in the white rack"`）

---

## 目录

- [0. 变更规模与核心结论](#0-变更规模与核心结论)
- [1. 触觉融入 RL-Token 的动机与架构思路](#1-触觉融入-rl-token-的动机与架构思路)
  - [1.1 原版 RL-Token 在精细插孔任务上的局限](#11-原版-rl-token-在精细插孔任务上的局限)
  - [1.2 总体设计原则](#12-总体设计原则)
  - [1.3 五大核心技术方案与数学表达](#13-五大核心技术方案与数学表达)
  - [1.4 端到端系统架构图](#14-端到端系统架构图)
- [2. 完整开发历程与踩坑记录](#2-完整开发历程与踩坑记录)
  - [2.1 开发阶段时间线](#21-开发阶段时间线)
  - [2.2 原始帕西尼读取脚本审计（6 项缺陷与修复）](#22-原始帕西尼读取脚本审计6-项缺陷与修复)
  - [2.3 硬件通信实测与实时 3D 可视化开发](#23-硬件通信实测与实时-3d-可视化开发)
  - [2.4 试管实机标定与阈值推导](#24-试管实机标定与阈值推导)
  - [2.5 全链路集成避开的 4 个关键陷阱](#25-全链路集成避开的-4-个关键陷阱)
- [3. 分模块实现细节与数据契约](#3-分模块实现细节与数据契约)
  - [3.1 硬件通信协议与特征布局](#31-硬件通信协议与特征布局)
  - [3.2 标定配置与 JSONC 模板](#32-标定配置与-jsonc-模板)
  - [3.3 LeRobot 机器人与采集隔离链路](#33-lerobot-机器人与采集隔离链路)
  - [3.4 `pi05_rlt` 模型结构与张量维度](#34-pi05_rlt-模型结构与张量维度)
  - [3.5 Checkpoint / Replay / MMap 兼容性契约](#35-checkpoint--replay--mmap-兼容性契约)
  - [3.6 完整文件改动清单（21 个文件）](#36-完整文件改动清单21-个文件)
- [4. 端到端实操流程（已核对 CLI 参数）](#4-端到端实操流程已核对-cli-参数)
  - [Step 0：环境与标定上线前检查](#step-0环境与标定上线前检查)
  - [Step 1：硬件体检与实时 3D 可视化](#step-1硬件体检与实时-3d-可视化)
  - [Step 2：遥操采集带触觉数据集](#step-2遥操采集带触觉数据集)
  - [Step 3：微调冻结基底 π0.5](#step-3微调冻结基底-π05)
  - [Step 4：预计算 fp16 mmap 缓存（含 `tactile.mmap`）](#step-4预计算-fp16-mmap-缓存含-tactilemmap)
  - [Step 5：Stage 1 压缩训练（V1 纯视觉 vs V3 跨模态 VT）](#step-5stage-1-压缩训练v1-纯视觉-vs-v3-跨模态-vt)
  - [Step 6：关键阶段标注与视触觉分类器训练](#step-6关键阶段标注与视触觉分类器训练)
  - [Step 7：Stage 2 在线 RL 训练（含 HIL 介入）](#step-7stage-2-在线-rl-训练含-hil-介入)
  - [Step 8：实机部署评估与 Rollout 录数](#step-8实机部署评估与-rollout-录数)
  - [Step 9：导出 LeRobot 原生 `pretrained_model`](#step-9导出-lerobot-原生-pretrained_model)
  - [4.1 双机/远程推理部署思路](#41-双机远程推理部署思路)
- [5. 后续实验规划与消融方案](#5-后续实验规划与消融方案)
  - [5.1 渐进式实验路线（6 周里程碑）](#51-渐进式实验路线6-周里程碑)
  - [5.2 核心消融实验矩阵](#52-核心消融实验矩阵)
  - [5.3 量化评估指标体系](#53-量化评估指标体系)
  - [5.4 实验日志记录模板](#54-实验日志记录模板)
  - [5.5 常见异常与调参速查](#55-常见异常与调参速查)
- [6. 当前验证状态、已知边界与面试提炼](#6-当前验证状态已知边界与面试提炼)
  - [6.1 本机已完成验证](#61-本机已完成验证)
  - [6.2 GPU 训练机首次同步必跑回归测试](#62-gpu-训练机首次同步必跑回归测试)
  - [6.3 已知边界与可选增强脚本](#63-已知边界与可选增强脚本)
  - [6.4 简历与面试表达参考](#64-简历与面试表达参考)

---

## 0. 变更规模与核心结论

本次开发围绕 **“在不改动/不重训 3B 冻结 VLA（π0.5）的前提下，将双指 3D 阵列触觉低成本、高稳定地融入 RL-Token 全流程后训练”** 展开，共涉及 **21 个文件**：

- **修改已有文件**：15 个（`+1,289 / -151` 行）
- **新增文件**：6 个（共 `3,015` 行，含共享驱动、独立 3D Web/CV2 可视化、3 份标定/训练/部署 JSONC 配置、1 套双层单元测试）
- **默认行为**：`use_tactile=False`、`tactile_config_path=None`，原有纯视觉 `paper_v1` / `paper_full_output_v1` 权重键名与 18 字段 `replay_journal.pkl` 格式 **100% 保持一致**。

---

## 1. 触觉融入 RL-Token 的动机与架构思路

### 1.1 原版 RL-Token 在精细插孔任务上的局限

原版 RL-Token 通过两阶段机制高效完成 VLA 在线 RL 后训练：
1. **Stage 1（表征压缩）**：冻结 π0.5，利用轻量 Transformer Encoder 将高维 VLM 视觉前缀 token 序列 $z_{1:M} \in \mathbb{R}^{M \times 2048}$ 压缩为单个紧凑 token $z_{\text{rl}} \in \mathbb{R}^{2048}$，通过自回归因果 Decoder 重建原序列（stop-gradient）。
2. **Stage 2（在线 RL）**：仅在“关键阶段（critical phase）”激活轻量 Twin-Q Actor-Critic（2 层 256 宽 MLP），以 $(z_{\text{rl}}, s_{\text{proprio}}, \tilde{a}_{t:t+C-1})$ 为条件输出**全量动作块** $a_{t:t+C-1} \in \mathbb{R}^{10 \times 6}$（参考条件全量输出，而非纯加法残差），使用 TD3 风格 Q 最大化 + 对 VLA 参考动作（或 HIL 人类修正动作）的 BC 正则化（论文 Eq. 5）：

$$\mathcal{L}_{\text{actor}} = -Q_{\min}\!\left(z_{\text{rl}}, s, a\right) + \beta \,\left\|a - a_{\text{target}}\right\|_2^2$$

在 **透明/反光试管插入试管架** 等接触密集型任务中，纯视觉 RL-Token 存在 4 个典型瓶颈：

| 痛点 | 物理成因 | 仅靠视觉的后果 | 双指 3D 触觉的价值 |
| :--- | :--- | :--- | :--- |
| **透明与遮挡** | 玻璃/塑料试管透明反光，接近孔口时夹爪与腕部视角互相遮挡 | $z_{\text{rl}}$ 难以分辨“刚贴孔沿”还是“已对准入孔” | 切向力 $(F_x, F_y)$ 与法向力 $F_z$ 直接暴露接触瞬间与偏移方向 |
| **卡滞与偏载不可见** | 亚毫米级错位即可造成插孔卡死，关节角度变化极小 | 视觉帧几乎静止，Critic 难以区分“顺滑插入”与“顶死孔壁” | 左右指合力差 $\|F_L - F_R\|_2$ 与 CoP 漂移提供高信噪比力矩/倾斜线索 |
| **固定 BC 权重冲突** | 论文 Eq. (5) 中 $\beta$ 为常数（如 `10.0`） | 自由空间需要高 $\beta$ 稳住轨迹，但卡滞时 VLA 本身就会继续往下硬顶，高 $\beta$ 锁死了 Actor 的纠偏探索 | 依据接触偏载自适应调节 $\beta(\tau)$：自由空间紧跟 VLA，卡滞时松绑探索 |
| **安全与阶段边界模糊** | 视觉判断“何时进入/退出接触关键阶段”易滞后或误触发 | 关键阶段切换抖动；早期随机探索易顶碎试管或堵转舵机 | 视触觉联合分类器精准锁死接触边界；硬件峰值 $F_z$ 护盾即时截断过载动作 |

### 1.2 总体设计原则

1. **绝不污染冻结 π0.5 主干**：π0.5 是在 6D 本体状态 `observation.state` + 双目 RGB 上预训练/微调的，触觉仅作为**辅助观测**（`observation.tactile` 与 `observation.tactile_physics`）存入 LeRobotDataset，在 `dataset_to_policy_features` 与在线推理 `raw_obs` 构造阶段自动剔除，π0.5 无需修改输入维度或重新预训练。
2. **模态维度均衡，避免“维度淹没”**：$z_{\text{rl}}$ 为 2048 维，直接与 54 维原始触觉拼接会被高维视觉梯度淹没。所有融合点（Actor、Twin Critic、关键阶段分类器）均采用 **独立 `LayerNorm` + 线性投影到均衡宽度**。
3. **零干扰冷启动（Zero-Init FiLM）**：在线 RL 初期样本极少，触觉分支不应破坏 Actor 对 VLA 参考轨迹的初始跟踪能力。通过零初始化 FiLM 仿射门控，训练第 0 步触觉对视觉特征的调制严格为恒等变换。
4. **物理先验 + 空间结构并重**：3×3×3D 阵列的局部梯度反映边缘/倾斜，左右指对称性反映偏载与力矩；显式提取合力、合力差与压力中心（CoP），大幅降低小样本真机 RL 的学习难度。
5. **渐进式可消融、严格向后兼容**：同时支持 **V1（仅 Stage 2 触觉融合，复用纯视觉 Stage 1）** 与 **V3（Stage 1 跨模态 `vt_paper_v1` + Stage 2 融合）**，以及 `proj_concat` vs `gated`、`contact_adaptive_bc` 开关，方便系统消融；所有开关默认关闭，旧 checkpoint 与测试零破坏。

### 1.3 五大核心技术方案与数学表达

#### (1) 空间对称双指触觉编码器 `PaxiniTactileEncoder`
每帧原始触觉数据为 $T \in \mathbb{R}^{2 \times 3 \times 3 \times 3}$（拉平 54D）：
- 先按标定尺度逐轴归一化并截断：

$$\tilde{T}_{f,r,c,a} = \operatorname{clip}\!\left(\frac{T_{f,r,c,a}}{\sigma_a},\; -c,\; c\right), \quad (\sigma_{x}, \sigma_{y}, \sigma_{z}) = (40.0,\; 40.0,\; 80.0),\; c = 3.0$$

- **共享 3×3 空间卷积骨干**：左右两指共享 2 层 `Conv2d`（`3→32, k=3, pad=1` → `GELU` → `32→32, k=3, pad=0` → `GELU`），将每指 `(3, 3, 3)` 压成 $h_L, h_R \in \mathbb{R}^{32}$，保证双指学到一致的接触梯度滤波器。
- **16D 显式物理特征** $p_{\text{phys}} \in \mathbb{R}^{16}$：在模型内部（基于归一化网格均值缩放以保持 $O(1)$ 量级）计算：
  - 左/右指平均合力 $\bar{F}_L, \bar{F}_R \in \mathbb{R}^3$
  - 双指平均合力 $\frac{1}{2}(\bar{F}_L + \bar{F}_R) \in \mathbb{R}^3$ 与双指差分 $\bar{F}_L - \bar{F}_R \in \mathbb{R}^3$
  - 左/右指归一化压力中心 $\text{CoP}_L, \text{CoP}_R \in [-1, 1]^2$（按 $F_z^+ = \max(F_z, 0)$ 加权，低于接触阈值 `0.025` 时置零防除零噪声）
- **融合输出**：拼接 $[h_L,\; h_R,\; h_L - h_R,\; p_{\text{phys}}] \in \mathbb{R}^{32 \times 3 + 16 = 112}$，经 `LayerNorm → Linear(112, 64) → GELU → LayerNorm` 输出紧凑触觉嵌入 $z_{\text{tac}} \in \mathbb{R}^{64}$。
- **Stage 1 单指 token 接口** `encode_finger_tokens`：输出 `(B, 2, 37)`，其中每指为 $[h_f(32),\; \bar{F}_f(3),\; \text{CoP}_f(2)]$。

#### (2) 均衡投影 + 零初始化 FiLM 接触门控（Actor & Twin Critic）
在 `RLTChunkActor` 中（设 `hidden_dim=256`, `tactile_embed_dim=64`）：
- 视觉投影：$v = \text{ReLU}(\text{Linear}(\text{LN}(z_{\text{rl}}))) \in \mathbb{R}^{256}$
- 本体投影：$u_s = \text{ReLU}(\text{Linear}(\text{LN}(s))) \in \mathbb{R}^{32}$
- 参考动作投影：$u_r = \text{ReLU}(\text{Linear}(\text{LN}(\tilde{a}))) \in \mathbb{R}^{64}$
- **接触门控 FiLM**（`tactile_fusion="gated"`）：

$$[\gamma,\; \beta_{\text{film}}] = W_{\text{film}} z_{\text{tac}} + b_{\text{film}}, \qquad v' = v \odot \bigl(1 + \tanh(\gamma)\bigr) + \beta_{\text{film}}$$

  其中 $W_{\text{film}} = 0,\; b_{\text{film}} = 0$（零初始化），且使用有界 $\tanh(\gamma) \in (-1, 1)$ 防止异常力尖峰引起特征爆炸。最终拼接 $[v'(256),\; u_s(32),\; u_r(64),\; z_{\text{tac}}(64)] \in \mathbb{R}^{416}$ 送入 2 层 MLP。
- **消融模式**（`tactile_fusion="proj_concat"`）：跳过 FiLM 调制，直接拼接 $[v, u_s, u_r, z_{\text{tac}}]$。
- **独立双 Q 编码分支**（`RLTTwinCritic`）：`q1_enc` 与 `q2_enc` 拥有**完全独立**的 `PaxiniTactileEncoder`、`vis_proj`、`state_proj`、`act_proj` 与 `tac_film`，避免 TD3 双网络共享表征导致 Q 值相关性过高与过估计。
- **触觉 Modality Dropout**：Stage 2 训练 Actor 时以概率 `tactile_dropout`（模板默认 `0.1`）将整样本触觉置零，提升传感器偶发噪声/掉帧下的视觉鲁棒性（Critic 评估仍使用完整触觉，保证价值估计准确）。

#### (3) 接触自适应 BC 正则化权重 $\beta(\tau)$
基于原始力单位的双指合力差模长 $d(\tau) = \|F_L - F_R\|_2$（`compute_contact_imbalance_norm`）：

$$e(\tau) = \max\!\left(0,\; \frac{d(\tau) - d_0}{s_d}\right), \qquad \beta(\tau) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\,\exp\!\bigl(-\gamma_{\text{bc}}\, e(\tau)\bigr)$$

针对 SO-101 试管标定值（$\beta_{\max}=10.0,\; \beta_{\min}=3.0,\; d_0=28.0,\; s_d=30.0,\; \gamma_{\text{bc}}=1.0$）：
- **自由空间**（$d = 0$）→ $\beta = 10.0$
- **正常夹紧试管**（$d \approx 22 \le 28$）→ $\beta = 10.0$（死区保护，不被机械臂单动爪固有偏载误触发）
- **轻微碰壁**（$d = 43$）→ $e = 0.5$ → $\beta \approx 7.25$
- **明显卡滞**（$d = 58$）→ $e = 1.0$ → $\beta \approx 5.58$
- **严重顶死**（$d = 88$）→ $e = 2.0$ → $\beta \approx 3.95$
- **人类 HIL 接管步**：通过 `torch.where(human_mask, bc_max, sample_beta)` 强制保持满额 $\beta_{\max}$，确保人类纠偏示范不被削弱。

#### (4) Stage 1 跨模态 Visuo-Tactile RL Token（`vt_paper_v1`）
当 `--use_tactile` 开启时：
- **Encoder**：将 2 个单指触觉 token 投影到 $d=2048$，叠加可学习模态嵌入 $e_{\text{mod}} \in \mathbb{R}^{3 \times d}$（0=视觉前缀，1=左指，2=右指），构造序列 $[z_{1:M} + e_{\text{mod},0},\; z_{\text{tac},L} + e_{\text{mod},1},\; z_{\text{tac},R} + e_{\text{mod},2},\; e_{\text{rl}}]$，取末位作为跨模态 $z_{\text{rl}}$。
- **腕部视觉随机遮挡**（`--tactile_wrist_mask_prob 0.25`）：将前缀 token 后半段（`half = slen // 2`，对应 `camera_names: ["top", "wrist"]` 中的腕部相机视角）随机 mask，迫使 $z_{\text{rl}}$ 在腕部遮挡时借助触觉信息完成视觉前缀重建（带保底防全空 mask）。
- **联合重建损失**：

$$\mathcal{L}_{\text{stage1}} = \mathcal{L}_{\text{MSE}}\!\left(\hat{z}_{1:M},\; \operatorname{sg}(z_{1:M})\right) + \lambda_{\text{tac}} \,\mathcal{L}_{\text{MSE}}\!\left(\hat{\tau}_{\text{norm}},\; \operatorname{sg}(\tau_{\text{norm}})\right)$$

  其中 `tactile_recon_head` 为 `LN(d) → Linear(d, 256) → GELU → Linear(256, 54)`，默认 $\lambda_{\text{tac}} = 0.5$。

#### (5) 视触觉关键阶段检测 + 硬安全护盾
- **关键阶段分类器**（`CriticalPhaseClassifier`）：`tactile_dim > 0` 时使用 `vis_proj(z_dim→H)` + `proprio_proj(6→32)` + `tactile_proj(54→min(64, max(32, H//4)))` 拼接后接分类 MLP，保存为 `schema_version=2`（附带 `tactile_mean` / `tactile_std`）。
- **硬安全护盾**（`tactile_max_peak_fz = 140.0`）：在 Stage 2 训练与实机部署控制循环中，实时读取 `follower.tactile.read_features()["tactile_peak_fz"]`；当 `action_source == "ACTOR"` 且峰值 $F_z \ge 140.0$ 时，将该步目标姿态强制替换为 `last_valid_target`（保持姿态不继续加力），同时记录 `tactile_shield_steps` 与 `episode_peak_fz`。不影响 `HUMAN` / `RESET` / `VLA` 源。
- **可选软过载惩罚**（`tactile_overload_peak_fz = 110.0`, `tactile_overload_penalty = 0.0`）：通过 `StepRecord.step_penalty` 在 `build_stride2_transitions` 中累加到对应步的 `transition.rewards[index]`，默认 `0.0` 保持论文纯稀疏终局奖励。

### 1.4 端到端系统架构图

```mermaid
flowchart TB
    subgraph HW["SO-101 硬件与采集层"]
        ARM["SO-101 Follower (6DoF) + Top/Wrist 相机"]
        PAX["双指 Paxini MC-M2020-Elite (921600bps, 100Hz)"]
        DRV["DualPaxiniTactile (SN 绑定 + 并行 tare + rot90=1)"]
        PAX --> DRV
        ARM --> OBS["get_observation()"]
        DRV -->|"tactile (54,) + physics (16,)"| OBS
        OBS -->|"lerobot-record"| DS[("LeRobotDataset\nimages + state(6) + action(6)\n+ tactile(54) + tactile_physics(16)")]
    end

    subgraph CACHE["离线预计算层"]
        PI05F["冻结 π0.5 VLM Backbone\n(仅接收 images + state(6), 忽略 tactile*)"]
        DS --> PI05F
        PI05F -->|"prefix_out.mmap (fp16)\nprefix_mask.mmap"| MM[("MMap 缓存目录")]
        DS -->|"tactile.mmap (fp16, N×54)"| MM
    end

    subgraph S1["Stage 1: RL Token 压缩"]
        MM --> ENC["RLTokenEncoder\npaper_v1 (纯视觉) 或\nvt_paper_v1 (视觉+双指Token+腕部遮挡)"]
        ENC --> ZRL["z_rl (2048D)"]
        ZRL --> DEC["RLTokenDecoder\n因果重建 VLM + 辅助重建 tactile(54)"]
    end

    subgraph CRIT["关键阶段自动检测"]
        ZRL --> CLF["CriticalPhaseClassifier (schema v2)\nvis_proj + proprio_proj + tactile_proj"]
        CLF -->|"迟滞滤波 ON/OFF"| GATE{"关键阶段?"}
    end

    subgraph S2["Stage 2: 在线 RL (TD3 + 自适应 BC + HIL)"]
        ZRL --> ACT["RLTChunkActor\n均衡投影 + Zero-Init FiLM\n输出全量 chunk (10×6)"]
        ZRL --> CRI["RLTTwinCritic\n独立 q1_enc / q2_enc"]
        DRV -->|"tactile (54,)"| ACT
        DRV -->|"tactile (54,)"| CRI
        DRV -->|"|F_L - F_R| → β(τ)"| LOSS["Actor Loss\n-Q_min + β(τ)·BC\n(HIL 步保持 β_max)"]
        ACT --> SHIELD{"安全护盾\npeak Fz ≥ 140?"}
        GATE -->|"OFF: 执行 VLA"| CMD["send_validated_action()"]
        GATE -->|"ON: 激活 Actor"| ACT
        SHIELD -->|"否"| CMD
        SHIELD -->|"是: hold last_valid_target"| CMD
    end
```

---

## 2. 完整开发历程与踩坑记录

### 2.1 开发阶段时间线

1. **论文与源码研读**：梳理 RL-Token 论文（arXiv:2604.23073v2）与 `RL-Token-Pi05-open` 仓库实现，厘清视觉 token 压缩、`fp16 mmap` 缓存、关键阶段切换、参考条件全量输出 Actor（非残差）及远程推理方案。
2. **触觉接入方案设计**：结合 SO-101 夹爪结构与帕西尼双指阵列，确立 5 项创新点与 V0/V1/V2/V3 渐进消融路线。
3. **原始驱动审计与重构**：审查用户提供的单传感器脚本 `Read_Single_Sensor_Usb.py`，定位 6 项工程缺陷并重写为双指多线程驱动 + 实时 3D Web/CV2 可视化工具 [so101_tools/paxini_tactile.py](file:///Users/a1234/RL-Token-Pi05-open/so101_tools/paxini_tactile.py)。
4. **真机联调与试管标定**：双传感器接入本机 Mac，完成串口协议实测、方向校准（`rot90=1`）与夹持试管实测读数（左 62 / 右 48 / 偏载 22），固化至 [tactile_paxini_so101.json](file:///Users/a1234/RL-Token-Pi05-open/configs/tactile_paxini_so101.json)。
5. **仓库全链路集成**：分 6 步接入 SO-101 驱动、`feature_utils`、`lerobot-record`、`pi05_rlt` 策略与分类器、离线缓存、Stage 1、Stage 2、部署脚本、原生导出脚本、JSONC 模板与单元测试。
6. **diff 审计与本地验证**：修复 Stage 2 `prepare_resume_checkpoint` 契约、`test_paxini_tactile.py` 参数名与 `classifier_state_dict` 键名，通过全部 18 文件编译、JSONC 键校验、Python 3.8 兼容验证与纯 NumPy 单测。

### 2.2 原始帕西尼读取脚本审计（6 项缺陷与修复）

| 缺陷项 | 原始 `PalmTactileSensor` 问题 | 重构后解决方案 |
| :--- | :--- | :--- |
| **死区污染清零** | `tare()` 在应用死区滤波后的值上取平均，零漂被截断导致系统性偏置 | 在**原始传感器坐标系（未过滤、未旋转）**下累积 `_offset_raw`，调方向不失效 |
| **帧同步失步** | LRC 校验失败时直接丢弃整帧 42 字节，若错位会连续丢帧 | 校验失败仅滑动 **1 字节**重新搜索帧头 `0xAA 0x55` |
| **线程竞态** | `_offset_dist` 读写未加锁，`tare()` 与读线程并发访问易撕裂 | 全部状态（`_offset_raw`、方向参数、`_latest`）由 `threading.Lock` 保护 |
| **异常静默吞掉** | `except: pass` 掩盖断连、校验错与串口故障 | 精确计数 `lrc_errors`、`status_errors`、`io_errors` 并输出结构化日志 |
| **全局日志污染** | 导入模块时直接调用 `logging.basicConfig()`，劫持主程序日志 | 库模块仅创建 `logging.getLogger(__name__)`，`basicConfig` 仅放 `main()` |
| **数据结构与可视化** | 逐帧构造大量 Python dict，可视化仅显示 $F_z$ | 使用 NumPy 结构化 dtype `i1/i1/u1` 零拷贝解析；提供 3D 力柱 + 2D 热力图 + 黄色 $(F_x, F_y)$ 切向箭头 + CoP 轨迹 + 左右偏载仪表盘 |

### 2.3 硬件通信实测与实时 3D 可视化开发

- **实测响应帧（Hex 示例）**：`aa5525000100fb0e040000010000...00cd`
  - 帧头 `0xAA 0x55`，`resp_len = 37`（总长 42 字节），`addr = 1`，`func = 0xFB`，`reg = 1038 (0x040E)`，`status = 0x00`，27 字节分布式载荷（9 taxels × 3B），LRC `0xCD`。
- **极限吞吐压测**：同步轮询 RTT 约 **1.0 ms（~991 Hz）**，50/50 帧全部有效。
- **双指并发 `--check` 实测（`touchsim` 环境）**：
  - **LEFT** `/dev/cu.usbmodem5AA90258581`（SN `5AA9025858`）：`99.9 Hz`，122 帧，0 LRC / status / IO 错误，并行 tare 61 帧。
  - **RIGHT** `/dev/cu.usbmodem5AA90261041`（SN `5AA9026104`）：`100.0 Hz`，121 帧，0 LRC / status / IO 错误，并行 tare 60 帧。
- **排查并修复的两个现场问题**：
  1. **Python `base` 环境 `serial` 包冲突**：`/opt/anaconda3/bin/python` 中误装了同名 JSON/YAML 序列化库 `serial 0.0.97` 而非 `pyserial`，导致 `No module named 'serial.tools'`。我们在驱动中增加了 `hasattr(serial, "Serial")` 延迟检查与明确报错提示，并使用带真正 `pyserial` 的 `touchsim` 环境运行硬件后台（未私自修改用户全局 `base` 环境）。
  2. **Web UI 45 Hz 按钮吞点击**：早期 `renderOrientButtons` 每 22 ms 覆盖一次 `innerHTML`，导致鼠标点击方向校准按钮被中断；改为 `el.dataset.sig === sig` 脏检查后仅在状态变化时重绘，并为 `navigator.clipboard.writeText` 增加 `window.prompt` 降级。

### 2.4 试管实机标定与阈值推导

在实时 Web 界面（http://127.0.0.1:8765）完成方向对齐并稳定夹紧试管后测得（`scale_xy=1.0, scale_z=1.0`）：

- **左指**（SN `5AA9025858`）：`rot90=1`，其余 `false`，**Peak Fz ≈ 62**
- **右指**（SN `5AA9026104`）：`rot90=1`，其余 `false`，**Peak Fz ≈ 48**
- **双指偏载** `|F_L − F_R|`：**≈ 22**（SO-101 为 1 定爪 + 1 动爪结构，正常抓紧即存在固有不对称）

由此推导的参数映射：

| 参数 | 设定值 | 推导依据 |
| :--- | :--- | :--- |
| `taxel_fz_scale` | `80.0` | `62 / 80 ≈ 0.78`，正常抓取落入 `[0, 1]` 线性甜蜜区；`clip=3.0` 覆盖最高 `240` |
| `taxel_fxy_scale` | `40.0` | 切向摩擦通常约为法向力的 0.3~0.6 倍 |
| `imbalance_baseline` | `28.0` | 略高于正常夹持偏载 `22`（约 +27% 余量），防止自由空间移送误降 BC 权重 |
| `imbalance_scale` | `30.0` | 偏载超出基线 `30`（即达 `58`）时衰减系数 $e^{-1} \approx 0.368$ |
| `contact_bc_min` | `3.0` | 极端卡滞时仍保留 30% BC 锚定，防止动作大幅偏离安全流形 |
| `overload_peak_fz` | `110.0` | 约正常峰值 `62` 的 1.77 倍，用于可选软过载惩罚 |
| `max_peak_fz` | `140.0` | 约正常峰值 `62` 的 2.26 倍，作为硬安全护盾阈值 |
| Web/CV2 默认 `rangeFz` | `80`（上限 `200`） | 避免试管正常抓取（62）在原默认 `30` 量程下全红饱和 |

### 2.5 全链路集成避开的 4 个关键陷阱

1. **LeRobot `feature_utils.py` 注入陷阱**：`hw_to_dataset_features()` 会把所有 `float` 字段并入 `observation.state`（破坏 π0.5 的 6D 状态维度），且把所有 `tuple` 当作相机 `(H, W, C)`；`dataset_to_policy_features()` 会把所有 `observation.*` 映射成 `FeatureType.STATE` 注入 `NormalizerProcessorStep`。**解法**：保持 `SOFollower.observation_features` 不变，单独暴露 `tactile_dataset_features` 并在 `lerobot_record.py` 合并；`build_dataset_frame` 支持 1D `ndarray`；`dataset_to_policy_features` 跳过 `observation.tactile` 与 `observation.tactile_physics`。
2. **既有单元测试的严格契约**：
   - `tests/test_pi05_rlt_paper_heads.py` 锁死了 `use_tactile=False` 时的 `state_dict` 键名（`net.0/net.2` 与 `q1.0/q1.2/q2.0/q2.2`）。
   - `tests/test_rlt_core_journal.py` 锁死了纯视觉 `Transition.to_numpy()` 精确 18 个字段。
   - `tests/test_critical_classifier.py` 锁死了 `tactile_dim=0` 时 2 参数前向调用与扁平 `net.*`。
3. **断点续训与导出维度推断**：
   - `train_rlt_stage2_pi05.py` 的 `prepare_resume_checkpoint` 原仅放行 `actor_contract == "paper_full_output_v1"`，已扩展为同时接受 `"vt_full_output_v1"`。
   - `export_rlt_pretrained.py` 原先通过 `net.0.weight.shape[1] - state_dim - C*action_dim` 反推 `rlt_hidden_dim`，在触觉模式下 `net.0.weight` 宽度为 `hidden_dim + 32 + 64 + tactile_embed_dim`；已改为从 `vis_proj.1.weight.shape[1]` 反推并分别校验触觉/纯视觉宽度。
4. **单测与真实接口一致化**：在本地复核时发现 `normalize_tactile_grid_np` 关键字为 `taxel_fxy_scale`/`taxel_fz_scale`、`CriticalPhaseDetector` 读取键名为 `classifier_state_dict`（而非 `state_dict`），已在 [test_paxini_tactile.py](file:///Users/a1234/RL-Token-Pi05-open/tests/test_paxini_tactile.py) 修正。

---

## 3. 分模块实现细节与数据契约

### 3.1 硬件通信协议与特征布局

- **USB 转串口芯片**：WCH CH343（`VID=0x1A86`, `PID=0x55D3`），`baudrate=921600`，`poll_hz=100.0`，`sensor_id=1`。
- **单 taxel 编码**：`_TAXEL_DTYPE = [("fx", "i1"), ("fy", "i1"), ("fz", "u1")]`（$F_x, F_y \in [-128, 127]$ 有符号 int8，$F_z \in [0, 255]$ 无符号 uint8）。
- **`observation.tactile` — `(54,)` `float32`**：按 `(finger, row, col, axis)` 展平，其中 `finger`：`0=left, 1=right`；`row, col ∈ {0, 1, 2}`；`axis`：`0=fx, 1=fy, 2=fz`。特征名格式：`tactile.{left|right}.r{0..2}_c{0..2}.{fx|fy|fz}`。
- **`observation.tactile_physics` — `(16,)` `float32`**（原始单位，用于监控/离线分析）：

| 索引 | 特征名 | 含义 |
| :--- | :--- | :--- |
| `0:3` | `tactile.left.res_{fx,fy,fz}` | 左指 9 点三维合力 $F_L$ |
| `3:6` | `tactile.right.res_{fx,fy,fz}` | 右指 9 点三维合力 $F_R$ |
| `6:9` | `tactile.sum.{fx,fy,fz}` | 双指总合力 $F_L + F_R$ |
| `9:12` | `tactile.diff.{fx,fy,fz}` | 双指合力差 $F_L - F_R$（偏载） |
| `12:14` | `tactile.left.cop_{x,y}` | 左指压力中心 `[-1, 1]` |
| `14:16` | `tactile.right.cop_{x,y}` | 右指压力中心 `[-1, 1]` |

> 注：模型内部 `compute_tactile_physics_torch` 对归一化后的 `(B, 2, 3, 3, 3)` 采用 **均值（÷9）** 与 `0.5*(res_l + res_r)`，以保持送入神经网络的各通道量级在 $O(1)$。

### 3.2 标定配置与 JSONC 模板

- **硬件标定**：[configs/tactile_paxini_so101.json](file:///Users/a1234/RL-Token-Pi05-open/configs/tactile_paxini_so101.json)（支持 `//` 与 `/* */` 注释）
- **Stage 2 训练模板**：[configs/stage2_pi05_tactile.json](file:///Users/a1234/RL-Token-Pi05-open/configs/stage2_pi05_tactile.json)（共 70 键，已 AST 校验全部匹配 `train_rlt_stage2_pi05.py` `argparse`）
- **部署评估模板**：[configs/infer_pi05_tactile.json](file:///Users/a1234/RL-Token-Pi05-open/configs/infer_pi05_tactile.json)（共 79 键，已 AST 校验全部匹配 `infer_rlt_stage2_pi05.py` `argparse`）

### 3.3 LeRobot 机器人与采集隔离链路

```mermaid
flowchart LR
    OBS["SOFollower.get_observation()"] --> K1["6× *.pos + top/wrist RGB"]
    OBS --> K2["tactile (54,) + tactile_physics (16,)"]
    K1 --> BDF["build_dataset_frame()"]
    K2 -->|"1D ndarray 直通"| BDF
    BDF --> PARQ["LeRobotDataset (Parquet + Video)"]
    PARQ --> D2P["dataset_to_policy_features()"]
    D2P -->|"保留 images + state(6) + action(6)"| PI05["π0.5 微调与推理 (零改动)"]
    D2P -.->|"显式跳过 observation.tactile*"| SKIP["不进入 π0.5 Normalizer"]
    PARQ -->|"读取 observation.tactile"| RLT["precompute / Stage 1 / Critical / Stage 2"]
```

### 3.4 `pi05_rlt` 模型结构与张量维度

默认超参：`vlm_hidden_dim = rlt_hidden_dim = 2048`、`state_dim = action_dim = 6`、`n_action_steps_rl = 10`、`hidden_dim = 256`、`tactile_dim = 54`、`tactile_embed_dim = 64`。

| 模块 | 纯视觉输入 (`use_tactile=False`) | 触觉模式 (`use_tactile=True`) | 输出 |
| :--- | :--- | :--- | :--- |
| `PaxiniTactileEncoder` | 未实例化 | `(B, 54)` → `(B, 2, 3, 3, 3)` → 共享 Conv2d `(3→32→32)` + 16D 物理 → 112D → `LN-Linear-GELU-LN` | `(B, 64)`；单指 token `(B, 2, 37)` |
| `RLTokenEncoder` | `[z_1:M, e_rl]` `(B, M+1, 2048)` | `vt_paper_v1`: `[z_1:M + mod0, tok_L + mod1, tok_R + mod2, e_rl]` `(B, M+3, 2048)` | `z_rl (B, 2048)` |
| `RLTokenDecoder` | `[z_rl, sg(z_1:M-1)]` 因果重建 | 同左 + `reconstruct_tactile(z_rl)` | `(B, M, 2048)` + `(B, 54)` |
| `RLTChunkActor` | `concat(2048, 6, 60) = 2114` → `net` | `vis(256)` [FiLM by `z_tac`] + `state(32)` + `ref(64)` + `z_tac(64)` = **`416`** → `net` | `mean, std (B, 10, 6)` |
| `RLTTwinCritic` | `concat(2048, 6, 60) = 2114` → `q1/q2` | 独立 `q1_enc`/`q2_enc`，各拼接 `416` → `q1/q2` | `q1, q2 (B, 1)` |
| `CriticalPhaseClassifier` | `concat(2048, 6) = 2054` → `net` | `vis(256) + proprio(32) + tac(64) = 352` → `net` | `logits (B, 2)` |

### 3.5 Checkpoint / Replay / MMap 兼容性契约

| 产物 | 纯视觉模式 | 触觉模式 |
| :--- | :--- | :--- |
| MMap 缓存 | `prefix_out.mmap`, `prefix_mask.mmap`, `meta.json` | 额外生成 `tactile.mmap`（`fp16`, `(N, 54)`），`meta.json` 记录 `has_tactile`/`tactile_dim` |
| Stage 1 checkpoint | `rlt_architecture = "paper_v1"`, `image_only = True` | `rlt_architecture = "vt_paper_v1"`, `image_only = True` |
| Critical classifier | `schema_version = 1`, `tactile_dim = 0` | `schema_version = 2`, `tactile_dim = 54`, 含 `tactile_mean` / `tactile_std` |
| Replay journal | 每条记录精确 **18 字段** | 每条记录 **20 字段**（追加 `tactile`, `next_tactile`, `fp16`） |
| Stage 2 checkpoint | `schema_version = 3`, `actor_contract = "paper_full_output_v1"` | `schema_version = 3`, `actor_contract = "vt_full_output_v1"`，含触觉 provenance 字段 |

> **组合兼容性**：Stage 1 使用 `paper_v1`（纯视觉）**可以**搭配 Stage 2 `vt_full_output_v1`（即 V1/V2 方案）；但若 Stage 1 为 `vt_paper_v1`（V3），Stage 2 与部署阶段**必须**开启 `--use_tactile` 与 `--tactile_config`。

### 3.6 完整文件改动清单（21 个文件）

**新增（6 个）**
1. [configs/tactile_paxini_so101.json](file:///Users/a1234/RL-Token-Pi05-open/configs/tactile_paxini_so101.json)（55 行）— 双指 Paxini 实机标定与安全阈值配置
2. [configs/stage2_pi05_tactile.json](file:///Users/a1234/RL-Token-Pi05-open/configs/stage2_pi05_tactile.json)（112 行）— Stage 2 在线 RL 触觉配置模板
3. [configs/infer_pi05_tactile.json](file:///Users/a1234/RL-Token-Pi05-open/configs/infer_pi05_tactile.json)（113 行）— 实机部署评估触觉配置模板
4. [lerobot/src/lerobot/robots/so_follower/paxini_tactile.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/robots/so_follower/paxini_tactile.py)（723 行）— 规范化双指驱动、特征计算与 JSONC 加载模块
5. [so101_tools/paxini_tactile.py](file:///Users/a1234/RL-Token-Pi05-open/so101_tools/paxini_tactile.py)（1,647 行）— 独立 `--check` 体检与 60 FPS 暗色主题 Web 3D / OpenCV 可视化工作台
6. [tests/test_paxini_tactile.py](file:///Users/a1234/RL-Token-Pi05-open/tests/test_paxini_tactile.py)（365 行）— 6 条纯 NumPy 单测 + 5 条 PyTorch 单测

**修改（15 个）**
1. [lerobot/src/lerobot/robots/so_follower/config_so_follower.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/robots/so_follower/config_so_follower.py) — 增加 `tactile_config_path`、`tactile_tare_on_connect`、`tactile_tare_duration_s`
2. [lerobot/src/lerobot/robots/so_follower/so_follower.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/robots/so_follower/so_follower.py) — 连接初始化、自动清零、`tare_tactile()`、`tactile_dataset_features`、观测挂载与安全断开
3. [lerobot/src/lerobot/utils/feature_utils.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/utils/feature_utils.py) — 1D `ndarray` 帧组装；`dataset_to_policy_features` 跳过 `observation.tactile*`
4. [lerobot/src/lerobot/scripts/lerobot_record.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/scripts/lerobot_record.py) — 合并 `robot.tactile_dataset_features`
5. [lerobot/src/lerobot/policies/pi05_rlt/configuration_pi05_rlt.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/policies/pi05_rlt/configuration_pi05_rlt.py) — 触觉超参与合法性校验，支持 `vt_paper_v1`
6. [lerobot/src/lerobot/policies/pi05_rlt/modeling_pi05_rlt.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/policies/pi05_rlt/modeling_pi05_rlt.py) — `PaxiniTactileEncoder`、归一化/物理量/自适应 BC、Stage 1 VT 融合、Actor/Critic 均衡投影 + FiLM、`PI05RLTPolicy` 全链路透传
7. [lerobot/src/lerobot/policies/pi05_rlt/critical.py](file:///Users/a1234/RL-Token-Pi05-open/lerobot/src/lerobot/policies/pi05_rlt/critical.py) — 视触觉 `CriticalPhaseClassifier` 与 `CriticalPhaseDetector`
8. [scripts/rlt_core.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/rlt_core.py) — `Transition` / `BoundaryContext` / `write_warmup_interval_records` 可选触觉字段
9. [scripts/precompute_pi05_embeddings.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/precompute_pi05_embeddings.py) — 自动写 `tactile.mmap` 及 `meta.json` 标记
10. [scripts/train_rlt_stage1_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/train_rlt_stage1_pi05.py) — `--use_tactile`、mmap 懒加载、腕部 token 遮挡与触觉辅助重建损失
11. [scripts/precompute_critical_zrl.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/precompute_critical_zrl.py) — 兼容 `vt_paper_v1` 并在 `.npz` 自动保存 `tactile`
12. [scripts/train_critical_classifier.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/train_critical_classifier.py) — `--use_tactile`、`.npz` 与实时 record log 加载、schema v2 落盘
13. [scripts/train_rlt_stage2_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/train_rlt_stage2_pi05.py) — 触觉 Stage 2 全流程、tactile dropout、自适应 $\beta(\tau)$、安全护盾、软惩罚、回合间清零与 `vt_full_output_v1` 续训
14. [scripts/infer_rlt_stage2_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/infer_rlt_stage2_pi05.py) — 自动识别 `vt_*` checkpoint、`EpisodeDatasetRecorder` 录制触觉、安全护盾与回合间清零
15. [scripts/export_rlt_pretrained.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/export_rlt_pretrained.py) — 支持 `vt_paper_v1` / `vt_full_output_v1` 导出与维度校验

---

## 4. 端到端实操流程（已核对 CLI 参数）

> 以下所有 CLI 参数均已与 `scripts/*.py` 中的 `add_argument(...)` 逐一核对。Linux 串口通常为 `/dev/ttyACM*`（必要时执行 `sudo usermod -aG dialout $USER`），macOS 为 `/dev/cu.usbmodem*`。

### Step 0：环境与标定上线前检查

1. **确认 `pyserial` 正确安装**（避免与无关包 `serial 0.0.97` 冲突）：
   ```bash
   python -c "import serial, serial.tools.list_ports; print(serial.__file__)"
   # 若报错 ModuleNotFoundError: No module named 'serial.tools'，在目标 conda 环境中执行：
   # pip uninstall -y serial && pip install pyserial
   ```
2. **复核 `rot90=1` 下的切向力箭头方向**：在 Web 界面中分别**向上、向右轻轻搓动**左右传感器，观察黄色 `(Fx, Fy)` 箭头。若与实际手指移动方向偏转 90°，将 [configs/tactile_paxini_so101.json](file:///Users/a1234/RL-Token-Pi05-open/configs/tactile_paxini_so101.json) 对应手指的 `"rotate_shear_with_rot90"` 改为 `true`。
3. **核对物理量纲（可选）**：当前 `scale_xy=1.0, scale_z=1.0` 使用原始计数，训练直接可用；若论文/简历需要以牛顿（N）汇报接触力，查阅 MC-M2020-Elite 手册中的 LSB 换算系数（如 `0.1 N/LSB`），按比例同步缩放 `normalization` 与 `safety` 阈值。
4. **释放串口**：运行采集、Stage 2 训练或部署前，务必关闭正在运行的 `so101_tools/paxini_tactile.py` 可视化进程（USB 串口为独占占用）。

### Step 1：硬件体检与实时 3D 可视化

```bash
# 快速体检（绑定标定文件、并行清零、打印帧率与错误计数后退出）
python so101_tools/paxini_tactile.py \
  --config configs/tactile_paxini_so101.json --check

# 启动实时 3D Web 工作台（默认 Fz Max = 80，浏览器打开 http://127.0.0.1:8765）
python so101_tools/paxini_tactile.py \
  --config configs/tactile_paxini_so101.json --backend web --port 8765

# 无硬件离线演示
python so101_tools/paxini_tactile.py \
  --config configs/tactile_paxini_so101.json --mock --backend web --port 8765
```

### Step 2：遥操采集带触觉数据集

建议首批采集 **50~80 条**高质量试管插架演示（包含轻微孔位偏移时的“轻触孔沿 → 试探微调 → 顺滑插入”动作，让触觉数据覆盖真实的接触与纠偏模式）：

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_follower \
  --robot.tactile_config_path=configs/tactile_paxini_so101.json \
  --robot.cameras='{ top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30} }' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=so101_leader \
  --dataset.repo_id=local/so101_test_tube_tactile \
  --dataset.num_episodes=60 \
  --dataset.single_task="Pick up the black test tube and insert it into the hole in the white rack"
```

采集完成后快速抽检 `meta/info.json`，确认包含 `observation.tactile`（shape `[54]`）与 `observation.tactile_physics`（shape `[16]`），且 `observation.state` 仍为 `[6]`。

### Step 3：微调冻结基底 π0.5

`dataset_to_policy_features` 会自动跳过 `observation.tactile*`，微调命令与原版完全一致（参考 `README.zh-CN.md` 设置 batch size、学习率与设备）：

```bash
lerobot-train \
  --policy.type=pi05 \
  --policy.pretrained_path=/path/to/base_pi05 \
  --dataset.repo_id=local/so101_test_tube_tactile \
  --output_dir=outputs/pi05_test_tube_sft
```

### Step 4：预计算 fp16 mmap 缓存（含 `tactile.mmap`）

> 若数据量较大，可用 `--shard_index` / `--shard_count` 多卡并行分片预计算。

```bash
python scripts/precompute_pi05_embeddings.py \
  --pi05_path outputs/pi05_test_tube_sft/checkpoints/last/pretrained_model \
  --tokenizer_path /path/to/paligemma_tokenizer \
  --dataset_repo_id local/so101_test_tube_tactile \
  --output_dir outputs/pi05_cache_tactile \
  --batch_size 16 \
  --device cuda
```

检查 `outputs/pi05_cache_tactile/meta.json` 中 `"has_tactile": true` 且存在 `tactile.mmap`。

### Step 5：Stage 1 压缩训练（V1 纯视觉 vs V3 跨模态 VT）

```bash
# 5a. V1 基线：纯视觉 RL Token (paper_v1)，可先用 --dry_run 做 1 步校验
python scripts/train_rlt_stage1_pi05.py \
  --precomputed_path outputs/pi05_cache_tactile \
  --output_dir outputs/rlt_stage1_v1 \
  --steps 30000 --batch_size 256 --use_amp --device cuda

# 5b. V3 创新：跨模态 Visuo-Tactile RL Token (vt_paper_v1) + 腕部随机遮挡 + 辅助触觉重建
python scripts/train_rlt_stage1_pi05.py \
  --precomputed_path outputs/pi05_cache_tactile \
  --output_dir outputs/rlt_stage1_vt \
  --steps 30000 --batch_size 256 --use_amp --device cuda \
  --use_tactile \
  --tactile_dim 54 \
  --tactile_recon_weight 0.5 \
  --tactile_wrist_mask_prob 0.25 \
  --tactile_fxy_scale 40.0 \
  --tactile_fz_scale 80.0
```

> 建议先加 `--dry_run` 确认前向/反向 finite 且无 NaN 后再正式训练。

### Step 6：关键阶段标注与视触觉分类器训练

```bash
# 6a. 标注每条演示中的“关键阶段”区间（试管接近孔口 → 完成插入）
python scripts/annotate_dataset.py \
  --dataset_path /path/to/local/so101_test_tube_tactile \
  --annotations_out outputs/critical_annotations.json \
  --camera observation.images.wrist \
  --fps 30.0

# 6b. 预计算关键阶段 z_rl（自动兼容 vt_paper_v1 并在 .npz 中保存 tactile）
python scripts/precompute_critical_zrl.py \
  --pi05_path outputs/pi05_test_tube_sft/checkpoints/last/pretrained_model \
  --tokenizer_path /path/to/paligemma_tokenizer \
  --rlt_checkpoint outputs/rlt_stage1_vt/best_checkpoint.pt \
  --dataset_path /path/to/local/so101_test_tube_tactile \
  --annotations outputs/critical_annotations.json \
  --output outputs/critical_zrl_vt.npz \
  --device cuda

# 6c. 训练视触觉关键阶段分类器 (schema v2)
python scripts/train_critical_classifier.py \
  --precomputed_zrl outputs/critical_zrl_vt.npz \
  --use_tactile \
  --output outputs/critical_clf_vt.pt \
  --epochs 30 --val_episodes 5 --tv_weight 0.05 --device cuda
```

> 也可对比不加 `--use_tactile` 的纯视觉分类器验证集准确率（`val_acc`），作为触觉对阶段检测增益的直接证据。

### Step 7：Stage 2 在线 RL 训练（含 HIL 介入）

先填写 [configs/stage2_pi05_tactile.json](file:///Users/a1234/RL-Token-Pi05-open/configs/stage2_pi05_tactile.json) 中的 4 个模型/统计路径与串口/相机索引：

```bash
# 7a. 首次必须 dry_run 校验（配置默认 dry_run: true，不打开串口与相机）
python scripts/train_rlt_stage2_pi05.py --config configs/stage2_pi05_tactile.json

# 7b. 将 dry_run 改为 false 后正式上真机训练
python scripts/train_rlt_stage2_pi05.py --config configs/stage2_pi05_tactile.json

# 7c. 另开终端实时可视化 RL 指标曲线（浏览器打开 http://127.0.0.1:8000）
python scripts/plot_rl_metrics.py --config configs/stage2_pi05_tactile.json --live --port 8000
```

**常用运行快捷键**：`c` 手动切换关键阶段 | `a` 开关 Actor 接管 | `p` 手动预定位（`manual_positioning: true` 时） | `g` 跳过本回合 | `f` 提前结束本回合 | `y/n/d` 终局成功/失败/丢弃评分 | `q` 安全退出 | 移动 Leader 臂自动触发 HIL 人类示范接管。

### Step 8：实机部署评估与 Rollout 录数

填写 [configs/infer_pi05_tactile.json](file:///Users/a1234/RL-Token-Pi05-open/configs/infer_pi05_tactile.json)（将 `resume_from` 指向 `outputs/rlt_stage2_tactile/final_checkpoint.pt`）：

```bash
# 先保持 dry_run: true 校验 provenance 与维度，再改为 false 上机评估
python scripts/infer_rlt_stage2_pi05.py --config configs/infer_pi05_tactile.json
```

> 将 `"record_dataset": true` 打开后，`EpisodeDatasetRecorder` 会自动同步录制 `observation.tactile (54,)` 与 `observation.tactile_physics (16,)`，可用于下一轮迭代数据飞轮（DAgger / SFT 再微调）。

### Step 9：导出 LeRobot 原生 `pretrained_model`

```bash
python scripts/export_rlt_pretrained.py \
  --stage1-checkpoint outputs/rlt_stage1_vt/best_checkpoint.pt \
  --stage2-checkpoint outputs/rlt_stage2_tactile/final_checkpoint.pt \
  --pi05-path outputs/pi05_test_tube_sft/checkpoints/last/pretrained_model \
  --output-dir outputs/rlt_export_vt
```

### 4.1 双机/远程推理部署思路

若本地机器（如 Mac）无大显存 NVIDIA GPU（π0.5 推理 + Stage 2 在线 RL 建议 16~24 GB+ VRAM，推荐 RTX 4090 / A100）：
- **离线阶段（Step 3~6）**：本地采集好 `LeRobotDataset` 后 `rsync` 到远端 GPU 服务器完成 π0.5 微调、mmap 缓存、Stage 1 与关键阶段分类器训练。
- **在线阶段（Step 7~8）**：
  - **推荐**：把 SO-101 与双 Paxini 直接插到局域网内带独显的 Ubuntu 工作站（最低延迟、无网络抖动）。
  - **备选远程方案**：基于 LeRobot `async_inference` / `lerobot.rl` Actor-Learner 拆分或 ZMQ 转发相机 + 6D 状态 + 54D 触觉；注意每帧触觉仅 `54 × 4 = 216 bytes`（100 Hz 仅 ~21 KB/s），带宽开销几乎为零，**但硬件安全护盾（`peak_fz >= 140`）必须留在机器人本地控制端执行**以保证毫秒级响应。

---

## 5. 后续实验规划与消融方案

### 5.1 渐进式实验路线（6 周里程碑）

| 阶段 | 时间 | 核心目标 | 交付物与验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase A** | 第 1 周 | 硬件复核、切向力方向校验、采集 60~80 条试管插架数据集 | `lerobot-record` 数据集（`observation.tactile` 0 NaN、fresh > 99%） |
| **Phase B** | 第 2 周 | 微调 π0.5 + 跑通 **V0 纯视觉基线**（Stage 1 `paper_v1` + 关键阶段 + Stage 2 评估） | 拿到 V0 初始 SFT 成功率（目标 20%~45%，留足 RL 提升空间）及 V0 RL 曲线 |
| **Phase C** | 第 3 周 | 跑通 **V1/V2（Stage 2 触觉 FiLM + 自适应 BC）** 与 `proj_concat` 消融 | 验证零初始化冷启动稳定性、安全护盾触发次数与成功率提升 |
| **Phase D** | 第 4 周 | 训练 **V3（Stage 1 `vt_paper_v1` + 腕部遮挡重建）** 与视触觉关键阶段分类器 | 对比 Stage 1 重建损失、分类器 `val_acc`/切换延迟、Stage 2 样本效率 |
| **Phase E** | 第 5 周 | **泛化与鲁棒性压力测试**（半遮挡腕部相机、换透明/磨砂试管、试管架偏移 ±5 mm） | 量化 V3 相对 V0/V1 在视觉退化下的优势 |
| **Phase F** | 第 6 周 | 整理图表、录制对比 Demo 视频、导出 checkpoint 与撰写简历/技术博客 | 完整消融表、成功率/峰值力曲线、30s 加速对比视频 |

> **关键经验**：选择 π0.5 SFT checkpoint 时，不要选已经 95% 成功的过简单任务，也不要选 0% 成功完全碰不到孔口的 checkpoint；**SFT 成功率在 20%~50%**（能稳定抓起并移到孔口上方，但插孔阶段易卡边/倾斜）是最适合展示 RL-Token + 触觉后训练收益的区间。

### 5.2 核心消融实验矩阵

| 编号 | Stage 1 架构 | Stage 2 融合 | 自适应 $\beta(\tau)$ | 腕部遮挡 `mask_prob` | 关键阶段分类器 | 实验目的 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SFT** | — | —（纯 π0.5） | — | — | — | 冻结 VLA 基线 |
| **V0** | `paper_v1` | 无（纯视觉） | 关 | — | 纯视觉 | 原版 RL-Token 基线 |
| **V1a** | `paper_v1` | `proj_concat` | 关 | — | 视触觉 | 验证加入触觉模态的基础收益 |
| **V1b** | `paper_v1` | `gated` (FiLM) | 关 | — | 视触觉 | 验证零初始化 FiLM 相对拼接的增益 |
| **V2** | `paper_v1` | `gated` (FiLM) | **开** | — | 视触觉 | 验证接触自适应 BC 对卡滞纠偏的增益 |
| **V3-nomask** | `vt_paper_v1` | `gated` (FiLM) | 开 | `0.0` | 视触觉 | 隔离 Stage 1 早期融合的贡献 |
| **V3 (Full)** | `vt_paper_v1` | `gated` (FiLM) | **开** | **`0.25`** | **视触觉** | 完整跨模态方法（腕部遮挡跨模态补全） |

**建议控制变量**：所有组别固定相同的 π0.5 SFT 权重、相同的 `warmup_episodes=20`、相同的测试初始位姿集合（如 5 个标定位姿 × 每位姿 4 次 = 20 回合盲测）、相同的安全护盾阈值 `140.0`（V0 也可仅挂载传感记录峰值力但不输入策略，实现公平力学对比）。

### 5.3 量化评估指标体系

1. **任务成功率（Success Rate, %）**：20 次标准测试回合中完整插入且无损坏的比例（按标准位姿与 ±5 mm 扰动位姿分开统计）。
2. **样本效率（Episodes to 80% SR / Updates）**：在线 RL 达到目标成功率所需的真机回合数与总交互时长。
3. **HIL 人类介入率（Intervention Rate）**：人类接管步数占总关键阶段步数的比例及随回合下降曲线。
4. **接触安全性指标**：
   - 单回合平均/最大峰值法向力 `peakFz`
   - 安全护盾触发率（`shield_steps / actor_steps`）
   - 过载事件次数（`peakFz > 110`）
5. **插入流畅度指标**：进入关键阶段到成功插入的平均耗时（秒）与平均步数。
6. **关键阶段分类器指标**：留出集 `val_acc`、F1、ON/OFF 边界帧误差（frames）与抖动次数。
7. **视觉退化鲁棒性**：人工遮挡腕部相机镜头 30%~50% 或改变光照后的成功率保持率。

### 5.4 实验日志记录模板

```markdown
| Run ID | 方案 | 训练回合数 | 总 Updates | 标准 SR (x/20) | 偏移±5mm SR | 遮挡 SR | 平均 Peak Fz | Shield 步数 | HIL 占比 | 平均插孔耗时(s) | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| run_01 | SFT (π0.5) | 0 | 0 | /20 | /20 | /20 | | — | — | | 基底检查点 step= |
| run_02 | V0 (Pure Vis) | 60 | | /20 | /20 | /20 | | | | | |
| run_03 | V1a (Concat) | 60 | | /20 | /20 | /20 | | | | | |
| run_04 | V1b (FiLM) | 60 | | /20 | /20 | /20 | | | | | |
| run_05 | V2 (+AdapBC) | 60 | | /20 | /20 | /20 | | | | | |
| run_06 | V3 (Full VT) | 60 | | /20 | /20 | /20 | | | | | |
```

### 5.5 常见异常与调参速查

| 现象 | 可能原因 | 调整建议 |
| :--- | :--- | :--- |
| Actor 刚接管就偏离轨迹或抖动 | `contact_bc_min` 过小或 `actor_start_updates` 太早 | 提高 `actor_start_updates`（如 `1500`）、收紧 `actor_max_relative_target`、检查 `tactile_fusion` 是否为 `"gated"` |
| 卡在孔沿时 Actor 仍然“死顶”不微调 | `imbalance_baseline` 偏高导致 $\beta(\tau)$ 未放松，或 `contact_bc_min` 偏高 | 从日志观察真实卡滞时的 `|F_L - F_R|`，将 `contact_imbalance_baseline` 贴近正常值上限（如 `26~28`），`contact_imbalance_scale` 调小至 `20` |
| 安全护盾频繁误触发 | 夹紧力本身偏大或回合间未空载清零（漂移叠加） | 确认 `reset_between_episodes` 回到张开空载姿态后再 `tare`；必要时把 `tactile_max_peak_fz` 从 `140` 适度上调至 `155~165` |
| `Stage 2` 训练启动报 `provenance does not match` | 续训时修改了 `tactile_fusion`、`tactile_embed_dim`、`contact_adaptive_bc` 或 Stage 1 路径 | 续训必须保持与 checkpoint 一致的超参与路径；更换方案请清空 `resume_from` 并指向新的 `output_dir` |
| 夹持读数出现负漂移或偏载突变 | 传感器贴片松动、上电未预热或带物体状态下触发了自动 `tare` | 每次开机静置 3~5 s；使用 `--manual_positioning` 时手动确认夹爪空载 |
| Stage 1 `--use_tactile` 报错缺 `tactile.mmap` | 缓存是旧版纯视觉脚本生成，或数据集不含 `observation.tactile` | 重新执行 Step 4 `precompute_pi05_embeddings.py` |

---

## 6. 当前验证状态、已知边界与面试提炼

### 6.1 本机已完成验证

| 检查项 | 执行环境 | 命令 / 范围 | 结果 |
| :--- | :--- | :--- | :--- |
| **语法编译** | Python 3.13.5 (`base`) | `python -m py_compile`（全部 18 个新增/修改 `.py`） | **全部通过**（`exit 0`） |
| **JSONC 键校验** | Python 3.13.5 (`base`) | AST 解析 `add_argument` 核对 `stage2_pi05_tactile.json`（70 键）与 `infer_pi05_tactile.json`（79 键） | **`unknown=[]` 全部匹配** |
| **Python 3.8 兼容性** | Python 3.8.20 (`touchsim`) | 共享驱动 mock 并行 tare/read + `so101_tools/paxini_tactile.py --config ... --mock --check` | **通过**（`rot90=1`, `100.4/100.7 Hz`, 0 错帧） |
| **真机双传感器联调** | Python 3.8.20 (`touchsim`) | `so101_tools/paxini_tactile.py --check` + 实时 Web 工作台 | **通过**（`99.9/100.0 Hz`, 0 错帧，峰值 RTT ~1 ms / 991 Hz） |
| **单元测试** | Python 3.13.5 (`base`) | `pytest tests/test_paxini_tactile.py -v` | **6 passed, 5 skipped**（本机无 `torch`，5 条 PyTorch 单测自动跳过） |

### 6.2 GPU 训练机首次同步必跑回归测试

将仓库同步至安装了 `torch` 与 `lerobot` 的 GPU 训练机后，**第一步**执行：

```bash
pytest \
  tests/test_paxini_tactile.py \
  tests/test_pi05_rlt_paper_heads.py \
  tests/test_pi05_rlt_paper_stage1.py \
  tests/test_critical_classifier.py \
  tests/test_rlt_core_journal.py \
  tests/test_export_helpers.py -v
```

验收目标：全部 **PASSED（0 failed, 0 skipped）**，同时确认纯视觉旧契约与触觉新契约均无回归。

### 6.3 已知边界与可选增强脚本

核心主链路（采集 → 预计算 → Stage 1 → 关键阶段提取/训练 → Stage 2 训练/续训 → 部署/录数 → 原生导出）已全部支持触觉。以下 **5 个离线辅助脚本**暂未适配 `vt_*` / `tactile` 字段，如后续需要可直接按相同模式扩展：

1. [scripts/verify_rlt_checkpoints.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/verify_rlt_checkpoints.py)（第 62、83 行仍硬编码校验 `paper_v1` 与 `paper_full_output_v1`）
2. [scripts/evaluate_critical_classifier.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/evaluate_critical_classifier.py)（离线评测暂未向 `CriticalPhaseDetector.update` 传入 `tactile`）
3. [scripts/visualize_critical_classifier.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/visualize_critical_classifier.py)（时间轴可视化暂未传入 `tactile`）
4. [scripts/extract_annotated_warmup.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/extract_annotated_warmup.py)（从标注演示离线构造 warmup journal 暂未打包第 4 元组 `tactile`；`rlt_core.write_warmup_interval_records` 接口已预留 4 元组支持）
5. [scripts/extract_warmup_from_cache.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/extract_warmup_from_cache.py)（同上，待需要离线 seed 触觉 replay 时补齐即可）

### 6.4 简历与面试表达参考

- **一句话项目总结**：在开源 VLA 在线 RL 后训练框架 **RL-Token (π0.5)** 与 **SO-101** 机械臂上，**零修改冻结 3B VLA 主干**，端到端集成双指 3×3×3D 帕西尼阵列触觉，提出**空间对称编码 + 零初始化 FiLM 接触门控 + 偏载死区自适应 BC 正则 + 跨模态遮挡重建 RL Token**，面向透明试管插架等接触密集型任务完成软硬件闭环。
- **高频面试追问准备**：
  1. *为什么不把触觉直接拼进 π0.5 的 `observation.state`？* → 破坏预训练分布、需要高成本重训 3B 主干；后训练层轻量旁路融合更样本高效且可随时消融。
  2. *2048D 视觉 token 和 54D 触觉直接 concat 会怎样？* → 维度与梯度尺度失衡导致触觉被淹没；因此做独立 `LayerNorm` + 均衡投影 + 有界 `tanh` 零初始化 FiLM。
  3. *为什么 `imbalance_baseline` 不设为 0 而设为 28？* → SO-101 单定爪/单动爪结构在正常抓紧试管时已有 ~22 的固有偏载；引入实测死区避免自由空间/正常移送误降 BC 权重。
  4. *HIL 人类接管步为什么不跟着降低 $\beta(\tau)$？* → 人类纠偏恰恰发生在卡滞偏载最大的时刻，如果此时降低 BC 权重会削弱最宝贵的示范信号。
  5. *为什么 Stage 2 的 Twin Critic 不共享触觉编码器？* → TD3 双 Q 网络共享特征编码器会增强 $Q_1, Q_2$ 相关性，削弱 `min(Q1, Q2)` 抑制过估计的效果。
  6. *原版 RL-Token 的 Actor 是残差策略吗？* → 不是纯加法残差（`actor_residual_scale=0`），而是以 VLA 参考动作块为条件输入、输出全量动作块并施加 BC 正则 + 50% `reference_dropout`，从而兼顾跟踪先验与突破 VLA 错误模态的能力。
