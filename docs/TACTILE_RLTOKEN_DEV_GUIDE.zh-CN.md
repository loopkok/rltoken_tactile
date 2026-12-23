# SO-101 双指帕西尼触觉 × RL-Token (π0.5) 开发文档与实验指南

> **文档版本**：v1.4（2026-12-23，补充 Stage-2 三轮真机实录、4 层防早退 + 触觉物理门控 OFF 修复、`infer` 自动解锁与第三人称相机偏移定位工具）  
> **代码基线**：`RL-Token-Pi05-open` `v0.2.0`（含 `v0.1.0` 触觉集成、`v0.1.2` 实机重标定、`d57bc8b` 远程 `RLTP v1`、`0f40b44` 4 层防早退与触觉物理门控、`c81de9f` 部署自动解锁与复位同步、`0a3991b` 相机叠图回正工具）  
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
  - [3.6 完整文件改动清单](#36-完整文件改动清单)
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
  - [4.1 双机远程 Client-Server 推理与在线 RL 部署（已实现）](#41-双机远程-client-server-推理与在线-rl-部署已实现)
    - [4.1.1 拓扑与职责拆分](#411-拓扑与职责拆分)
    - [4.1.2 零 pickle 协议 RLTP v1 与容错机制](#412-零-pickle-协议-rltp-v1-与容错机制)
    - [4.1.3 实测网络延迟与本地 CPU 性能基准](#413-实测网络延迟与本地-cpu-性能基准)
    - [4.1.4 新增 CLI 参数与远程配置速查](#414-新增-cli-参数与远程配置速查)
    - [4.1.5 端到端启动步骤与故障排查](#415-端到端启动步骤与故障排查)
- [5. 后续实验规划与消融方案](#5-后续实验规划与消融方案)
  - [5.1 渐进式实验路线（6 周里程碑）](#51-渐进式实验路线6-周里程碑)
  - [5.2 核心消融实验矩阵](#52-核心消融实验矩阵)
  - [5.3 量化评估指标体系](#53-量化评估指标体系)
  - [5.4 实验日志记录模板与首轮真机评测实录](#54-实验日志记录模板与首轮真机评测实录)
    - [5.4.1 首轮真机评测详录：`run_01` — π0.5 LoRA SFT (030000，纯视觉无触觉)](#541-首轮真机评测详录run_01--π05-lora-sft-030000纯视觉无触觉)
    - [5.4.2 Stage-1 压缩编码器双版本训练实录：`vt_paper_v1` vs `paper_v1`](#542-stage-1-压缩编码器双版本训练实录vt_paper_v1-vs-paper_v1)
    - [5.4.3 关键阶段标注与三组分类器消融实录（Step 4a–4d）](#543-关键阶段标注与三组分类器消融实录step-4a4d)
    - [5.4.4 后续三阶段真机实验路线图、目录命名规范与实测记录表](#544-后续三阶段真机实验路线图目录命名规范与实测记录表)
    - [5.4.5 阶段一首轮真机在线 RL 实录：`stage2_v3_vt_fixed`（Run 1，50 回合）与根因复盘](#545-阶段一首轮真机在线-rl-实录stage2_v3_vt_fixedrun-150-回合与根因复盘)
    - [5.4.6 阶段一第二轮实录：`stage2_v3_vt_fixed_r2`（Run 2，50 回合洁净双指视触预训）](#546-阶段一第二轮实录stage2_v3_vt_fixed_r2run-250-回合洁净双指视触预训)
    - [5.4.7 阶段一在线闭环实录：`stage2_v3_vt_fixed_r2_online`（Run 2b，Ep 51–80）与早退 OFF 根因定位](#547-阶段一在线闭环实录stage2_v3_vt_fixed_r2_onlineep-5180与早退-off-根因定位)
    - [5.4.8 阶段一排障收尾：4 层防早退修复、`infer` 自动解锁与第三人称相机偏移定位](#548-阶段一排障收尾4-层防早退修复infer-自动解锁与第三人称相机偏移定位)
  - [5.5 常见异常与调参速查](#55-常见异常与调参速查)
- [6. 当前验证状态、已知边界与面试提炼](#6-当前验证状态已知边界与面试提炼)
  - [6.1 三端已完成验证（基线 `d57bc8b`）](#61-三端已完成验证基线-d57bc8b)
  - [6.2 后续改动回归测试命令](#62-后续改动回归测试命令)
  - [6.3 已知边界与可选增强脚本](#63-已知边界与可选增强脚本)
  - [6.4 简历与面试表达参考](#64-简历与面试表达参考)

---

## 0. 变更规模与核心结论

本次开发围绕 **“在不改动/不重训 3B 冻结 VLA（π0.5）的前提下，将双指 3D 阵列触觉低成本、高稳定地融入 RL-Token 全流程后训练”** 展开，共涉及 **21 个文件**：

- **修改已有文件**：15 个（`+1,289 / -151` 行）
- **新增文件**：6 个（共 `3,015` 行，含共享驱动、独立 3D Web/CV2 可视化、3 份标定/训练/部署 JSONC 配置、1 套双层单元测试）
- **默认行为**：`use_tactile=False`、`tactile_config_path=None`，原有纯视觉 `paper_v1` / `paper_full_output_v1` 权重键名与 18 字段 `replay_journal.pkl` 格式 **100% 保持一致**。
- **`v1.1` 增量（commit `d57bc8b`，远程 Client-Server 推理与在线 RL）**：新增 **6 个文件**（`2,026` 行）、修改 **2 个脚本**（`infer_rlt_stage2_pi05.py`、`train_rlt_stage2_pi05.py`，`+471 / -201` 行），**零改动 `lerobot/`**。将冻结 `π0.5`（+ 可选 Stage-1 `RLTokenEncoder`）托管到远端 RTX 3090 主机（经加密 `ssh -L` 隧道），本地 CPU 机器人主机保持 30 Hz 伺服、100 Hz 触觉采集、本地毫秒级硬安全护盾（`peak_fz >= 215`）、Leader HIL 接管、`640×480` 录制与轻量 Actor/Critic（异步 TD3 `bs=128`），实测双目 `224×224` JPEG95 往返 **`p50 = 30.5 ms`**。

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
7. **Ubuntu 机器人主机适配与实机重标定（`v0.1.1` / `v0.1.2`，`7271206`）**：修复腕部相机 `YUYV` 30 fps 采集、新增遥操/录数启动脚本与断点续录保护（`58b8927`）；基于 3 段真实 SO-101 遥操插管录制（`15s + 60s + 30s`）重标定归一化与安全阈值（`fxy=20 / fz=160 / imbalance_baseline=42 / scale=25 / overload=185 / max_peak_fz=215`）。
8. **80 回合带触觉数据集采集**：完成 `local/so101_test_tube_tactile_80ep`（`80` eps / `28,334` frames / `30 fps` / `492 MB`），验证 `observation.tactile` 维度与 `dataset_to_policy_features` 零泄漏。
9. **GPU 训练机部署与双卡 DDP+LoRA 30k SFT**：在 `180.163.75.205`（4× RTX 3090 24 GB）搭建 `rlt` 环境（`torch 2.10.0+cu128`、`transformers 5.5.4`、`peft 0.22.0`），将本地 12G JAX `pi05_base` 转为标准 PyTorch 权重并导出完整 PaliGemma tokenizer（`vocab_size=257152`）；完成全量/FSDP2/Expert/LoRA 显存压测，编写并验证 LoRA 合并脚本（`merge_pi05_lora.py`），在 GPU 1/2 上启动 30,000 步双卡 DDP+LoRA 微调。
10. **远程 Client-Server 推理与 Stage-2 在线 RL 接入（`d57bc8b`）**：实测 `192.168.50.3 → 180.163.75.205:6024` 隧道延迟（`28 KB → 5.3 KB` `p50=30.5 ms`）与本地 CPU TD3 吞吐（`13.2 updates/s`），实现零 `pickle` `RLTP` v1 服务端/客户端，统一接入 `infer_rlt_stage2_pi05.py`（支持 `vla_only`）与 `train_rlt_stage2_pi05.py`，三端同步并通过全量 **53/53** pytest 与端到端 `--dry_run` 预检。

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

> **`v0.1.2` 真机遥操重标定更新（commit `7271206`，当前代码与配置默认值）**：上表为 `v0.1.0` 桌面初测值；后续在 SO-101 上完成 3 段真实试管插架遥操录制（`15s + 60s + 30s`，`526+` 紧握帧，稳态抓取峰值左指 `p50=148 / p95=152 / max=163`、右指 `p50=130 / p95=140 / max=145`，`|Fx, Fy|` `max=15`，偏载稳态搬运 `30~39.5`、顺滑插入 `45.4`、碰沿/卡滞 `53.8~84.4`）后，[tactile_paxini_so101.json](file:///Users/a1234/RL-Token-Pi05-open/configs/tactile_paxini_so101.json) 与 Stage-1/2 默认参数已统一更新为：
> - `taxel_fxy_scale = 20.0`、`taxel_fz_scale = 160.0`（`clip_value = 3.0`，`uint8` 上限 `255 → 1.59` 无截断损失）
> - `imbalance_baseline = 42.0`、`imbalance_scale = 25.0`（稳态搬运保持 $\beta = 10.0$，卡滞 `65.8 → 5.7`、`84.4 → 4.3`）
> - `overload_peak_fz = 185.0`（软惩罚起始）、**`max_peak_fz = 215.0`**（硬安全护盾，高出正常最大值 `163` 约 `+52`，低于 `uint8` 饱和上限 `255` 留出 `40` 余量）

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

### 3.6 完整文件改动清单

#### A. 触觉全链路基础集成（`v0.1.0`，21 个文件）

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

#### B. 远程 Client-Server 推理与在线 RL 增量（`v1.1` commit `d57bc8b`，8 个文件，零改动 `lerobot/`）

**新增（6 个，共 `2,026` 行）**
1. [scripts/rlt_remote_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/rlt_remote_pi05.py)（835 行）— 零 `pickle` `RLTP` v1 二进制帧协议、与 `resize_with_pad_torch` 对齐的客户端缩放与 RGB↔BGR 安全编解码、线程安全 `RemotePI05Client`（断线自动重连、延迟统计）与串行化 `_gpu_lock` `RemotePI05Server`
2. [scripts/rlt_remote_server.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/rlt_remote_server.py)（484 行）— GPU 端推理服务 CLI，支持 `vla_only`（仅 π0.5）与完整 `rlt`（π0.5 + Stage-1 `paper_v1`/`vt_paper_v1`）、`--tokenizer_path` 覆盖、`--warmup` 与客户端 `--probe` 延迟压测
3. [configs/infer_pi05_tactile_remote.json](file:///Users/a1234/RL-Token-Pi05-open/configs/infer_pi05_tactile_remote.json)（135 行）— `192.168.50.3` 远程部署/评估 JSONC 配置（83 键，含 `v0.1.2` 标定参数、`device: "cpu"`、`stats_path: ""` 自动继承、`dry_run: true`）
4. [configs/stage2_pi05_tactile_remote.json](file:///Users/a1234/RL-Token-Pi05-open/configs/stage2_pi05_tactile_remote.json)（122 行）— `192.168.50.3` 远程 Stage-2 在线 RL JSONC 配置（74 键，异步 TD3 `batch_size: 128` 适配 8 核 CPU、`dry_run: true`）
5. [so101_tools/run_remote_tunnel.sh](file:///Users/a1234/RL-Token-Pi05-open/so101_tools/run_remote_tunnel.sh)（30 行）— 机器人端一键 `ssh -N -L 127.0.0.1:18090:127.0.0.1:18090` 加密隧道启动脚本（`Compression=no`，无硬编码密码）
6. [tests/test_remote_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/tests/test_remote_pi05.py)（420 行）— 9 条协议/编解码/`resize_with_pad_torch` 对齐/多线程回环/断线重连/超时/`--probe`/端到端 `--dry_run` 集成测试

**修改（2 个，`+471 / -201` 行）**
1. [scripts/infer_rlt_stage2_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/infer_rlt_stage2_pi05.py) — 接入 `--remote_pi05_url` 系列参数；远程模式跳过本地 `PI05Policy`/`RLTokenEncoder`/`AutoTokenizer` 加载并自动继承 `hello["stats"]`；允许 `--vla_only` 不传 `--resume_from` 与 `--rlt_checkpoint`；`vla_only` 复用缓存 chunk 时免 RPC；新增 `RemotePI05Error` 本地 `HOLD` 看门狗
2. [scripts/train_rlt_stage2_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/train_rlt_stage2_pi05.py) — 接入同一套 `--remote_*` 参数与 `hello()` 元数据/provenance 自动继承；拒绝连接 `vla_only` 服务端防误跑；自主推理边界新增单点 `RemotePI05Error` 本地 `HOLD` 看门狗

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

`dataset_to_policy_features` 会自动跳过 `observation.tactile*`，微调命令与原版完全一致。在 **2× RTX 3090 (24 GB)** 实测中，各并行方案显存占用对比如下：

| 方案 | 可训练参数 | 显存 / 卡 | 结论 |
| :--- | :--- | :---: | :--- |
| `ddp_full_bf16` | 全量 4.14B | `23,171 MiB` | 反向 OOM |
| `fsdp2_full_bf16` / `offload` | 全量 4.14B | `24,131 MiB` / `16.9–20.6 GiB` | 预分片 OOM / `DTensor` `native_layer_norm` 不兼容 |
| `ddp_expert_bf16` (`train_expert_only=true`) | 693M | `14.91 GiB` | 通过（`0.64 s/step`，权重 `11 GB`） |
| **双卡 DDP + LoRA（推荐，`r=16, α=32`）** | **28.76M**（VLM `language_model` + `gemma_expert` + `multi_modal_projector` + 全量 `action/time_mlp` 投影，冻结 `vision_tower`） | **`11.14 GiB`**（`bs=4/gpu`） | **通过（`1.47 s/step`，`5.44 samples/s`，adapter `110 MB`）** |

实际在 `180.163.75.205`（GPU 1, 2）执行的 80-ep 30,000 步微调命令（有效 batch size = `4 × 2 × grad_accum 2 = 16`）：

```bash
CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29518 \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/so101_test_tube_tactile_80ep \
  --dataset.root=/home/loopkok/.cache/huggingface/lerobot/local/so101_test_tube_tactile_80ep \
  --dataset.video_backend=pyav \
  --policy.type=pi05 \
  --policy.pretrained_path=/work/loopkok/models/pi05_base \
  --policy.text_tokenizer_name=/work/loopkok/models/paligemma_tokenizer \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --policy.freeze_vision_encoder=true --policy.train_expert_only=false \
  --policy.device=cuda --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=1000 --policy.scheduler_decay_steps=30000 \
  --policy.scheduler_decay_lr=1e-5 \
  --accelerator.gradient_accumulation.steps=2 \
  --peft.method_type=LORA --peft.r=16 --peft.lora_alpha=32 \
  --peft.target_modules='(.*\.(language_model|gemma_expert)\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|model\.paligemma_with_expert\.paligemma\.model\.multi_modal_projector\.linear)' \
  --peft.full_training_modules='["action_in_proj","action_out_proj","time_mlp_in","time_mlp_out"]' \
  --output_dir=/work/loopkok/outputs/pi05_test_tube_80ep_lora_bs16_30k \
  --job_name=pi05_test_tube_80ep_lora_bs16_30k \
  --batch_size=4 --num_workers=6 --steps=30000 --log_freq=20 \
  --save_checkpoint=true --save_freq=2000 \
  --policy.push_to_hub=false --wandb.enable=false
```

> **两个重要坑点提醒**：
> 1. **LeRobot 0.6.2 `--steps` 计数口径**：`lerobot_train.py` 的 `--steps` 与 `lr_scheduler.step()` 按 **micro-batch 循环步**（`batch_size × dp_world_size = 8`）计数，而非 `gradient_accumulation` 后的 optimizer update 次数；因此 `--steps=30000` 在 `80 ep / 28,334 frames` 上约合 `8.47 epochs`（~12 小时）。
> 2. **LoRA 合并与 Tokenizer 路径**：LoRA checkpoint 仅保存 `adapter_model.safetensors`，进入 Step 4（预计算缓存）或 4.1（远程推理服务）前，先用 GPU 主机上已验证的 `/work/loopkok/scripts/merge_pi05_lora.py` 合并为独立 `pretrained_model`（`~8.8 GiB`，已验证 `strict=True` 重载与 `loss` 对齐 `Δ=1.20e-3`）。此外在 `transformers 5.5.4` 下不可直接传裸 `.model` 给 `GemmaTokenizer`（会退化为 `vocab_size=5` 桩），必须指向完整导出的 HF 目录 `/work/loopkok/models/paligemma_tokenizer`（`vocab_size=257152`）。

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
  --tactile_fxy_scale 20.0 \
  --tactile_fz_scale 160.0
```

> 注：以上 `20.0 / 160.0` 与 `train_rlt_stage1_pi05.py` 及 `configs/tactile_paxini_so101.json` 的 `v0.1.2` 实机标定默认值一致（旧版 `v0.1.0` 示例曾写作 `40.0 / 80.0`）。建议先加 `--dry_run` 确认前向/反向 finite 且无 NaN 后再正式训练。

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

### 4.1 双机远程 Client-Server 推理与在线 RL 部署（已实现）

针对“**机器人控制机无独显（CPU 机 `192.168.50.3`，8 核 / 11 GiB RAM），大显存 GPU 位于公网服务器（`180.163.75.205:6024`，RTX 3090 24 GB）**”的实际部署场景，仓库已在 commit `d57bc8b` 中完成生产级远程 Client-Server 拆分，**同时覆盖纯 SFT 评估（`vla_only`）、Stage-2 在线 RL 训练与 Stage-2 真机部署推理**。

#### 4.1.1 拓扑与职责拆分

在 `infer_rlt_stage2_pi05.py` 与 `train_rlt_stage2_pi05.py` 的唯一骨干入口 `run_pi05_inference(...) -> (raw_actions_full, z_rl)` 处切分，保留全部成熟的 HIL 接管、回合复位、安全护盾与回放日志状态机在机器人本地：

```text
┌───────────────────────────────────────────────────────────┐
│  SO-101 机器人主机 (192.168.50.3, CPU only, 8c / 11 GiB)  │
│  • 30 Hz SO-101 Follower 伺服 + Leader HIL 人类介入       │
│  • 100 Hz 双指 Paxini MC-M2020-Elite 触觉采集             │
│  • 本地硬安全护盾 (peak_fz >= 215, < 1 ms, 不依赖网络)    │
│  • 全分辨率 640×480 Rollout 录制 + Replay Journal         │
│  • 轻量 Actor / Twin Critic / Critical Classifier MLP     │
│    (Stage-2 异步 TD3, batch_size=128, ~13.2 updates/s)    │
│  • RemotePI05Client: 224×224 resize_with_pad + JPEG Q=95  │
└────────────────────────────┬──────────────────────────────┘
                             │  2×224×224 JPG95 (~29 KB) + state 24 B (+ tactile 216 B)
                             ▼  SSH -L 127.0.0.1:18090 → 127.0.0.1:18090 (Compression=no)
                             ▲  raw_actions (fp32) + z_rl (fp16) (~5.3 KB)
┌────────────────────────────┴──────────────────────────────┐
│  GPU 服务器 (180.163.75.205:6024, RTX 3090 24 GB)         │
│  • rlt_remote_server.py (仅监听 127.0.0.1:18090, 禁裸露)  │
│  • 冻结 π0.5 (bfloat16, 10-step flow-matching diffusion)  │
│  • 可选冻结 Stage-1 RLTokenEncoder (paper_v1/vt_paper_v1) │
│  • 串行 _gpu_lock 保护多连接并发与后台 replay materializer│
└───────────────────────────────────────────────────────────┘
```

#### 4.1.2 零 `pickle` 协议 `RLTP` v1 与容错机制

实现位于 [scripts/rlt_remote_pi05.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/rlt_remote_pi05.py) 与 [scripts/rlt_remote_server.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/rlt_remote_server.py)：

- **线缆帧格式（零 `pickle`）**：`b"RLTP"`（4 B 魔数）+ `uint32 BE` header 长度（上限 `1 MiB`）+ UTF-8 JSON header（含 `"v": 1` 与 `"blobs": [{"name", "len"}, ...]`）+ 顺序拼接的原始二进制 blobs（总上限 `64 MiB`）；socket 自动启用 `TCP_NODELAY` 与 `SO_KEEPALIVE`。
- **3 种 RPC 操作**：
  - `ping`：轻量心跳与链路 RTT 测量。
  - `hello`：启动握手，返回服务端 `mode`（`"vla_only"` 或 `"rlt"`）、`pi05_path`、`rlt_checkpoint`、`tokenizer_name`、`checkpoint_image_features`、`image_resolution`、`chunk_size`、`rlt_architecture`、`is_vt_stage1`、`stage1_config`、`stage1_provenance`、`runtime_compatibility_digest` 与完整 `stats` / `stats_source`。客户端在 `stats_path` 为空时自动继承远端 `stats` 与 `stats_source`，保证跨机（`robot` vs `loopkok` 路径不同）分位数归一化与 provenance 摘要 **100% 一致**。
  - `infer`：上传客户端缩放编码后的双目图（`img:<feature>`）、6D `state`、`task`、可选 54D `tactile`、RTC 字段（`prev_chunk_left_over` / `inference_delay` / `rtc_execution_horizon`）及可选 `raw_actions_for_embedding`；返回 `raw_actions [1, T, D] float32` 与 `z_rl [1, z_dim]`（默认 `fp16` 传输以减半下行载荷）。
- **两项带宽/算力优化**：
  - `resize_with_pad_np` 在本地按 LeRobot `resize_with_pad_torch` 同款居中黑边逻辑将 `640×480 → 224×224` 后做 RGB↔BGR 安全的 JPEG Q=95 编码（与 PyTorch 版本像素均差 **`0.271` uint8**）；本地录制仍保留原始 `640×480` 帧。
  - 传入 `raw_actions_for_embedding`（如 HIL 快照物化或复用剩余 chunk）时，远端直接跳过 10 步扩散，仅做 1 次前缀特征提取 + Stage-1 编码；而在 `vla_only` 模式下客户端直接本地复用缓存 chunk，**完全不发 RPC**（50 步 chunk 每 `1.67 s` 仅请求 1 次）。
- **安全与容错**：
  - **模式防呆**：`train_rlt_stage2_pi05.py`（未加 `--vla_only`）连接 `mode="vla_only"` 服务端会立即报错退出；`infer_rlt_stage2_pi05.py` 允许 `--vla_only` 且不要求 `--resume_from` / `--rlt_checkpoint`。
  - **断线重连 + 本地 `HOLD` 看门狗**：持久 TCP 连接断连时自动重连 1 次；单次 RPC 超时或失败抛出 `RemotePI05Error`（`RemotePI05TimeoutError`），主控制循环立即调用 `send_validated_action(state_tensor, "HOLD")` 锁住当前机械臂位姿，连续失败达到 `--remote_max_consecutive_errors`（默认 `3`）后安全停机；任意一次成功即清零计数。

#### 4.1.3 实测网络延迟与本地 CPU 性能基准

实测链路：`robot@192.168.50.3` → `loopkok@180.163.75.205:6024`（经 `ssh -L` 隧道，真实 80-ep 双目样本）：

| 测项 | 载荷大小 | 实测结果 | 说明 |
| :--- | :--- | :--- | :--- |
| ICMP `ping` | — | `15.5–19.5 ms`（均值 **`16.8 ms`**，`0%` 丢包） | 公网基础 RTT |
| TCP 建连 RTT | — | **`15.2 ms`** | 目标端口 `6024` |
| `ssh -L` 回环 RTT（极小包） | `64 B → 5.3 KB` | `p50 = 20.0 ms`，均值 `20.8 ms`，最大 `27.6 ms` | 隧道协议基线 |
| **`ssh -L` 回环 RTT（采用方案）** | **`28 KB`（2× 224×224 JPG95）→ `5.3 KB`** | **`p50 = 30.5 ms`**，均值 `31.1 ms`，最小 `27.3 ms`，**最大 `35.9 ms`** | `top 18,092 B + wrist 11,570 B` |
| `ssh -L` 回环 RTT（未缩放对比） | `75.4 KB`（2× 640×480 JPG90）→ `5.3 KB` | 均值 `98.9 ms`，**最大 `334.7 ms`** | 尾延迟是 224×224 方案的 **9.3×** |
| `192.168.50.3` 图像预处理+编码 | 2× `640×480 → 224×224` JPG95 | **`1.12 ms`** | OpenCV CPU |
| `192.168.50.3` Actor 前向 | `bs=1, z=2048, tac=54` | **`1.34 ms`** | PyTorch `2.11.0+cpu` |
| `192.168.50.3` TD3 更新 | `critic+actor, bs=128, z=2048` | **`75.93 ms/update`**（**`~13.2 updates/s`**） | 异步 learner 线程 |

#### 4.1.4 新增 CLI 参数与远程配置速查

**客户端（`infer_rlt_stage2_pi05.py` 与 `train_rlt_stage2_pi05.py` 通用）**：
- `--remote_pi05_url`（默认 `""`）：远端服务地址，如 `tcp://127.0.0.1:18090`；设置后 `--pi05_path` 与 `--rlt_checkpoint` 变为可选，且 CPU 机上 `--device cuda` 会自动回退为 `cpu`。
- `--remote_timeout_s`（默认 `5.0`）：单次 RPC socket 超时（秒）。
- `--remote_jpeg_quality`（默认 `95`）：`1–100` 为 JPEG 压缩质量，`0` 为无损原始 RGB 字节。
- `--remote_max_consecutive_errors`（默认 `3`）：连续远程失败（每次均先 `HOLD`）触发安全退出的阈值。

**服务端（`scripts/rlt_remote_server.py`）**：
- 服务参数：`--host`（默认 `127.0.0.1`）、`--port`（默认 `18090`）、`--pi05_path`（合并后独立模型目录）、`--rlt_checkpoint`（可选，省略即 `vla_only`）、`--tokenizer_path`、`--stats_path`、`--device`（支持 `cuda` / `cuda:N` / `cpu`）、`--dtype`（`bfloat16`/`float32`）、`--num_inference_steps`（`0` 沿用配置默认 `10`）、`--rtc_enabled` / `--rtc_execution_horizon`、`--warmup`。
- 探测参数：`--probe tcp://127.0.0.1:18090`、`--probe_iters`（默认 `3`）、`--probe_jpeg_quality`（默认 `95`）、`--probe_timeout_s`（默认 `15.0`）。

**预置远程 JSONC 配置**：
- 部署/评估：[configs/infer_pi05_tactile_remote.json](file:///Users/a1234/RL-Token-Pi05-open/configs/infer_pi05_tactile_remote.json)（`replan_every_window: false` 平滑 50 步整块执行，`stats_path: ""`，`dry_run: true`）。
- Stage-2 在线 RL：[configs/stage2_pi05_tactile_remote.json](file:///Users/a1234/RL-Token-Pi05-open/configs/stage2_pi05_tactile_remote.json)（`replan_every_window: true`，`batch_size: 128`，`v0.1.2` 自适应 BC 与安全护盾阈值，`stats_path: ""`，`dry_run: true`）。

#### 4.1.5 端到端启动步骤与故障排查

1. **GPU 主机（`180.163.75.205`）合并 LoRA 并启动推理服务**：
   ```bash
   conda activate rlt
   cd ~/rltoken_tactile
   # 若为 LoRA checkpoint，先运行 /work/loopkok/scripts/merge_pi05_lora.py 合并到独立 pretrained_model 目录

   # 模式 A：纯 SFT 评估（vla_only，无需 Stage-1 / Stage-2）
   CUDA_VISIBLE_DEVICES=1 python scripts/rlt_remote_server.py \
     --pi05_path /work/loopkok/outputs/pi05_merged_030000/pretrained_model \
     --tokenizer_path /work/loopkok/models/paligemma_tokenizer \
     --port 18090 --warmup

   # 模式 B：训完 Stage-1 后（完整 RL-Token，供 Stage-2 在线 RL 与部署共用）
   CUDA_VISIBLE_DEVICES=1 python scripts/rlt_remote_server.py \
     --pi05_path /work/loopkok/outputs/pi05_merged_030000/pretrained_model \
     --rlt_checkpoint /work/loopkok/outputs/rlt_stage1_vt/best_checkpoint.pt \
     --tokenizer_path /work/loopkok/models/paligemma_tokenizer \
     --port 18090 --warmup
   ```

2. **机器人主机（`192.168.50.3`）开启加密 SSH 隧道并做端到端探测**：
   ```bash
   cd /home/robot/loopkok/RL-Token-Pi05-open
   # 交互输入密码后按 Ctrl+b d 切到后台常驻（可通过环境变量覆盖 GPU_HOST/GPU_PORT/GPU_USER/LOCAL_PORT）
   tmux new -As rlt_tunnel "bash so101_tools/run_remote_tunnel.sh"

   conda activate rlt
   python scripts/rlt_remote_server.py --probe tcp://127.0.0.1:18090
   ```
   确认输出 `Ping RTT (ms)`、`Server hello metadata`（`mode`、`checkpoint_image_features`、`image_resolution=[224,224]`）及 `Warm median: rtt=...ms gpu=...ms net=...ms` 正常。

3. **机器人主机先以默认 `"dry_run": true` 预检，通过后改为 `false` 上真机**：
   ```bash
   # (1) 纯 SFT 真机评估（对应 GPU 模式 A）
   python scripts/infer_rlt_stage2_pi05.py \
     --config configs/infer_pi05_tactile_remote.json --vla_only

   # (2) Stage-2 在线 RL 训练（对应 GPU 模式 B）
   python scripts/train_rlt_stage2_pi05.py \
     --config configs/stage2_pi05_tactile_remote.json

   # (3) Stage-2 部署推理（对应 GPU 模式 B）
   python scripts/infer_rlt_stage2_pi05.py \
     --config configs/infer_pi05_tactile_remote.json \
     --resume_from outputs/rlt_stage2_tactile_remote/final_checkpoint.pt
   ```

**远程模式常见问题速查**：

| 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| `train_rlt_stage2_pi05.py` 启动报错 `mode='vla_only'` | GPU 端未加载 `--rlt_checkpoint` | 重启 `rlt_remote_server.py` 并传入 Stage-1 `best_checkpoint.pt` |
| 日志打印 `[REMOTE-WATCHDOG k/3] ... -> holding follower pose` | 公网抖动、GPU 推理超时或 SSH 隧道断开 | 机械臂已自动 `HOLD`；检查 `tmux attach -t rlt_tunnel` 与 GPU 端日志，必要时调大 `--remote_timeout_s` |
| `provenance` / `stats_source` 不匹配 | 本地配置手动填了与训练机不同的 `stats_path` | 保持远程配置 `"stats_path": ""` 以自动继承服务端 `hello` 的 `stats` 与 `stats_source` |
| 报错 `Incomplete standalone PI0.5 checkpoint` | 直接传了 LoRA adapter 目录而非合并后的完整权重 | 先运行 `merge_pi05_lora.py` 生成含 `model.safetensors` 的独立目录 |
| SSH 连续高频建连偶发 `Connection closed by ... port 6024` | 公网 NAT/防爆破限频 | 使用单条持久 `ssh -L` 隧道（`run_remote_tunnel.sh`）常驻，避免频繁重连；触发限频后静候 ~25 s |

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

### 5.4 实验日志记录模板与首轮真机评测实录

| Run ID | 方案 | 训练回合数 | 总 Updates | 标准 SR | 偏移±5mm SR | 遮挡 SR | 平均 Peak Fz | Shield 步数 | HIL 占比 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **run_01** | **SFT (π0.5 LoRA, 无触觉)** | 0 | 0 | **13/16 (81.25%)** | 待测 | 待测 | **185.2** (max 202.0) | **0** | — | 基底 `030000`（8.47 ep），失败集中在前 5 次，未入孔时能视觉微调重插 |
| run_02 | V0 (Pure Vis) | 60 | | /20 | /20 | /20 | | | | |
| run_03 | V1a (Concat) | 60 | | /20 | /20 | /20 | | | | |
| run_04 | V1b (FiLM) | 60 | | /20 | /20 | /20 | | | | |
| run_05 | V2 (+AdapBC) | 60 | | /20 | /20 | /20 | | | | |
| run_06 | V3 (Full VT) | 60 | | /20 | /20 | /20 | | | | |

#### 5.4.1 首轮真机评测详录：`run_01` — π0.5 LoRA SFT (`030000`，纯视觉无触觉)

- **评测日期与任务**：`2026-12-09`，SO-101 黑色试管抓取并插入白色试管架孔位（`"Pick up the black test tube and insert it into the hole in the white rack"`）。
- **测试结论**：实机连续测试 **16 次，成功 13 次（成功率 `81.25%`）**。
  - **失败分布**：主要失败集中在前 5 次内（初期位置/场景磨合阶段），后 11 次表现高度稳定。
  - **闭环行为特征**：在插孔阶段出现首次未直接入孔的情况时，模型不会死卡不动，而是会基于视觉反馈主动微调姿态并重新对准再次插入。

**1. 模型与训练参数清单**

| 类别 | 参数项 | 实测配置 / 数值 |
| :--- | :--- | :--- |
| **基底与微调方式** | 预训练基底 / 微调方法 | `pi05_base`（JAX→PyTorch）+ **PEFT LoRA**（`r=16, lora_alpha=32`，可训练 `28.76M` 参数） |
| **可训练模块** | LoRA 目标层 / 全量训练层 / 冻结层 | VLM `language_model` + `gemma_expert` `q/k/v/o/gate/up/down_proj` + `multi_modal_projector.linear`；全量 `action_{in,out}_proj` + `time_mlp_{in,out}`；**冻结 `vision_tower`** |
| **输入模态** | 策略输入 / 触觉状态 | **纯视觉（`top` + `wrist` 224×224）+ 6D `observation.state`，未向策略输入触觉** |
| **训练集** | 数据集与规模 | `local/so101_test_tube_tactile_80ep`（80 eps / 28,334 frames / 30 fps，`top` MJPG + `wrist` YUYV `640×480`） |
| **并行与批量** | 硬件 / 精度 / 有效 Batch Size | 2× RTX 3090 (24 GB) DDP，`bfloat16` + `gradient_checkpointing=true`；`bs=4/gpu × 2 GPU × grad_accum=2`（**有效 `bs=16`**） |
| **步数与学习率** | 总步数 / Epoch / LR 调度 | `30,000` micro-batch steps（`240K` samples，**`8.47 epochs`**，耗时 `12:32:15`，`1.50 s/step`，显存 `10.43 GB/卡`）；`lr=1e-4` → 余弦衰减至 `1e-5`（`warmup=1000, decay=30000`） |
| **收敛与合并验收** | 终期 Loss / 合并权重 / 离线误差 | `030000` 窗口均值 `loss = 0.0084 ± 0.0022`（末步 `0.006`，`grad_norm=0.112`，0 NaN）；合并至 `/work/loopkok/outputs/pi05_merged_030000/pretrained_model`（`8.8 GiB`），`strict=True` 全键通过，vs PEFT `Δloss=5.0e-5`；数据集第 100 帧 `step0 MAE = 0.414°`，50 步 chunk `MAE = 1.167°`（另合并 `018000` 留作对照：`step0 MAE = 1.637°` / 50 步 `MAE = 2.139°`） |

**2. 真机推理部署与被动触觉遥测**

- **推理部署配置**：GPU 端 `180.163.75.205` GPU 1 运行 `rlt_remote_server.py`（`mode=vla_only`，`dtype=bfloat16`，`10` 步流匹配去噪，峰值显存 **`8.83 GiB / 24 GiB`**）；机器人端 `192.168.50.3` 经 `ssh -L 127.0.0.1:18090` 隧道运行 `infer_rlt_stage2_pi05.py --config configs/infer_pi05_tactile_remote.json --vla_only`（`replan_every_window=false`，每 50 步整 chunk 执行，目标控制帧率 `30 Hz`，`steps_per_episode=1500`，日志目录 `outputs/eval_sft_030000_r1/train.log`）。
- **被动触觉安全监测**（双指 Paxini 仅后台 100 Hz 采集与本地硬护盾兜底，不输入策略）：
  - 启动自动清零：`left` 62 帧 / `right` 61 帧，`max_offset=0.00`，`max_std=0.000`。
  - 完整记录的前 4 个回合单回合峰值法向力 `peakFz`：**`202.0 / 162.0 / 190.0 / 187.0`**（均值 **`185.2`**，中位 **`188.5`**，最大 **`202.0`**）；本地硬安全护盾（`215.0`）触发 **`0` 次**（零误触发）。
  - **关键观察**：4 回合中有 3 回合的 `peakFz` 已触及或超过 `v0.1.2` 软过载阈值 `185.0`（最高 `202.0`），说明纯视觉 SFT 虽能靠视觉重调完成插入，但接触力偏大；这为后续加入触觉 RL-Token 验证“降接触力 + 提偏位/遮挡鲁棒性”建立了清晰的量化基线。

**3. 本次真机评估实测远程通信与推理延迟参数**

链路：`robot@192.168.50.3`（8 核 CPU）↔ 加密 `ssh -L` 隧道（`Compression=no`）↔ `loopkok@180.163.75.205:6024`（RTX 3090 GPU 1，`127.0.0.1:18090`）。

本次评估共稳定执行 **`150` 次远端 `π0.5` chunk RPC**（`#1 ~ #150`，`skip_diff=False`），**`0` 次超时、`0` 次断线、`0` 次看门狗触发**。下表为 `outputs/eval_sft_030000_r1/train.log` 中 7 个等间隔采样点（`#1, #25, #50, #75, #100, #125, #150`）的实测统计，并与离线/夜间无干扰基准对照：

| 通信 / 推理指标 | 最小值 | 中位 (p50) | 均值 | P95 | 最大值 | 备注 / 对比基线 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **端到端总 RTT（`rtt_ms`）** | `356.2 ms` | **`614.3 ms`** | `631.7 ms` | `1149.0 ms` | `1352.0 ms` | 平稳期 `356–402 ms`；白天公网偶发抖动 |
| **远端 GPU 推理（`gpu_ms`）** | `289.4 ms` | **`295.9 ms`** | `299.2 ms` | `317.1 ms` | `322.5 ms` | RTX 3090 `bf16` 10 步去噪极稳（离线中位 `290.6 ms`） |
| **公网隧道网络耗时（`net_ms`）** | `60.3 ms` | **`324.9 ms`** | `332.4 ms` | `849.9 ms` | `1055.2 ms` | 夜间空载基准 `p50=30.5 ms / max=35.9 ms`；白天公网波动显著但远低于 `5.0 s` 超时 |
| **本地图像缩放+JPEG 编码（`enc_ms`）** | `2.2 ms` | **`2.3 ms`** | `2.5 ms` | `3.1 ms` | `3.3 ms` | `192.168.50.3` CPU，2× `640×480→224×224` Q=95 |
| **上行载荷（`tx_KB`）** | `27.0 KB` | **`32.3 KB`** | `31.9 KB` | `34.3 KB` | `34.5 KB` | 实拍双目 JPEG95 + 6D state |
| **下行载荷（`rx_KB`）** | `5.4 KB` | **`5.4 KB`** | `5.4 KB` | `5.4 KB` | `5.4 KB` | `raw_actions (1,50,6) fp32` + `z_rl (1,2048) fp16` |
| **有效执行吞吐** | — | — | `4.1–4.5 s / 100 帧` | — | — | 每 100 帧含 2 次远端推理，折合有效控制率 **`~22–24 Hz`** |

**4. 本次实测暴露的两项交互体验优化点（后续测试直接规避）**
- **回合时长与静默控制台**：配置默认 `steps_per_episode=1500`（约 `63 s`）远长于实际单次插孔耗时（`11–15 s`），且终端默认屏蔽 `[INFO]` 步数日志；后续测试建议传 `--steps_per_episode 500`（约 `18–20 s`），插完后直接按 **`f`** 立即结束本回合，另开终端 `tail -f outputs/.../train.log` 实时观测进度。
- **回合间复位等待 15 秒**：脚本启动时捕获 Leader 主臂姿态作为复位目标，本次启动时 Leader 处于折叠限位（`wrist_flex=78.64°` 超出训练 99 分位 `65.97°`），导致 Follower 复位误差恒定卡在 `12.6°–13.8° > 5.0°`，每次按 `y` 均强制跑满 2 轮 × `7.3 s` = `14.6 s`。后续启动前将 Leader 先摆至与 `ep00_start` 一致的工作初姿，并传 `--reset_steps 35 --reset_dt 0.04 --reset_tolerance_deg 10.0 --reset_max_passes 1`（复位降至 `1.4 s`），或使用 `--manual_positioning`。

#### 5.4.2 Stage-1 压缩编码器双版本训练实录：`vt_paper_v1` vs `paper_v1`

- **训练日期与冻结基底**：`2026-12-09`，统一锁定 `030000` 合并独立权重 `/work/loopkok/outputs/pi05_merged_030000/pretrained_model` 与 80-ep 带触觉数据集 `local/so101_test_tube_tactile_80ep`（28,334 帧）。
- **前置 Step 2 双卡分片预计算（`precompute_pi05_embeddings.py`）**：
  - 使用 GPU 1（`shard0`，偶回合 `14,238` 帧）与 GPU 2（`shard1`，奇回合 `14,096` 帧）并行，`--batch_size 24 --num_workers 6`，单卡显存 `13.5 GiB`，合并吞吐 **`~19.8 samples/s`**（单卡的 2.1×），总耗时约 **`25 分钟`**。
  - 产物位于 `/work/loopkok/outputs/pi05_cache_tactile_030000_s{0,1}`，合计 **`28,334` 帧**，`schema_version=2`，`image_only=true`，`seq_len=512`（每相机 `256` tokens），`vlm_hidden_dim=2048`，`has_tactile=true`，`tactile_dim=54`，共占 **`56 GiB` `prefix_out.mmap` + `13.9 MiB` `prefix_mask.mmap` + `3.0 MiB` `tactile.mmap`**，零 NaN/Inf。

**1. 两个并行 Stage-1 模型的训练参数与显存调优**

| 参数项 | 主线 V3：`vt_paper_v1`（GPU 1） | 对照 V0/V1：`paper_v1`（GPU 2） |
| :--- | :--- | :--- |
| **输出目录** | `/work/loopkok/outputs/rlt_stage1_vt_030000` | `/work/loopkok/outputs/rlt_stage1_vis_030000` |
| **网络结构与参数量** | 4L/8H Encoder (`201,540,928`) + 4L/8H Decoder (`206,174,006`)，合计 **`407.7M`**（含 `PaxiniTactileEncoder` 与触觉重建头） | 4L/8H Encoder (`201,439,232`) + 4L/8H Decoder (`205,631,488`)，合计 **`407.1M`** |
| **输入/输出压缩比** | `[512 视觉 token + 2 触觉 token + <rl>] → z_rl (1×2048)` | `[512 视觉 token + <rl>] → z_rl (1×2048)` |
| **触觉跨模态设置** | `--use_tactile`，`tactile_dim=54`，`tactile_embed_dim=64`，`tactile_recon_weight=0.5`，**`tactile_wrist_mask_prob=0.25`**，`fxy_scale=20.0 / fz_scale=160.0 / clip=3.0` | 关闭（纯视觉重建） |
| **批量与显存适配** | `batch_size=32` + `--use_amp` (`bfloat16`) + `PYTORCH_ALLOC_CONF=expandable_segments:True`（实测 24 GB 3090 上 `bs=64` 差 `90 MiB` OOM，`bs=32` 稳占 **`19.4 GiB`**，留足 `5.1 GiB` 余量） | 同左（`bs=32`，稳占 **`19.4 GiB`**） |
| **优化器与步数** | AdamW（`lr=1e-4`, `wd=1e-5`, `warmup=200`, cosine decay 至 `0`），**`30,000` 步（`33.88 epochs`）**，`save_every=2000`，`seed=42` | 同左（严格控制变量） |
| **实测吞吐与总耗时** | **`1.1 updates/s`**，GPU `100%`（`68°C`），总耗时 **`445.6 min`（`7h 26m`）** | **`1.1 updates/s`**，GPU `100%`（`76°C`），总耗时 **`446.4 min`（`7h 26m`）** |

**2. 全程 30,000 步收敛对比（500 步窗口均值，全 30,000 步 0 NaN / 0 Inf）**

| Step | Epoch | `vt_paper_v1` 窗口均 Loss | `paper_v1` 窗口均 Loss | 差值 (`VT − VIS`) |
| :---: | :---: | :---: | :---: | :---: |
| 100 | 0.11 | 0.8961 | 0.8911 | +0.0051 |
| 1,000 | 1.13 | 0.6459 | 0.6468 | -0.0010 |
| 2,000 | 2.26 | 0.5648 | 0.5635 | +0.0013 |
| 4,000 | 4.52 | 0.4762 | 0.4748 | +0.0014 |
| 8,000 | 9.04 | 0.3724 | 0.3691 | +0.0032 |
| 14,000 | 15.81 | 0.3084 | 0.3034 | +0.0050 |
| 22,000 | 24.85 | 0.2724 | 0.2679 | +0.0045 |
| 26,000 | 29.36 | 0.2653 | 0.2610 | +0.0043 |
| **30,000** | **33.88** | **`0.2641 ± 0.0109`** | **`0.2594 ± 0.0109`** | **`+0.0047` (+1.8%)** |

**3. 最终产物与核心结论**
- **主线 `vt_paper_v1`**：`best_checkpoint.pt` 落盘于 **step `26,000`**（checkpoint 记录 `best_loss = 0.2420`，全过程单步最低 `0.2172` @ step `26,917`，末 500 步均值 **`0.2641 ± 0.0109`**，单文件 `4.6 GiB`）。
- **对照 `paper_v1`**：`best_checkpoint.pt` 落盘于 **step `30,000`**（checkpoint 记录 `best_loss = 0.2559`，全过程单步最低 `0.2150` @ step `29,281`，末 500 步均值 **`0.2594 ± 0.0109`**，单文件 `4.6 GiB`）。
- **核心结论**：
  1. **单 Token 容量充裕、零性能退化**：尽管 `vt_paper_v1` 的总损失额外叠加了 **`0.5 × tactile_recon_MSE`**，并且每步训练都在输入端**随机屏蔽了 25% 的腕部相机视觉 token**，其全程与末期 500 步总损失均值仅比无遮挡、无辅助项的纯视觉 `paper_v1` 高 **`0.0047`（约 `1.8%`）**，说明单个 `2048D` `z_rl` 完全具备在不损失视觉压缩保真度的前提下同时承载双指 3D 触觉表征的容量，且触觉有效弥补了腕部遮挡带来的视觉信息缺失。
  2. **收敛充分**：两条曲线在 `22k → 30k` 步均已平缓收口（末 4k 步降幅仅 `0.0012`），`best_checkpoint.pt` 可直接冻结用于 Step 4 关键阶段分类器与 Step 5 Stage-2 在线 RL。
  3. **曲线图位置**：GPU 机 `/work/loopkok/outputs/stage1_030000_loss_compare.png`。

#### 5.4.3 关键阶段标注与三组分类器消融实录（Step 4a–4d）

- **Step 4a 人工标注质量审计（`outputs/critical_annotations.json`）**：
  - 覆盖 **`80 / 80` 回合（100%）**，严格每回合 1 个连续区间（`0` 漏标、`0` 多段、`0` 越界、`0` 离群点）；
  - 正帧占比 **`7,712 / 28,334`（`27.2%`）**；`start_frame` `min=130 / p50=163 / max=214`，`end_frame` `min=196 / p50=260 / max=387`，关键区间时长 **`1.9–6.2 s`**（中位 **`3.1 s` / `93` 帧**）；三端 SHA-256 `6d19baee...`。
- **Step 4b `z_rl` 提取与关键修复（commits `4316d47`、`2e64a8c`）**：
  - 修复 `train_critical_classifier.py` `sample_dataset_frames()` 本地目录加载、消除 `precompute_critical_zrl.py` 3× 重复视频解码，并**修复原版 `precompute_critical_zrl.py` 存储原始角度而 Stage-2 线上输入 `quantile_normalize` (`[-1, 1]`) 的量纲错位**；新增 `--precomputed_path` 复用 Stage-1 `fp16 mmap` 快速通道，在 GPU 1/2 并行抽出 `23,712` 帧（`7,712` 正 / `16,000` 负，`32.5%` 正例，`proprio ∈ [-1.000, 1.013]`）：`critical_zrl_vt_030000.npz`（`86M`，`345.8s`）与 `critical_zrl_vis_030000.npz`（`86M`，`324.5s`）。
- **Step 4c 三组分类器训练与留出 8 回合（`ep 0–7`）离线模拟在线评测**（`epochs=40, trials=3, tv_weight=0.05`；离线评测 `smooth=5, on=0.60, off=0.40, min_on=3`）：

| 方案 / 权重文件 | Schema / 输入 | 留出帧 `val_acc` | 模拟在线 Acc / F1 | Train IoU (n=72) | **Val IoU (n=8)** | Val ON / OFF lag (帧) | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V3 全视触觉** (`critical_clf_vt_030000.pt`, `2.4M`) | v2: `z_rl_vt + proprio + 54D tac` | `97.83%` | `0.988 / 0.981` | `0.959` | **`0.890`** | `-17.1* / +4.8` | `*ep 7` 在第 57–61 帧抓取受力瞬间出现 5 帧误触发；线上配 `start_delay_steps=90`（`3.0 s`）彻底屏蔽 |
| **VT-无直接触觉头** (`critical_clf_vt_notac_030000.pt`, `2.1M`) | v1: `z_rl_vt + proprio`（触觉经 Stage-1 融合进 `z_rl`） | `97.83%` | `0.988 / 0.981` | `0.958` | **`0.900`** | **`+2.8 / +4.5`** | **8 条未见回合 0 碎段、Val IoU 最高、OFF 滞后最小** |
| **V0 纯视觉基线** (`critical_clf_vis_030000.pt`, `2.1M`) | v1: `z_rl_vis + proprio` | `98.09%` | `0.988 / 0.982` | `0.961` | `0.885` | `-4.4 / +5.8` | `ep 2` 出现分裂段 `[(162,166),(171,239)]`，OFF 关断滞后最大（`+5.8` 帧） |

- **Step 4d 机器人机部署验收（`192.168.50.3`）**：
  - 3 份权重已 `scp` 同步至 `/home/robot/loopkok/RL-Token-Pi05-open/outputs/critical_clf_*_030000.pt`（SHA-256 三端逐字节一致）；
  - `CriticalPhaseDetector`（`vt` schema v2）本地 CPU 推理实测 **`0.379 ms/call`**；
  - `train_rlt_stage2_pi05.py --config configs/stage2_pi05_tactile_remote.json --auto_critical --critical_classifier outputs/critical_clf_vt_030000.pt --dry_run` 端到端预检通过。
  - **关键调参结论**：由于抓取试管瞬间的触觉阶跃可能触发早期 5 帧误报，而 80 条演示最早的关键阶段始于 `frame 130`（`4.33 s`），在 [`configs/stage2_pi05_tactile_remote.json`](../configs/stage2_pi05_tactile_remote.json) 中将 `auto_critical_start_delay_steps` 固化为 **`90`（`3.0 s`）**、`threshold_on/off` 设为 `0.60 / 0.40`，兼顾灵敏切入与零抓取误触发。

#### 5.4.4 后续三阶段真机实验路线图、目录命名规范与实测记录表

基于当前已完备的离线基座（`pi05_merged_030000` + 双版本 Stage-1 `vt_paper_v1`/`paper_v1` + 3 组关键阶段分类器），后续真机实验严格按**“阶段一（固定孔位闭环）→ 阶段二（三大压力工况消融）→ 阶段三（多位置/多孔位泛化升级）”**推进，每完成一阶段即直接回填下表实测数据。

**1. 物理实验纪律（开工前必做）**
- **基准线定位**：开工前在绿色桌面用美纹纸/记号笔固定标出白色试管架四角与黑色试管底座基准框，确保阶段一与阶段二所有“原位对比”完全可复原。
- **压力工况顺序**：阶段二必须按 **工况 A（白架微扰）→ 工况 B（腕部遮挡）→ 工况 C（孔口内壁贴电工胶带缩紧公差）** 顺序执行，避免胶带提前改变原始孔壁摩擦与间隙。
- **回合间归零与复位保障**：`train_rlt_stage2_pi05.py` 仅在 `reset_ok=True` 时自动执行回合间空载 `tare_tactile()`；启动前需将 Leader/Follower 置于可达初姿，并传 `--reset_steps 45 --reset_dt 0.04 --reset_tolerance_deg 8.0`，防止复位失败导致触觉未清零。

**2. 目录与权重命名规范（严禁覆盖历史权重）**

| 阶段 / 编号 | 实验目标 | GPU 端 Stage-1 权重 | 机器人机分类器 | 机器人机输出 / 评测目录 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **阶段 1.1** | 固定孔位 `dry_run` 预检 | `rlt_stage1_vt_030000/best_checkpoint.pt` | `critical_clf_vt_notac_030000.pt` | （无落盘） | 待跑 |
| **阶段 1.2** | **V3 固定孔位视触在线 RL**（30–50 回合） | `rlt_stage1_vt_030000/best_checkpoint.pt` | `critical_clf_vt_notac_030000.pt`（或 `vt_030000.pt`） | `outputs/stage2_v3_vt_fixed` | 待跑 |
| **阶段 1.3** | **V1 固定孔位纯视觉在线 RL**（同回合数对照） | `rlt_stage1_vis_030000/best_checkpoint.pt` | `critical_clf_vis_030000.pt` | `outputs/stage2_v1_vis_fixed` | 待跑 |
| **阶段 1.4** | 固定孔位三方评测（V0 / V1 / V3 各 20 次） | 对应方案 | 对应方案 | `outputs/eval_fixed_{v0,v1,v3}` | V0 已测 |
| **阶段 2.1** | **工况 A：白架微扰（±8–15 mm / 偏转 5°–10°）** | 对应方案 | 对应方案 | 零样本 `outputs/eval_perturb_{v0,v1,v3}`<br>续训 `outputs/stage2_v3_vt_perturb`（从 `v3_vt_fixed` `--resume_from`） | 待跑 |
| **阶段 2.2** | **工况 B：腕部相机遮挡（半遮 / 全遮）** | 对应方案 | 对应方案 | 零样本 `outputs/eval_occl_{v0,v1,v3}`<br>可选续训 `outputs/stage2_v3_vt_occl` | 待跑 |
| **阶段 2.3** | **工况 C：孔口内壁贴胶带缩紧间隙（最后做）** | 对应方案 | 对应方案 | 零样本 `outputs/eval_tight_{v0,v1,v3}`<br>续训 `outputs/stage2_v3_vt_tight` | 待跑 |
| **阶段 3** | **多位置 / 多孔位泛化升级**（原 80 + 新增 80–120 条） | `rlt_stage1_vt_gen_v2/best_checkpoint.pt` | `critical_clf_vt_gen_v2.pt` | GPU `pi05_merged_gen_v2`；机器人机 `outputs/stage2_v3_vt_gen_v2` / `outputs/eval_gen_v2_{v0,v3}` | 规划中 |

**3. 阶段一实测记录表：固定孔位 Stage-2 训练与三方评测（基准线原位）**

| 方案 | Stage-2 训练回合 / 更新步数 / HIL 接管率 | 评测成功率 (n=20) | 平均插入耗时 (s) | 插入期 `peakFz` 均值/最大 | 插入期偏载均值 | 护盾触发次数 | 备注 / 视频路径 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V0: 纯视觉 π0.5 SFT (`030000`)** | N/A（无在线 RL） | `81.25%` (13/16，待补满 20) | — | `185.2 / 202.0` | — | `0` | `outputs/eval_sft_030000_r1` |
| **V1: 纯视觉 Stage-1 + Stage-2 RL** | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | `outputs/stage2_v1_vis_fixed` |
| **V3: 视触 Stage-1 + Stage-2 RL（Run 1 基线排障）** | 50 试 / 46 录（4 丢弃），`4,234` updates；前 20 回合 HIL 15（14 胜 1 败）+ VLA 5（0 胜）；后 26 回合自主 RL 16（**4 胜 12 败 = 25.0%**，Ep 26/30/34/48）+ HIL 10（9 胜 1 败） | 待修复重训后测（见 `5.4.5`） | — | 左指正常、**右指自 Ep 4 冻死全零（43 回合）** | 虚假偏载 `p50=131.0` | `0` | `outputs/stage2_v3_vt_fixed`（Run 1 排障归档） |
| **V3: 视触 Stage-1 + Stage-2 RL（Run 2 洁净预训）** | 50 试 / 42 录（8 丢弃），`3,248` updates、`Buffer=656`；因全程未按 `a` 解锁 Actor（`rl=0`），实为平滑 VLA+HIL 洁净预训（自主 VLA `18/28=64.3%`，末 8 自主 `7/8=87.5%`） | 待续跑 `--resume_from` 开 `a` 实测（Actor 离线步间跳变 `p95=1.30°`） | — | 双指 100% 正常（`L=158 / R=152.5`） | `p50=11.0 / p90=61.0`（`beta=9.56`） | `0` | `outputs/stage2_v3_vt_fixed_r2`（可直接 `--resume_from` 续跑在线闭环） |
| **V3: 视触 Stage-1 + Stage-2 RL（Run 2b 在线闭环）** | 续跑 `Ep 51–80`（30 试 / 21 录 / 9 丢弃），`4,360` updates，`Buffer=872`（`human=398`）；**前半程 `Ep 51–60` 自主 RL `7/7 = 100%`**（`Ep 51–64` `9/10 = 90%`，`Success last 20 = 95%`，已存档 `checkpoint_ep60.pt`），后半程 `Ep 65–80` 因关键阶段早退 OFF 跌至 `3/7 = 42.9%`（总自主 RL `12/17 = 70.6%`，HIL `3/4`） | 待先修复早退 OFF 后冻结评测 `checkpoint_ep60.pt`（见 `5.4.7`） | — | 双指 0 故障，插入期 `peakFz 124–192` | 正常 | `0` | `outputs/stage2_v3_vt_fixed_r2_online`（峰值权重 `checkpoint_ep60.pt` @ `upd=3,881`） |

**4. 阶段二实测记录表：三大压力工况零样本抗扰 & 在线适应（各 10–20 次）**

| 压力工况 | 具体扰动参数 | V0 零样本 | V1 零样本 | V3 零样本 | V1 续训后 (回合) | V3 续训后 (回合) | 关键力/卡滞对比结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **工况 A：白架微扰** | 例：右移 +10 mm / 偏转 +8° | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| **工况 B：腕部遮挡** | 半遮（下半视野）/ 全遮 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| **工况 C：缩紧孔隙** | 内壁贴 1–2 圈电工胶带 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

**5. 阶段三执行清单与实测记录表：随机位置 / 多孔位泛化升级**
- **数据配比方案（增量合并，保留原 80 条及原 80 条关键阶段标注）**：
  - **路线 3A（优先）**：黑管在桌面 `10 cm × 10 cm` 方框内随机摆放 + 轻微歪斜 → 插固定孔；补采 **80 条**（合集 `160` 条，prompt 不变）。
  - **路线 3B（进阶）**：黑管小范围随机摆放 + 语言指令区分白架 `2–4` 个不同孔位（如 `front-right hole` / `back-right hole`）；每个新孔补采 **40–50 条**（合集 `160–200` 条）。
- **离线复用流水线**：合并数据集 `so101_tactile_insert_gen_v2` → 双卡 DDP+LoRA SFT (`35k–40k` 步，过夜) → 合并 `pi05_merged_gen_v2` → 双卡分片 `fp16 mmap` → Stage-1 `vt_paper_v1` (过夜) → 仅标注新增回合后重训 `critical_clf_vt_gen_v2.pt` → 泛化 Stage-2 在线 RL (`40–60` 回合)。

| 泛化评测项 | 测试分布（未见格点 / 孔位） | V0-gen SFT 成功率 | V3-gen 视触 RL 成功率 | 插入期 `peakFz` / 卡死次数 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **3A 随机黑管位置** | 桌面 `10×10 cm` 未见插值点 + 边界点 | 待填 | 待填 | 待填 | 待填 |
| **3B 多孔位语言切换** | 2–4 个目标孔位随机指令 | 待填 | 待填 | 待填 | 待填 |
| **泛化 + 孔位微扰叠加** | 随机黑管位置 + 白架微移 ±10 mm | 待填 | 待填 | 待填 | 待填 |

#### 5.4.5 阶段一首轮真机在线 RL 实录：`stage2_v3_vt_fixed`（Run 1，50 回合）与根因复盘

- **实验时间与版本**：`2026-12-15 21:26–22:08`（约 `42 min`），代码 commit `a60b796`，GPU 1（`pi05_merged_030000` + `rlt_stage1_vt_030000`）↔ 机器人机 `192.168.50.3`（`critical_clf_vt_notac_030000.pt`，`--replay_stride 1 --remote_jpeg_quality 80 --max_episodes 50 --warmup_episodes 20 --actor_start_updates 1000 --steps_per_episode 500`）。
- **端到端统计与遥测**：
  - 尝试 `50` 回合，有效记录 **`46` 回合**（手动 `d` 丢弃 `4` 回合：`Ep 21 / 39 / 47 / 49`）；
  - **前 20 回合（Warmup）**：HIL 接管 `15` 次（`14` 胜 / `1` 败）、纯 VLA 自主 `5` 次（`0` 胜 / `5` 败），攒满 `Buffer = 600`（`human=410`, `base=190`）；
  - **后 26 有效回合（Online RL，`Ep 22–50`）**：共完成 **`4,234` 次梯度更新**，最终 `Buffer = 849`（`human=514`, `base=222`, `rl=113`）；其中**纯自主 RL `16` 回合仅 `4` 胜 `12` 败（`25.0%`，成功回合 `Ep 26 / 30 / 34 / 48`）**、HIL 接管 `10` 回合（`9` 胜 / `1` 败）；
  - **真机直观现象**：RL 介入后动作幅度过大且剧烈卡顿，高频碰掉/甩飞试管或死卡在孔前；
  - **远端通信**：`2,004` 次 RPC（平均每回合 `43.6` 次），`p50_rtt = 478.0 ms`、`p95_rtt = 655.4 ms`、`last_gpu = 404.4 ms`、`mean_tx = 17.6 KB`、`mean_rx = 5.4 KB`、`0` 断连、`0` 超时；
  - **产物存档**：机器人机 `outputs/stage2_v3_vt_fixed/`（含 `checkpoint_ep20/40.pt`、`final_checkpoint.pt`、`replay_journal.pkl`、`rl_metrics.log`、`train.log`）。
- **经日志与 `replay_journal.pkl` 量化核验的 5 项根因**：
  1. **【硬件故障，最致命】右指 Paxini 传感器自第 4 回合起冻死全零（连续 43 回合）**：`Ep 1–3` 右指正常（`R_peak p50=19.0 / max=71.0`，偏载 `p50=17.7`）；自 `21:30:17`（Ep 4）起右指（`sn=5AA9026104`, `/dev/ttyACM1`）停发数据（`Tare failed for right: got 1/10 unique frames` 连报 43 次，赛后复检仍为 `0.0 Hz`），导致 `Ep 5–50`（占 Buffer **85%**）右指全为 `0.0`，左右偏载 `|F_L - F_R|` 虚假暴涨 **7.4×** 至 `p50 = 131.0 / p90 = 221.7`；由此触发 `contact_adaptive_bc` 将 `>56.8%` 样本的 BC 权重从 `10.0` 压低至 `p50 = 3.20`，松开锚定 π0.5 的安全绳，且 54D 触觉输入一半彻底 OOD。
  2. **【执行噪声 + 无限幅 → 幅度过大、碰掉试管】`actor_execute_mean=False` + `policy_fixed_std=0.05` + `actor_max_relative_target=disabled`**：归一化空间 `0.05` 在每一步独立叠加 `±3°~9°` 随机白噪声且无任何单步限幅。实测 `replay_journal.pkl` 中：平滑 VLA（`BASE`）相邻帧步进仅 `p95 = 1.36°~1.43°`，而实际执行的 `RL` 块相邻帧步进飙升至 **`p95 = 10.4°~11.0° / max = 27.1°`（放大 8×）**，`w_flex` 首步突变高达 `23.5°`，`gripper` 偏离 VLA 高达 **`p95 = 6.84° / max = 15.34°`**（直接弹开甩管）；即使去掉采样噪声，全输出模式下 `final_checkpoint` 确定性均值 `|mu - ref|` 仍达 `p95 = 5.83° / max = 16.81°`，训练期 `bc` 从 `0.0034` 翻倍至 `0.0071`、`delta` 飙升至 `8.10`。
  3. **【高频重规划 + 远端 RTT → 严重卡顿且破坏 VLA 自身成功率】`replan_every_window=true`**：对比 `run_01`（`replan_every_window=false` 连贯执行 50 步块，纯视觉 `81.25%`），本轮每走 `10 步 (0.33 s)` 就急刹等远端 GPU `0.48–0.66 s`（每回合停顿 `43.6` 次），直接造成剧烈顿挫并打乱 π0.5 原本的插孔节奏，导致连前 20 回合纯 VLA 自主插入也跌至 `0/5`。
  4. **【操作时机】提前按 `h` 导致 4 条成功 HIL 轨迹 `0` 入库**：`Ep 41 / 42 / 43 / 45` 均在自动分类器触发前就按了 `h`，HIL 期间跳过自动检测导致 `CRITICAL_PHASE_ACTIVE` 全程为 `False`，4 条成功人工接管均 `+0` 样本（`Buffer` 停滞在 `802`）。
  5. **【RL 价值收敛】Critic `q1_mean` 爬升慢且轻度过估计**：`4,234` 步更新末期 `q1_mean = +0.205 < actorQ = +0.236`，叠加被虚假偏载放水的 BC 权重，把 Actor 推离参考轨迹。
- **Run 2（`outputs/stage2_v3_vt_fixed_r2`）针对性修复清单**：
  1. 物理拔插并排查右指 Paxini（`sn=5AA9026104`）USB/FPC 线，用 `--check` 确认双指均稳定 `100 Hz`；同时在代码中增加**单指触觉停流保护**（若任一指 `fresh=False` 或持续全零，告警并强制锁定 `beta = bc_max` 防止虚假偏载放水 BC）；
  2. 远程 Stage-2 开启 **`--no-replan_every_window`**（复用 50 步缓存 chunk，关键阶段仅在块耗尽或 Actor 接管边界平滑重算，恢复 `run_01` 同款丝滑度与 81%+ VLA 基座表现）；
  3. 开启 **`--actor_execute_mean`**（关闭每步独立白噪声，改用极小探索或纯确定性平滑执行）+ 开启 **`--actor_max_relative_target`**（如 `pan:4, lift:5, elbow:5, w_flex:5, w_roll:3, grip:3`，彻底杜绝甩管抽搐）；
  4. 收紧残差/锚定：启用小幅 **`--actor_residual_scale 0.15`（或 `--delta_weight 1.0`）** + 提高 **`--contact_bc_min 6.0`** + 设 **`--online_q_weight 0.3~0.5`**，让 RL 只在 π0.5 附近做 `±2°~5°` 精细柔顺修偏；
  5. HIL 期间若尚未触发关键阶段，按 `h` 接管时可选自动打开或手动先按 `c` 激活，避免成功示范 `0` 入库。

#### 5.4.6 阶段一第二轮实录：`stage2_v3_vt_fixed_r2`（Run 2，50 回合洁净双指视触预训）

- **实验时间与版本**：`2026-12-15 23:08–23:32`（仅 **`24 min`**，较 Run 1 提速近 2×），commit `19395bf`，启用 `replan_every_window=false`、`actor_execute_mean=true`、`actor_noise_std=0.01`、`actor_max_relative_target`、`delta_weight=0.02`、`contact_bc_min=5.5`、`online_q_weight=0.5`、`replay_stride=1`、`remote_jpeg_quality=85` 及单指停流保护。
- **硬件与链路稳定性（100% 零故障）**：
  - 腕部相机独立直连主机 USB 口后，全程 **`0` 相机掉线、`0` 传感器停流、`0` 复位失败、`0` 远程超时**；
  - `1,496` 次 RPC，`p50_rtt = 161.5 ms`（`skip_diff=True` 快速通道全面生效，较 Run 1 的 `478.0 ms` **提速 3×**）、`p95_rtt = 512.4 ms`。
- **关键发现：全程未按 `a` 解锁 Actor（`rl_steps = 0`），但意外收获了高质量洁净视触权重**：
  - 有效记录 `42` 回合（丢弃 `8` 回合：`Ep 5/6/12/30/35/39/41/42`），因开跑后未按 `a` 解锁 `ACTOR_ENABLED`，实际机械臂 50 回合全程由平滑 π0.5 VLA + 14 次 HIL 驱动（纯自主 VLA 总计 `18/28 = 64.3%`，其中 **`Ep 40–50` 自主 `7/8 = 87.5%`**）；
  - 与此同时，异步 learner 在 **`656` 条双指完全健康的视触样本**（`L peak_fz p95=158.0`、`R peak_fz p95=152.5`、偏载 `p50=11.0 / p90=61.0`、`>42` 占 `11.9%`、自适应 `beta` 均值 `9.56`）上完成了 **`3,248` 次**高质量梯度更新！
- **Run 1 vs Run 2 `final_checkpoint.pt` 离线审计对比（证明调参全面生效）**：
  - **BC MSE**：从 Run 1 的 `0.00713` 稳降一半至 **`0.00368`**；
  - **平滑项 `delta`**：从 Run 1 的峰值 `8.10`（末期 `5.24`）暴降 **28×** 至 **`0.189`**；
  - **Critic & Actor Q**：`q1_rew = +0.914`、`q1_mean = +0.206`、`actorQ = +0.218`（单调稳升、几乎无过估计）；
  - **Actor 确定性轨迹质量**：对 VLA 参考偏离 `|mu - ref| = 0.96° (mean) / 3.01° (p95)`（精准落入 `±1°–4°` 精细修偏窗口），相邻帧步间跳变 **`mean = 0.45° / p95 = 1.30°`**（比 VLA 自身 `1.42°` 还平滑，较 Run 1 改善 **8.5×**！）。
- **结论与下一步**：
  - Run 2 观察到的“夹歪碰掉管 / 孔前松爪”是纯 π0.5 VLA 自身残留误差（且 `replan_every_window=false` 开环 50 步块在孔口受阻拖延时容易提前走到块尾松爪段）；
  - `outputs/stage2_v3_vt_fixed_r2/final_checkpoint.pt` 无需作废，可直接 **`--resume_from` 续跑第 51–80 回合并务必按 `a` 解锁 RL**（或先用 `infer_rlt_stage2_pi05.py --resume_from ...` 实测该视触 Actor 的首轮真机表现）。

#### 5.4.7 阶段一在线闭环实录：`stage2_v3_vt_fixed_r2_online`（Ep 51–80）与早退 OFF 根因定位

- **实验时间与版本**：`2026-12-16 17:07–17:24`（仅 **`16.5 min`**），commit `392c1eb`，从 `outputs/stage2_v3_vt_fixed_r2/final_checkpoint.pt`（`3,248` upd）续跑 `Ep 51–80` 并在启动后立即按 **`a`** 解锁视触 RL Actor 在线真机介入；硬件与链路 **100% 零故障**（`0` 相机掉线、`0` 触觉停流、`0` 护盾触发、`0` 远端断连；`716` 次 RPC，`p50_rtt = 446.1 ms`、`p95_rtt = 1023.9 ms`、`mean_tx = 21.1 KB`、`mean_rx = 4.8 KB`）。
- **核心战绩（前后半程鲜明分化）**：
  - 总计尝试 `30` 回合，有效记录 **`21` 回合**，手动 `d` 丢弃 `9` 回合（`Ep 54/61/67/69/70/74/77/78/79`）；累计梯度更新至 **`4,360` 步**，`Buffer = 872`（`human = 398`）；
  - **前半程 `Ep 51–60`（已完整存档 `checkpoint_ep60.pt` @ `upd=3,881`）**：纯自主 RL **`7/7 = 100.0%`**（`Ep 51/52/55/57/58/59/60`，`rl_steps = 60–120`，`Success (last 20)` 飙升至 **`95%`**），HIL `2/2`；
  - **扩展前半程 `Ep 51–64`**：纯自主 RL **`9/10 = 90.0%`**（仅 `Ep 62` 失败，恰为首次 30 步早退 OFF）；
  - **后半程 `Ep 65–80`**：纯自主 RL 骤降至 **`3/7 = 42.9%`**（`Ep 66/73/75` 胜，`Ep 65/71/72/80` 败），叠加 `7` 次因早退/卡边被丢弃的回合；
  - **总计 `Ep 51–80`**：纯自主 RL **`12/17 = 70.6%`**，HIL `3/4`。
- **RL 指标审计（排除 Critic 崩坏/梯度爆炸）**：
  - `rl_metrics.log` 全程健康：`q1_mean` 从 `+0.214` 单调平滑爬升至 **`+0.296`**，`actorQ` 紧贴 `+0.222 → +0.299`（无过估计），`bc` 稳定在 `0.00364–0.00469`（末期 `0.00375`），平滑项 `delta` 保持 `0.184–0.286`（末期 `0.222`），说明**策略网络本身没有学坏**。
- **100% 量化与图像铁证：全部自主失败均源于“关键阶段 30 步早退 OFF”**
  1. **时长 100% 一一对应**：全部 `12` 次自主 RL 成功回合的关键阶段均持续 **`70–130` 步（`2.3–4.3 s`）**；而全部 `5` 次自主 RL 失败回合均发生**早退 OFF（`30–60` 步）**——其中 `Ep 61 / 62 / 72 / 74 / 80` **全部精准卡在 `30` 步（`rl = 20` 步 = `0.67 s`）瞬间退出**！对比 80 条训练演示中最短关键阶段为 `57` 帧（`1.9 s`，中位数 `93` 帧），`30` 步在物理上绝无可能完成插孔。
  2. **`critical_frames/*_off_auto_top.jpg` 现场抓拍铁证**：
     - 正常退出（`ep060_step00280_off_auto_top.jpg`，成功，`dur=130`）：黑管已深插入孔，夹爪已完全张开并撤离到管口上方；
     - 早退退出（`ep062_step00210 / ep072_step00190 / ep080_step00200_off_auto_top.jpg`，全部失败，`dur=30`）：**三帧画面几乎完全一致**——夹爪仍紧握着黑管，管底正卡在**白色试管架右上外沿角上、100% 在孔外**，`peakFz = 99–152` 清晰显示仍在夹持，却被自动检测器误判 `P(critical) = 0.000–0.042` 提前退出！
  3. **代码层 4 处叠加缺陷（已逐行核实）**：
     - **缺陷 A（同一 10 步窗内重复调用 `update()` 两次 + 错位帧喂入）**：`scripts/train_rlt_stage2_pi05.py` 第 `4122` 行在推理前用上一窗旧 `_last_z_rl[t-10]` 配当前 `proprio[t]` 做了 `early` 检测，但未跳过第 `4241` 行的 `post` 检测（仅判断 `not auto_triggered`），导致关键阶段内每 10 步 `_update_count` 加 `+2`、直接把防抖窗口砍半，且 `(z_rl[t-10], proprio[t])` 时间错位在碰沿停顿时极易打出极低误判概率；
     - **缺陷 B（单帧一票否决式 OFF）**：`lerobot/src/lerobot/policies/pi05_rlt/critical.py` 第 `207` 行 `if probability <= self.threshold_off or mean <= self.threshold_off:`，只要**单帧原始概率**跌破 `0.40` 就直接绕过 5 帧滑动平均瞬间退出；
     - **缺陷 C（最小驻留 `min_on_chunks` 过短 + `auto_critical_once=True` 永久锁死）**：`configs/stage2_pi05_tactile_remote.json` 未显式设置 `auto_critical_min_on_chunks`，回退 CLI 默认 `2`（叠缺陷 A 仅容忍 `20` 步 RL 即放行 OFF），且退出后 `auto_critical_once=True` 永久禁止 RL 再次接管，迫使机械臂切回开环 VLA 直到失败，并把 `terminal_snapshot`（`reward=0`）错误锚定在步 190–210 污染后半程回放缓冲；
     - **缺陷 D（缺少触觉物理门控）**：当前使用的 `critical_clf_vt_notac_030000.pt` 不直接读取实时触觉力，在 `peakFz > 30` 明显仍紧握试管未松爪时，仍盲目允许自动退出关键阶段；同时 Ep 62 起试管连续落偏至白架右外沿，每次一碰右沿就瞬间触发早退 OFF，令后半程雪崩（需同步复核白架是否被微撞左移 2–3 mm）。
- **四层根治修复方案与下一步动作**：
  1. **修复 `train_rlt_stage2_pi05.py` / `infer_rlt_stage2_pi05.py` 重复调用与错位检测**：每个 10 步窗仅在推理后用同步的 `(z_rl[t], proprio[t])` 调用 1 次 `critical_detector.update()`（或严格互斥 `early` / `post`），不再重复递增 `_update_count`；
  2. **修复 `critical.py` 单帧早退**：将 Fast OFF 改为**连续 2 帧 `<= threshold_off` 或滑动平均 `<= threshold_off`**，彻底杜绝单帧抖动误退；
  3. **配置层收紧最小驻留**：在远程配置中显式设置 `"auto_critical_min_on_chunks": 6`（严格 `60` 步 = `2.0 s`，对齐 80 条演示最短关键段 `57` 帧）；
  4. **新增“双指触觉物理门控 OFF（Tactile-Gated OFF）”**：仅当双指实时 `live_peak_fz <= 30.0`（确认已松爪脱离试管）或超过安全上限（如 `160` 步）时才放行自动 OFF——只要夹爪还握着试管，哪怕视觉碰沿 OOD 概率跌至 `0.000`，RL 仍持续保持控制完成孔口柔顺搜孔！
  5. **立即利用已保存峰值权重**：修完上述 4 层防护并核对白架桌面基准线后，优先用 `infer_rlt_stage2_pi05.py` 对峰值权重 **`outputs/stage2_v3_vt_fixed_r2_online/checkpoint_ep60.pt`**（前半程 `7/7 = 100%`）执行 `20` 次冻结评测，锁定阶段一 **V3 固定孔位** 正式成绩。

#### 5.4.8 阶段一排障收尾：4 层防早退修复、`infer` 自动解锁与第三人称相机偏移定位

- **4 层防早退 + 双指触觉物理门控 OFF（commit `0f40b44`）**：
  - 按 `5.4.7` 方案完整落盘到 `critical.py`、`train_rlt_stage2_pi05.py`、`infer_rlt_stage2_pi05.py` 与 4 份触觉配置（`min_on_chunks=6` 从 ON 起点计时无拖尾、`off_confirm_chunks=2`、单窗同步单次 `update()` + 回合初 `reset()`、`tactile_hold_fz=30.0` / `max_hold_steps=160`），新增 4 项单测，GPU 机全量回归升级至 **`57 passed, 0 failed`**；
  - 随后的实机 4 局试跑（`outputs/eval_fixed_v3`）验证新检测器关键段持续 **`100 / 220 / 100 / 60` 步，0 次早退**。
- **部署脚本 `infer_rlt_stage2_pi05.py` 两项修复（commit `c81de9f`）**：
  - 排查 `eval_fixed_v3` 日志确认前 4 局全程为 `Source: VLA`（原 `infer` 默认 `ACTOR_ENABLED=False` 且未同步 `2ff511c` Follower 初姿复位修复）；现已改为非 `--vla_only` 模式启动**自动解锁 `ACTOR_ENABLED=True`**，并同步 Follower 初姿复位与 HIL 夹爪预紧力保留。
- **第三人称相机偏移根因实锤与实时回正工具（commit `0a3991b`）**：
  - 将原始 80 条训练集参考帧（`ep00_start.jpg`）与 Run 2b / `eval_fixed_v3` 画面做逐像素叠图与相位相关测算，实锤第三人称相机 `/dev/cam_top` 在测完纯视觉 `V0` 后发生整体偏移：**`Δx = +98.2 px, Δy = +72.4 px, Edge IoU = 20.9%`**（白架右沿从 `x=367 px` 漂移至 `442–465 px`）。这解释了纯视觉 VLA 整体向白架右外沿偏撞及分类器 OOD 误跌的全部现象，同时反证离线基座（`pi05_merged_030000` / Stage-1 / 分类器）均健康无需重训；
  - 已新增 [`so101_tools/align_top_camera.py`](../so101_tools/align_top_camera.py)（Web MJPEG `:8088` + `--gui`，支持半透明叠图 / 绿品红重影 / 绿线轮廓与实时 `(Δx, Δy)` 读数，已在 `192.168.50.3` 实测 `30.0 FPS`）并在机器人机备妥 `outputs/ref_frames/ep00_start.jpg`；下一步先用该工具将 `/dev/cam_top` 回正至 `|Δx|, |Δy| <= 5 px` 并贴标，5 局复验 `V0` 恢复 `80%+` 后新开目录干净完成阶段一三方评测。
- **项目交接文件**：根目录已生成 [`AGENTS.md`](../AGENTS.md) 与 [`HANDOFF.md`](../HANDOFF.md) 并更新 [`CHANGELOG.md`](../CHANGELOG.md)（`v0.2.0`）。

### 5.5 常见异常与调参速查

| 现象 | 可能原因 | 调整建议 |
| :--- | :--- | :--- |
| Actor 刚接管就偏离轨迹或抖动 | `contact_bc_min` 过小或 `actor_start_updates` 太早 | 提高 `actor_start_updates`（如 `1500`）、收紧 `actor_max_relative_target`、检查 `tactile_fusion` 是否为 `"gated"` |
| 卡在孔沿时 Actor 仍然“死顶”不微调 | `imbalance_baseline` 偏高导致 $\beta(\tau)$ 未放松，或 `contact_bc_min` 偏高 | 从日志观察真实卡滞时的 `|F_L - F_R|`，将 `contact_imbalance_baseline` 贴近正常值上限（如 `26~28`），`contact_imbalance_scale` 调小至 `20` |
| 安全护盾频繁误触发 | 夹紧力本身偏大或回合间未空载清零（漂移叠加） | 确认 `reset_between_episodes` 回到张开空载姿态后再 `tare`；必要时把 `tactile_max_peak_fz` 从 `140` 适度上调至 `155~165` |
| `Stage 2` 训练启动报 `provenance does not match` | 续训时修改了 `tactile_fusion`、`tactile_embed_dim`、`contact_adaptive_bc` 或 Stage 1 路径 | 续训必须保持与 checkpoint 一致的超参与路径；更换方案请清空 `resume_from` 并指向新的 `output_dir` |
| 夹持读数出现负漂移或偏载突变 | 传感器贴片松动、上电未预热或带物体状态下触发了自动 `tare` | 每次开机静置 3~5 s；使用 `--manual_positioning` 时手动确认夹爪空载 |
| Stage 1 `--use_tactile` 报错缺 `tactile.mmap` | 缓存是旧版纯视觉脚本生成，或数据集不含 `observation.tactile` | 重新执行 Step 4 `precompute_pi05_embeddings.py` |
| `infer` 评测回合结束要等 ~60 s 且按 `y` 后等 ~15 s 报 `Reset failed (13°)` | `steps_per_episode=1500` 过长且终端隐藏 `[INFO]`；启动时 Leader 塌在限位导致复位目标不可达、跑满 2 轮 `90×0.08s` | 插完按 `f` 提前结束或传 `--steps_per_episode 500`；启动前将 Leader 摆至工作初姿并传 `--reset_steps 35 --reset_dt 0.04 --reset_max_passes 1`（或 `--manual_positioning`） |

---

## 6. 当前验证状态、已知边界与面试提炼

### 6.1 三端已完成验证（基线 `v0.2.0`）

| 检查项 | 执行环境 | 命令 / 范围 | 结果 |
| :--- | :--- | :--- | :--- |
| **语法编译 & Shell 检查** | Mac Python 3.13.5 / zsh | `py_compile`（全部新增/修改 `.py`）+ `bash -n so101_tools/run_remote_tunnel.sh` | **全部通过**（`exit 0`） |
| **JSONC 键校验** | Mac Python 3.13.5 | AST 核对 4 份触觉配置（`stage2_remote` 86 键、`infer_remote` 89 键、`stage2` 75 键、`infer` 82 键） | **`missing=[]` 全部匹配** |
| **Python 3.8 兼容性** | Mac Python 3.8.20 (`touchsim`) | 共享驱动 mock 并行 tare/read + `so101_tools/paxini_tactile.py --config ... --mock --check` | **通过**（`rot90=1`, `100.4/100.7 Hz`, 0 错帧） |
| **真机双传感器联调** | Mac Python 3.8.20 (`touchsim`) | `so101_tools/paxini_tactile.py --check` + 实时 Web 工作台 | **通过**（`99.9/100.0 Hz`, 0 错帧，峰值 RTT ~1 ms / 991 Hz） |
| **Mac 本地单测** | Mac Python 3.13.5 (`base`) | `pytest tests/test_remote_pi05.py tests/test_paxini_tactile.py -v` | `test_remote_pi05`: **7 passed, 2 skipped**；`test_paxini_tactile`: **6 passed, 5 skipped**（无 `torch` 自动跳过） |
| **机器人主机端到端预检** | `192.168.50.3` `rlt`（`torch 2.11.0+cpu`, `cv2 4.13.0`） | `unittest`（`test_critical_classifier` 12/12 + `test_train_rlt_stage2_pi05`）、`--probe`、`train`/`infer` 实机配置 `--dry_run`、`align_top_camera.py` `/dev/cam_top` | **全部通过**（`align_top_camera` 实测 `30.0 FPS`） |
| **GPU 主机全量回归测试** | `180.163.75.205` `rlt`（`torch 2.10.0+cu128`, `CUDA_VISIBLE_DEVICES=""`） | 全部 7 个 pytest 文件（含 `test_remote_pi05.py` 及 4 项防早退/触觉门控单测） | **`57 passed, 0 failed, 0 skipped`（`24.38s`）** |
| **Pi0.5 权重与 LoRA 合并** | `180.163.75.205` `rlt` | JAX→PyTorch 转换、PaliGemma tokenizer 逐 token 核验、30k 双卡 DDP+LoRA 训练与 `030000`/`018000` 独立合并重载 | **通过**（`All keys loaded successfully!`，`030000` merge `Δloss=5.0e-5`，帧 100 `MAE=0.414°`，RTX 3090 `290.6 ms / 8.83 GiB`） |
| **首轮远程纯视觉 SFT 评测** | `192.168.50.3` ↔ `180.163.75.205` | `030000` `vla_only` 真机插孔评测（16 次尝试 / 150 次远端 chunk RPC） | **13/16（81.25%）**，0 超时 / 0 断连 / 0 护盾误触发（`peakFz 162–202`） |
| **Stage-1 预计算与双版本训练** | `180.163.75.205` GPU 1+2 | 双卡分片 `fp16 mmap`（28,334 帧）+ 并行 30k 步 `vt_paper_v1` / `paper_v1`（`bs=32, bf16`） | **双双完成（0 NaN）**：`vt` last500 `0.2641`（best `0.2420`）vs `vis` last500 `0.2594`（best `0.2559`） |
| **Step 4 关键阶段分类器闭环** | `180.163.75.205` + `192.168.50.3` | 80/80 标注审计 + 23,712 帧 `z_rl` 提取（QUANTILES 对齐）+ 3 组分类器训练/8 回合留出评测 + 50.3 CPU 预检 | **全部通过**：Val IoU `0.900` (`vt_notac`) / `0.890` (`vt_full`) vs `0.885` (`vis`)；50.3 CPU **`0.379 ms/call`**，`Stage-2 --auto_critical --dry_run` 通过 |

### 6.2 后续改动回归测试命令

每次同步仓库后，在安装了 `pytest`、`torch` 与 `lerobot` 的环境执行（GPU 正在训练时加 `CUDA_VISIBLE_DEVICES=""`）：

```bash
CUDA_VISIBLE_DEVICES="" pytest \
  tests/test_remote_pi05.py \
  tests/test_paxini_tactile.py \
  tests/test_pi05_rlt_paper_heads.py \
  tests/test_pi05_rlt_paper_stage1.py \
  tests/test_critical_classifier.py \
  tests/test_rlt_core_journal.py \
  tests/test_export_helpers.py -v
```

验收目标：全部 **PASSED（`57 passed, 0 failed, 0 skipped`）**，同时确认纯视觉旧契约、触觉契约与远程 `RLTP` v1 契约均无回归。

### 6.3 已知边界与可选增强脚本

核心主链路（采集 → 预计算 → Stage 1 → 关键阶段提取/训练/离线评测 → Stage 2 训练/续训 → 部署/录数 → 原生导出）已全部支持触觉。以下 **4 个离线辅助脚本**暂未适配 `vt_*` / `tactile` 字段，如后续需要可直接按相同模式扩展：

1. [scripts/verify_rlt_checkpoints.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/verify_rlt_checkpoints.py)（第 62、83 行仍硬编码校验 `paper_v1` 与 `paper_full_output_v1`）
2. [scripts/visualize_critical_classifier.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/visualize_critical_classifier.py)（时间轴可视化暂未传入 `tactile`）
3. [scripts/extract_annotated_warmup.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/extract_annotated_warmup.py)（从标注演示离线构造 warmup journal 暂未打包第 4 元组 `tactile`；`rlt_core.write_warmup_interval_records` 接口已预留 4 元组支持）
4. [scripts/extract_warmup_from_cache.py](file:///Users/a1234/RL-Token-Pi05-open/scripts/extract_warmup_from_cache.py)（同上，待需要离线 seed 触觉 replay 时补齐即可）

### 6.4 简历与面试表达参考

- **一句话项目总结**：在开源 VLA 在线 RL 后训练框架 **RL-Token (π0.5)** 与 **SO-101** 机械臂上，**零修改冻结 3B VLA 主干**，端到端集成双指 3×3×3D 帕西尼阵列触觉，提出**空间对称编码 + 零初始化 FiLM 接触门控 + 偏载死区自适应 BC 正则 + 跨模态遮挡重建 RL Token**，面向透明试管插架等接触密集型任务完成软硬件闭环。
- **高频面试追问准备**：
  1. *为什么不把触觉直接拼进 π0.5 的 `observation.state`？* → 破坏预训练分布、需要高成本重训 3B 主干；后训练层轻量旁路融合更样本高效且可随时消融。
  2. *2048D 视觉 token 和 54D 触觉直接 concat 会怎样？* → 维度与梯度尺度失衡导致触觉被淹没；因此做独立 `LayerNorm` + 均衡投影 + 有界 `tanh` 零初始化 FiLM。
  3. *为什么 `imbalance_baseline` 不设为 0 而设为 28？* → SO-101 单定爪/单动爪结构在正常抓紧试管时已有 ~22 的固有偏载；引入实测死区避免自由空间/正常移送误降 BC 权重。
  4. *HIL 人类接管步为什么不跟着降低 $\beta(\tau)$？* → 人类纠偏恰恰发生在卡滞偏载最大的时刻，如果此时降低 BC 权重会削弱最宝贵的示范信号。
  5. *为什么 Stage 2 的 Twin Critic 不共享触觉编码器？* → TD3 双 Q 网络共享特征编码器会增强 $Q_1, Q_2$ 相关性，削弱 `min(Q1, Q2)` 抑制过估计的效果。
  6. *原版 RL-Token 的 Actor 是残差策略吗？* → 不是纯加法残差（`actor_residual_scale=0`），而是以 VLA 参考动作块为条件输入、输出全量动作块并施加 BC 正则 + 50% `reference_dropout`，从而兼顾跟踪先验与突破 VLA 错误模态的能力。
