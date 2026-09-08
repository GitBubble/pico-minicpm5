# pico-minicpm5 — camera_agent

[English](README.md) · [板端 Demo](app/README.zh-CN.md)

## 摄像头微调模型开发分支

本分支针对用户的 **LiteLM-M / MiniCPM5-1B 摄像头微调模型**，权重 SHA-256 为
`ccdd9b95fb16c6d880c165a0bcaf3899210db38dda396762b5b452fef648af8e`，
不是下方的原版 checkpoint。[隔离 camera app](app/camera/README.md) 使用真实
OM 推理，保留原始输出，并单独报告 XML/schema 解析；**始终 dry-run**，没有
摄像头驱动或硬件动作执行入口。

8192、10240、16384 三档 camera decode 已首次生成，每档仅调用一次 ATC。
后续精度恢复仍只用 Tier-0。三档沿用同一份 camera 1024-token prefill、FP16
embedding/KV 接口及 Tier-0 S16 head，没有借用原版长 context OM。
这些首次生成的 decode 基线尚未迁移旧 1K decode 的 16 层 Tier-0 V-cache
优化，不能视为旧优化版本的等价长 context 扩展。

| Decode 容量 | 本地 G03/p826 final-hidden cosine | v3 门：目标板单次捕获 ≥362/365 | Euler Pi 跨板参照（单次捕获，按 v2 计数读取） | 同一批 Euler Pi 捕获在已停用的 v2 前 strict11 口径下的读数（仅报告） |
|---|---:|---:|---:|---|
| 8192 | 0.998859350 | **353/365** — 未达标 | 357/365 | 未达已停用的严格口径：最低 0.983660102；原文一致 4/11；严格 0/11 |
| 10240 | 0.998954534 | **358/365** — 未达标 | 360/365 | 未达已停用的严格口径：最低 0.975047415；原文一致 6/11；严格 2/11 |
| 16384 | 0.999001751 | **353/365** — 未达标 | 未捕获 | G07 期间主机网络中断；测试未完成，未获资格 |

v3 列是 2026-09-08 的 Orange Pi Ai Fly 采集：每档一次独立 raw 审计的捕获，三档
均低于 362/365 门槛，因此发布件如实标记为**未认证**（`qualified: false`）。每个计数
都是该板一次采样，而该板已被表征为非确定性设备，重新采集可能得到不同数字。详见下方
发布门与已知问题。

右侧两列是对**同一批** 2026-09-06 Euler Pi 捕获的两种读法，都不是 v3 门的结果：
该板是**跨板参照**，其捕获从来不是发布证据，这两列里没有任何内容构成 v3 通过或
v3 失败。最右一列给出的是这批捕获在 v2 前 strict11 口径（要求 11 条全部逐字一致，
现已停用）下的读数；措辞于 2026-09-08 更正——此前直接写作 “FAIL”，读起来像是对
Euler 证据的判决，而不是对一条早已不再决定任何事的规则的读数。数字未作改动。

上表“本地”列只是**注入 CPU 短历史 cache 的单步 libinstsim decode hidden 比较**，
不是完整词表或累积轨迹精度。发布门为 **v3（`forced_top1_agreement.v3`，manifest
schema `camera-agent-release.v3`）**：以原始 HF CPU FP32 golden 与 11 条原始输入为
参照，每档在目标板**完整捕获一次**，该次捕获经独立原始审计；365 个强制前缀决策
（含 EOS 决策）逐步比较设备 top-1 与 golden 贪心 token，至少 362 个一致即该档合格。
完整词表 cosine 与自由生成的文本/token/EOS/结束原因一致性只报告、不设阈值，上表
v2 前严格列仅作报告保留。

**该计数是一次采样，不是可复现的数字。** Orange Pi Ai Fly 板已被表征为
**非确定性**：在逐字节相同的输入下，layer-6 注意力 Vector 段（softmax 之前）会让
所有下标 ≡ 15 (mod 16) 的元素发生 ±1 码翻转，因此单步决策——以及由此得到的
计数——在同一次捕获重跑时可能不同。每档只测一次是用户 2026-09-08 的裁定
（“不用测2次，一次够了”）；门记录中带有 `single_capture_sampling_caveat` 块，
逐字写明这一点并钉住表征证据，校验器拒绝任何删除或弱化该块的 manifest。
详见交付证据中的已知问题。

表中 Euler Pi 计数是按 v2 计数读取 2026-09-06 封存单次捕获所得，仅作跨板参照、
永不作为发布输入；发布证据须是在目标板采集的捕获。真实满长度历史尚未测试。详见[交付证据](release/camera_agent/README.md)及其中
[向客户的问题](release/camera_agent/README.md#question-for-the-customer--向客户的问题)
（训练时工具契约）；完成但未达标的开发交付件不能标成正式资格通过。

[安装与板端 dry-run](docs/CAMERA_AGENT_INSTALL.zh-CN.md) 使用交付包内的真实路径映射，
并在目标板封存 manifest，不借用 stock app profile 或授予硬件控制权限。

模型二进制放单独的 Release 资产，不放 Git；camera 交付包不含 SDK 库。
下方保留的原版示例和性能数据是另一 checkpoint 的基线，**不代表 camera 微调模型成绩**。

Euler Pi 跨板参照（2026-09-06、v2 之前的 strict11 口径；不是发布输入）：已完成的 8K
完整词表审计强制分支 cosine 均值 0.996324770，346/365 步严格大于 0.99，按 v2 计数读作
357/365。独立 raw 审计和退出检查通过，只证明所报证据可信，不代表精度通过。
合成非零 KV 的位置 8191 运行检查也通过，位置 8192 在构造 backend 前被拒绝；
这仍不是原生 8192-token 满历史精度证明。

10K 完整审计的强制分支均值为 0.996250864，350/365 步严格大于 0.99。
独立 raw 审计和文件身份退出检查通过；最差步骤为 G05/index 40、位置 862。
合成 KV 的位置 10239 检查通过，位置 10240 由 wrapper 拒绝。按 v2 计数读作 360/365；
两档 v2 之前的 strict11 判决为 FAIL，仅作报告标签保留。原生 10240-token 满历史尚未测试。

## 原版 MiniCPM5 基线（独立 checkpoint）

两次板端会话，按它们真实运行的速度播放。没有加速，也没有剪辑，所以屏幕上的每
一个数字都是板子当时给出的。

**会调用工具的 agent —— 单模型**

<img src="docs/media/board-agent.gif" alt="Hi3403 板端的四轮工具调用 agent 会话" width="100%">

问候在 `3.2 s` 后得到回答，因为不需要工具的轮次不会被披露任何工具 schema。写文件
需要，那也就是慢的那一轮：`395` 个 prompt token，每个 `79.5 ms`——进度条把它数出来，
而不是藏起来。之后两轮根本没有惊动模型：列目录 `1.8 ms`，`swish(2)` `0.7 ms`，
由 Python 算出，因为这个数模型自己会算错。列目录同时也是对写入的验证：`a.txt`
就在里面。

**多模态 agent —— 一颗 NPU 上的两个模型**

<img src="docs/media/board-vision.gif" alt="MiniCPM5-1B 与 MiniCPM-4v-0.5B 在同一块 Hi3403 上协同" width="100%">

`描述一下 chart.png` 在 `3.1 ms` 内被路由，交给跑在自己进程里、由作业队列衔接的
MiniCPM-4v-0.5B。描述在提示符行上逐词生长，MiniCPM5-1B 全程可用，`21.4 s` 时答案
自己落下来，用户没有按任何键。它读的那张图是
[`docs/media/vision-demo.png`](docs/media/vision-demo.png)，可以拿描述去对。

`pico-minicpm5` 将固定版本的
[`openbmb/MiniCPM5-1B`](https://huggingface.co/openbmb/MiniCPM5-1B)
转换为可复现的 Hi3403/PICO 三句柄部署：

```text
Hugging Face checkpoint
  → 真实权重的 24 层 ONNX 与词表 head
  → 图级串联并打包 K/V
  → 分别编译 prefill.om、decode.om、head_flat.om
  → 数值门禁、板端验收与 Release
```

生产路线是在编译前组合 ONNX 图，而不是拼接多个 OM 二进制。图编译器统一负责
内存分配、指令调度、TaskInfo 和层间 hidden bridge。

这套三句柄部署旁边还并行跑着第二个模型。MiniCPM-4v-0.5B 负责看图；由于两个模型
各自常驻三个 OM 句柄而 NPU 只有一颗，它们无法轮流跑——因此作为两个独立进程、
由文件系统作业队列衔接，提交一张图不会阻塞对话。该模型的 `decode.om` 声明 53
输入 49 输出，超过本 SDK 的 32 端口上限装不进去，所以每个词都靠在它 200 行的窗口
上追加已生成部分、重跑 prefill 得到。设计、实测与部署见
[一颗 NPU 上的两个模型](docs/MULTIMODAL_VISION.zh-CN.md)。

## 当前状态

`v0.2.1` 为五档 decode 上下文提供 runtime 合同。下表数字测自 **Euler Pi**
（商业 `SS928V100_SDK_V2.0.2.2`）。同一套 `ctx1024` OM 在 **Orange Pi
AIfly**（社区 Pegasus / Jammy）上用**同一条**
`chat.sh --prompt '只回复 PICO_OK' --max-new 8` 过门：token ids 相同、文本
相同、`CHAT_EXIT=0`。两板对照见
[`app/README.zh-CN.md`](app/README.zh-CN.md)。长上下文 OM 仍是
owner-supplied 产物；源码发行不重新分发权重、授权运行库或本地编译模型。

| Profile | 每 token p50 | token/s | prompt 送入 | 状态 |
|---|---:|---:|---:|---|
| ctx1024 | 100.40 ms | **9.96** | 79.49 ms/token | 已验收 |
| ctx4096 | 127.96 ms | **7.81** | 106.28 ms/token | 已验收 |
| ctx8192 | 165.71 ms | **6.03** | 146.82 ms/token（4097-token 门） | 已验收 |
| ctx10240 | 185.78 ms | **5.38** | 166.26 ms/token（4097-token 门） | pending |
| ctx16384 | 242.51 ms | **4.12** | 222.25 ms/token（4097-token 门） | pending |

三档之间只有 `decode.om` 不同。每一档的 position 0 都在同一个冻结的 `ctx1024`
`prefill.om` 上引导，并共享同一个 `head_flat.om`，逐字节相同——这就是混合
prefill 窗口契约。实测三档的 position-0 transformer 时间相差 `0.39 ms`，正是
这份契约在时间上的体现。

各档通过的门：

- `ctx1024`：prefill 与 decode 的公开输出最低 cosine 为 `0.996646` 和
  `0.998023`；生成 token 与官方 checkpoint 的 FP64 oracle 对比 `48/48`；为已验收
  49 句柄基线（`4.89–4.92 token/s`）的 `2.03x`。
- `ctx4096`：position 4095 最低公开输出 cosine `0.990820`，板端尾部与模拟器
  逐字节一致，`48/48` 贪心 token，边界 fail-closed。门禁记录见
  `release/contexts/ctx4096.qualification.json`。
- `ctx8192`：最低公开输出 `0.986076`、greedy 48/48、修正后的“句号 + EOS”精确
  一致，4097-token head-skip、实时内存与 JSONL 门均 PASS。
- `ctx10240`：长 prompt、EOS 与运行门通过，但 greedy 仅 36/48、尾 hidden
  cosine `0.978842`，因此保持 pending。
- `ctx16384`：短 greedy/EOS 与长 prompt 运行门通过，但最佳重标定尾部 hidden/K/V
  仅 `0.957146/0.985295/0.967172`，因此保持 pending。

三档的 EOS 都能干净停止，48 token oracle 也都通过。若以重新推导的 FP64 参考
为准，`ctx8192` 与参考逐 token 一致，而 `ctx1024` 与 `ctx4096` 会早停一个
token、少了一个句号——不构成阻塞，原因见
[严格 EOS 说明](release/contexts/strict-eos-oracle.md)。

视觉 skill 是**板端已验证**而非**已过数值门**：它没有数值 oracle，因为答案是
一句话。Hi3403 端到端实测，1440x900 截图、40 词上限——worker 领取 `1.02 s`、
首词可见 `1.98 s`、`0.52 s`/词平直、完成 `22.56 s`。每词那笔开销是一次完整
prefill，在本 SDK 上降不下来；队列的作用是让它不占用对话。4v 模型文件属
owner-supplied，此处不重新分发。

长 prompt 是短板：token 仍然逐个送入，512 token 的 prompt 在 ctx1024 上约需
`41 s`。能摊薄这笔开销的 fail-closed native-prefill 调度器已经实现了
`S128 -> S32 -> S16 -> strict S1 tail` 策略并逐请求记录决策，但当前只启用
S1——还没有任何宽块通过数值门。详见
[native prefill 契约](docs/NATIVE_PREFILL_SCHEDULER.zh-CN.md)与
[性能板](release/perf/README.md)。

这些数字只对应已记录的 Hi3403 配置，不代表所有 Hi3403 产品配置。上游
checkpoint 宣称的上下文远长于此；本 Release 固定为 1024 的是 prefill 窗口，
不是上下文。

## 直接在板端运行

最短路径请阅读 [`app/README.zh-CN.md`](app/README.zh-CN.md)。当 Release 文件
已经放到板端后，只需：

```bash
cd /opt/pico-minicpm5
./app/chat.sh       # 纯对话 REPL
./app/agent.sh      # 工具调用 Agent
```

`chat.sh` 使用 MiniCPM5 官方无工具 chat template 进入多轮对话 REPL；
`agent.sh` 进入默认 `ctx1024` 的三句柄常驻
Agent，使用 MiniCPM5 官方
`<tools>/<function>/<tool_response>` 协议，内置文件、搜索、git 和需确认的
写入/shell 工具。启动时显示彩色 MiniCPM ASCII pet；模型加载、规划和工具执行
都有状态提示，最终回答逐 token 流式输出。支持 `/help`、`/tools`、
`/think on|off`、`/permissions`、`/context`、`/clear`、`/max N` 和 `/quit`。
Thinking 默认关闭，可用 `./app/agent.sh --thinking` 启动，或在运行中切换而不
重载模型。两个应用复用同一套
三只 OM 和运行时，但入口和默认行为相互独立。
单次运行可使用 `./app/chat.sh --prompt '请用一句话解释什么是神经网络。' --max-new 32`。
显式 `--prompt` 和 `--interactive` 继续保留旧的裸文本续写兼容模式。

一套部署由三个 Release 装配而成，因为模型文件没有变化、也就没有重新上传：

| 来源 | 内容 | 原因 |
|---|---|---|
| [`v0.2.1`](https://github.com/GitBubble/pico-minicpm5/releases/tag/v0.2.1) | 源码包、SBOM、长上下文 runtime/profile 代码 | 仅源码，不重新分发 OM |
| [`v0.2.0`](https://github.com/GitBubble/pico-minicpm5/releases/tag/v0.2.0) | 运行时归档、`SHA256SUMS` | 内含 `app/` 板端应用与执行器 `cef4edb2…` |
| [`v0.1.0`](https://github.com/GitBubble/pico-minicpm5/releases/tag/v0.1.0) | `prefill.om`、`decode.om`、`head_flat.om`、token embedding、tokenizer | 在 `v0.2.0` 中逐字节相同，因此留在原处 |
| [`v0.1.0-ctx-preview`](https://github.com/GitBubble/pico-minicpm5/releases/tag/v0.1.0-ctx-preview) | `decode.ctx4096.om`、`decode.ctx8192.om` | 只有扩展上下文档位才需要 |

运行时要取 `v0.2.0` 的那份。`v0.1.0` 的运行时归档带的是旧执行器，而那个执行器
无法由它自己随附的源码重建；`v0.2.0` 钉的这个可由
[`docs/EXECUTOR_BUILD.zh-CN.md`](docs/EXECUTOR_BUILD.zh-CN.md) 逐字节复现。

```bash
mkdir pico-minicpm5-deployment-v0.2.0
cd pico-minicpm5-deployment-v0.2.0

gh release download v0.2.0 --repo GitBubble/pico-minicpm5 \
  --pattern 'pico-minicpm5-runtime-v0.2.0.tar.gz' --pattern 'SHA256SUMS'
gh release download v0.1.0 --repo GitBubble/pico-minicpm5 \
  --pattern 'prefill.om' --pattern 'decode.om' --pattern 'head_flat.om' \
  --pattern 'token_embedding.f16.bin' --pattern 'tokenizer.json'

sha256sum -c --ignore-missing SHA256SUMS

tar xzf pico-minicpm5-runtime-v0.2.0.tar.gz --strip-components=1
mkdir -p models assets
mv prefill.om decode.om head_flat.om models/
mv token_embedding.f16.bin tokenizer.json assets/
```

校验要在移动之前做：`SHA256SUMS` 记的是刚下载时的文件名，而且它还列了本版的
Python 分发件与 SPDX 文档，这段配方并不下载那几个 —— 所以要加
`--ignore-missing`。

需要 `ctx4096` 时，再补上它的 decode OM，并在启动时选择该 profile。扩展上下文
由它自己那份校验和文件覆盖，不在上面那份里：

```bash
gh release download v0.1.0-ctx-preview --repo GitBubble/pico-minicpm5 \
  --pattern 'decode.ctx4096.om' --pattern 'SHA256SUMS.ctx-preview'
sha256sum -c --ignore-missing SHA256SUMS.ctx-preview
mkdir -p models/ctx4096 && mv decode.ctx4096.om models/ctx4096/decode.om
./app/chat.sh --profile ctx4096
```

然后传到板端：

```bash
tar cf - . | ssh root@BOARD_IP \
  'mkdir -p /opt/pico-minicpm5 && tar xf - -C /opt/pico-minicpm5'
```

拷完之后用哪块板、哪套 SDK、跑哪条拉起脚本，见
[`app/README.zh-CN.md`](app/README.zh-CN.md)（Euler Pi 商业版 vs Orange Pi
AIfly 社区版）。简表：

| 板 | SDK | 拷完之后 |
|---|---|---|
| Euler Pi 2.0 | SS928V100_SDK_V2.0.2.2，Linux 4.19.90 | `install_board.sh` / `prepare_npu.sh` |
| Orange Pi AIfly | Pegasus / Jammy `6.6.86-hi3403` | `prepare_community.sh` + glibc 2.39 sidecar |

## Euler Pi 出厂镜像：先卸 pqp，再加载 SVP NPU

已验收的板端数字来自 Hi3403 / SS928。易百纳 **Euler Pi 2.0** 出厂 Linux
（`load_ss928v100 -i`，由 `/etc/init.d/S90autorun` 调用）会插入 `ot_pqp.ko`。
该模块与 `ot_svp_npu.ko` **不能同时存在**——厂方脚本里写明了这一点——因此
`/dev/svp_npu` 不会出现，三句柄 OM 也无法执行。

这块板登录后应看到的环境（来自 `/etc/firmware_version`）：

| 字段 | 值 |
|---|---|
| 产品 | Euler Pi |
| Chip | SS928V100 |
| SDK | SS928V100_SDK_V2.0.2.2 |
| Hardware | HiEuerPI_V1.2 |
| Software | V2.0 |
| Kernel | 4.19.90 aarch64 |
| 出厂账号 | `root` / `ebaina`（手册《海鸥派快速体验手册》） |
| USB 直连 | 主机 `192.168.137.1/24`，板端可加 `192.168.137.100/24` |

换一块新出厂板时，主机上一条命令即可（USB 网卡已是 `192.168.137.1`，
部署树已装配好）：

```bash
./app/bringup_euler_pi.sh \
  --stage /tmp/pico-minicpm5-board-stage \
  --iface en8 --board-ip 192.168.137.100 --smoke
```

它会发现链路上的板、用 `root` / `ebaina` 登录、加上 `192.168.137.100`、
拷入部署（含 `app/lib`）、卸 pqp / 加载 NPU、必要时装 Python，再跑
`chat.sh` 冒烟。

拷贝完成后也可以只在板端跑安装脚本：卸 `pqp`、加载 NPU、把该步骤挂到开机
（排在 `S90autorun` 之后），并在交互式 SSH 登录时打印上述环境：

```bash
ssh root@BOARD_IP \
  '/opt/pico-minicpm5/app/install_board.sh --usb-ipv4 192.168.137.100/24'
```

只做当次模块切换、不改开机与登录提示：

```bash
ssh root@BOARD_IP /opt/pico-minicpm5/app/prepare_npu.sh
ssh root@BOARD_IP /opt/pico-minicpm5/app/board_env.sh
```

`chat.sh` / `agent.sh` 在 `/dev/svp_npu` 缺失且厂方 `svp_npu` ko 目录存在时
会再调用一次 `prepare_npu.sh`。重启后仍依赖 `install_board.sh` 写入的
`/etc/init.d/S91pico_npu`，否则 `S90autorun` 会再次装上 `ot_pqp`。

## 社区 SDK（Orange Pi AIfly / Pegasus）

两板对照和已测 chat 冒烟数字见
[`app/README.zh-CN.md`](app/README.zh-CN.md)。AIfly 是 Ubuntu 22.04（glibc
**2.35**）；社区 `libsvp_aicpu.so` 要 `fmod@GLIBC_2.38`。Python 继续用系统
libc。只有执行器进程走 `app/glibc239/`（Ubuntu 24.04 `libc6` 2.39）。
`chat.sh` 拉起 `pico_persistent_acl_executor.community`，用该 loader 跑
`community.bin`（板上链好的 Pegasus `libsvp_acl.a` + `libss_mpi.a`）。

图形与推理不能共存。`prepare_community.sh` 停 LightDM，对 `sample_gfbg` 发
SIGTERM（它自己的处理函数会跑 `sample_comm_sys_exit()`）。`kill -9` 和
`rmmod ot_vo` 会挂死板子。把 `BUILD_DESKTOP` 写成 `no`，避免
`orangepi-hardware-optimization` 再拉桌面；此时 `load_hi3403` 必须跳过
`ot_tde` / `ot_vo` / `gfbg` / HDMI，否则 ACL `malloc_fix_addr` 会撞上 MMZ
基址上的 framebuffer。`libpico_mmz_anyaddr.so` 仍会在请求地址低于 zone 时
改写 `IOC_MMB_ALLOC_V3`。

USB IPv4 出厂不固定。主机网卡 `192.168.138.1`：

```bash
./app/configure_orangepi_usb_ipv4.sh --iface en10 --board-ip 192.168.138.10
```

```bash
tar cf - -C /tmp/pico-minicpm5-board-stage . \
  | ssh orangepi@192.168.138.10 'echo orangepi | sudo -S tar xf - -C /opt/pico-minicpm5'

ssh -t orangepi@192.168.138.10 \
  'echo orangepi | sudo -S /opt/pico-minicpm5/app/prepare_community.sh'
ssh -t orangepi@192.168.138.10 \
  'cd /opt/pico-minicpm5 && echo orangepi | sudo -S env TOKENIZERS=/opt/pico-minicpm5/pylib PYTHON=python3 ./app/chat.sh --prompt "只回复 PICO_OK" --max-new 8'
```

不要把这块板指到商业 `app/lib`（`svp_acl_init ret=100000`）。

## Euler Pi 出厂镜像：在主机上装 Python 3

出厂 Linux **没有** `python3`、没有 `pip`、也没有 `opkg`/`apt`。glibc 是
`2.29`，不能把 Ubuntu 的 3.10 deb 直接拷上去。`chat.sh` 需要 CPython 3.10
和 `tokenizers`（词表）；OpenClaw 预览再加 `jinja2`。

在**主机**上跑，不要在板端跑：

```bash
# 部署包已经在 /opt/pico-minicpm5 之后
./app/install_python.sh --board root@192.168.137.100
```

脚本会下载钉死的
`cpython-3.10.21+20260814` aarch64 `install_only_stripped`（glibc ≥ 2.17）
以及 `tokenizers` / `jinja2` / `MarkupSafe` 的 manylinux aarch64 轮子，校验
SHA-256，解到 `/opt/pico-minicpm5/venv`。`chat.sh` 会优先用
`$ROOT/venv/bin/python`。

GitHub / PyPI 慢时（常见于国内网络）：

```bash
PICO_GITHUB_MIRROR=https://ghfast.top \
PICO_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn \
  ./app/install_python.sh --board root@192.168.137.100
```

只在主机上预下载、稍后自己拷：

```bash
./app/install_python.sh --stage /tmp/pico-board-python --skip-upload
tar cf - -C /tmp/pico-board-python venv \
  | ssh root@192.168.137.100 'tar xf - -C /opt/pico-minicpm5'
```

板端自检：

```bash
ssh root@192.168.137.100 \
  '/opt/pico-minicpm5/venv/bin/python -c "import tokenizers,jinja2; print(tokenizers.__version__)"'
```

不要在板端 `apt install python3`：这套 rootfs 不是 Debian。不要用要求
glibc 2.34+ 的 `manylinux_2_34` 轮子。

## Euler Pi 出厂镜像：随包交付的 SVP ACL 运行库

`chat.sh` 拉起的执行器链接的是 `libsvp_acl.so`，不是厂方 `/opt/lib/npu` 里的
`libascendcl.so`。这四只库已经放在部署包的 `app/lib/`，来源是
`SS928V100_SDK_V2.0.2.2`。把整个目录拷到板上即可，不必再去翻 SDK：

| 文件 | 作用 |
|---|---|
| `app/lib/libsvp_acl.so` | SVP ACL |
| `app/lib/libsvp_aicpu.so` | AICPU |
| `app/lib/libprotobuf-c.so.1` | protobuf-c |
| `app/lib/libsecurec.so` | 边界检查 |

`chat.sh` 优先使用 `$APP/lib`。校验：

```bash
ssh root@192.168.137.100 \
  'cd /opt/pico-minicpm5/app/lib && sha256sum -c SHA256SUMS'
```

只有在你要换成另一棵 SDK 树时才需要：

```bash
./app/install_runtime_lib.sh --sdk-root /path/to/SS928V100_SDK_V2.0.2.2
```

runtime 包在 `app/bin/` 提供 AArch64 executor，源码与 Makefile 在
`app/native/`。`app/lib/` 是板端加载 OM 所需的运行库，不是 ATC/DDK。

## 直接使用与 OpenClaw 预览

已发布的 `ctx1024` profile **不**满足 OpenClaw 对本地模型 4096 token 上下文
下限的要求，不得宣传为 OpenClaw-ready 发行包。已经另行部署了兼容服务的
用户可以参考详细中文指南。当前唯一成文的 native JSONL 路径是非生产的 C4096
split-runner 开发预览；C8192 native OM 到 OpenClaw 的链路尚未闭环：

- [MiniCPM5 服务接入 OpenClaw：普通用户使用指南（预览；当前无公开 OpenClaw-ready Asset）](docs/OPENCLAW_USAGE.zh-CN.md)

指南从安全的纯文字路径开始，使用隔离的 OpenClaw profile，把未鉴权的模型端点
保持在回环地址，并明确记录剩余的 native-OM 与工具调用发布阻塞项。

## 从源码构建

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[hub,onnx,reference,dev]'

pico-minicpm5 model fetch --local-dir work/model
pico-minicpm5 model verify --model-dir work/model
# 导出与 OM 并列的两个运行期资产。仅在从源码整树构建时需要：这两个文件同样
# 发布在 v0.1.0 上，前面「部署预编译 Hi3403 demo」一节直接下载即可，完全不必
# 下 2 GB 的 checkpoint。两条路得到的字节相同，即 MODEL_PROVENANCE.zh-CN.md
# 钉住的 tokenizer.json 3e065a55...、token_embedding.f16.bin 5a93b589...，
# 并由 SHA256SUMS 校验。
pico-minicpm5 assets --model-dir work/model --out work/deploy/assets
pico-minicpm5 reference capture --model-dir work/model --out work/reference --context 1024
pico-minicpm5 reference calibrate --reference work/reference --family decode --out work/calibration/decode
pico-minicpm5 reference calibrate --reference work/reference --family prefill --out work/calibration/prefill
pico-minicpm5 onnx export-layers --model-dir work/model --out work/onnx/layers --context 1024
pico-minicpm5 onnx export-head --model-dir work/model --out work/onnx/head/model.onnx
```

随后分别组合 decode/prefill 的 24 层图，并使用本地合法安装的 ATC/DDK 与
`libsvp_custom.so` 编译三只 OM。完整命令、runtime capture、score、head bridge
和 qualification 流程见 [`docs/PIPELINE.zh-CN.md`](docs/PIPELINE.zh-CN.md)。

## 发布边界

源码仓库包含 Python 包、配置、schema、测试、文档，以及板端执行器所需的
`app/lib/` SVP ACL 运行库。模型权重、ONNX external data、OM、token embedding、
ATC/DDK/libinstsim、`libsvp_custom.so` 和私有板端信息不会进入源码归档。预编译
的模型派生产物通过独立 Release asset 发布，并记录来源、大小与 SHA-256。

更多中文文档：

- [Agent 路由与运行时 Context Profile 设计](docs/AGENT_ROUTING_AND_CONTEXT_PROFILES.zh-CN.md)
- [Native 多 Token Prefill 调度契约](docs/NATIVE_PREFILL_SCHEDULER.zh-CN.md)
- [一颗 NPU 上的两个模型：视觉 skill](docs/MULTIMODAL_VISION.zh-CN.md)
- [量化契约](docs/QUANTIZATION_CONTRACT.zh-CN.md)
- [端到端流水线](docs/PIPELINE.zh-CN.md)
- [OM 图级组合契约](docs/OM_COMPOSITION.zh-CN.md)
- [验证阶梯](docs/VALIDATION.zh-CN.md)
- [SDK 环境](docs/SDK_SETUP.zh-CN.md)
- [发布策略](docs/RELEASE.zh-CN.md)
- [Hi3403 验收](docs/Hi3403_ACCEPTANCE.zh-CN.md)
- Euler Pi 出厂镜像：见上文「Euler Pi 出厂镜像：先卸 pqp，再加载 SVP NPU」

开发检查：

```bash
pytest
pico-minicpm5 doctor
pico-minicpm5 release source --check-only
```
