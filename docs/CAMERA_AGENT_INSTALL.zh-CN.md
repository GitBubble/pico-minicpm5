# Camera agent：安装、校验与板端 dry-run

[English](CAMERA_AGENT_INSTALL.md) · 中文

这是 LiteLM-M / MiniCPM5-1B 摄像头微调模型的开发交付，不是原版模型包。
当前发布仍在准备；完整测试状态见 [camera README](../README.zh-CN.md)。
即使文件校验和进程运行成功，精度、原文一致、工具 schema 和动作安全仍是不同判定。
应用始终不执行摄像头动作。

五个模型／证据包不含 app checkout、Python、executor 或 SDK。需要同版本源码，
以及目标板已有的兼容环境。源码 checkout 的 `app/bin/` 已跟踪本轮使用的商业 SDK
executor，下面先校验其 SHA 再使用；SDK 库仍由用户提供。
不要使用 stock `chat.sh` 自动选择原版模型。
下面命令在同一个 POSIX shell 中顺序执行；`set -eu` 使下载、checkout 和 checksum
失败立即停止。不要忽略失败的退出码或直接跳到后续步骤。

## 1. 主机下载并检查完整交付

拟发布 tag 为 `camera-agent-20260906-r1`。Release 真正发布前，下载命令应失败，
不得换用一个旧的 stock tag。发布后，该 tag 与 `camera_agent` 的交付 commit 一致。

```sh
set -eu
CAMERA_RELEASE_TAG=camera-agent-20260906-r1
CAMERA_WORK="$(pwd)/camera-agent-delivery"
mkdir "$CAMERA_WORK"
cd "$CAMERA_WORK"

git clone --branch "$CAMERA_RELEASE_TAG" --single-branch \
  https://github.com/GitBubble/pico-minicpm5.git app-source
git -C app-source rev-parse HEAD

mkdir downloads payload
gh release download "$CAMERA_RELEASE_TAG" --repo GitBubble/pico-minicpm5 \
  --dir downloads --pattern 'camera-agent-*.tar' --pattern SHA256SUMS
cd downloads
sha256sum -c SHA256SUMS
cd ..

tar -xf downloads/camera-agent-common.tar -C payload
tar -xf downloads/camera-agent-decode-ctx8192.tar -C payload
tar -xf downloads/camera-agent-decode-ctx10240.tar -C payload
tar -xf downloads/camera-agent-decode-ctx16384.tar -C payload
tar -xf downloads/camera-agent-evidence.tar -C payload
python3 payload/validate_manifest.py --manifest payload/manifest.json --check-only
```

macOS 将 `sha256sum -c SHA256SUMS` 换成 `shasum -a 256 -c SHA256SUMS`。
`gh` 仅用于下载，不需要操作浏览器。模型与共享资产合计超过 3 GB；同时保留未压缩
tar 和解压目录需要额外同量空间。先在磁盘充足的主机完成全量检查。

`--check-only` 接受如实记录的未达标结果，只检查文件和报告约束；它不执行推理，
也不独立复算原始 logits。去掉该参数才要求三档全部通过 v3 发布门（每档在目标板
**捕获一次**并经独立原始审计；该次捕获 365 个强制 top-1 决策中至少 362 个与
HF CPU FP32 golden 一致；cosine 与自由文本一致性仅报告）；如实交付的未达标结果
必须使该命令失败。不能通过修改 `qualified`、各档 `forced_top1_agreement_count`、
`capture_board`、`capture_boot_id`、golden 或 SHA 来绕过，也不能删除或改写门记录
中的 `single_capture_sampling_caveat` 块——校验器要求该块逐字存在。

**引用计数前先读这条 caveat。** 目标板已被表征为非确定性（见交付证据中的已知
问题）。每档只捕获一次是 2026-09-08 的用户裁定，因此每档的
`forced_top1_agreement_count` 是一台逐步决策会在重跑间变化的设备上的**一次采样**，
不是可复现的数字。校验器在每次判定结果中都会一并打印该 caveat 块。

阅读 `payload/evidence/OUTPUT_COMPARISON.md` 可查看全部 11 条原始输入、CPU golden
及三档 OM 自由输出。XML 保留原样，不做修复。原始完整 logits 留作单独证据；
公开的 `provenance.json` 只提供其 SHA/bytes 引用，不包含这些大型原始文件。

## 2. 只向板端部署所选 context

完整包包含：

```text
payload/
  shared/{prefill.om,head_flat.om,token_embedding.f16.bin,tokenizer.json,chat_template.jinja,assets.json}
  models/ctx8192/decode.om
  models/ctx10240/decode.om
  models/ctx16384/decode.om
  evidence/ctxC/{comparison.json,independent-audit.json,provenance.json,conversion.json,artifact-paths.json}
  evidence/OUTPUT_COMPARISON.md
  manifest.json
  cpu_short_prompt_golden.json
  validate_manifest.py
  validation.json
```

小容量板只需 `app-source/`、`payload/shared/`、所选 `payload/models/ctxC/`
和 `payload/evidence/ctxC/`，保持目录结构。单档部署不满足要求三档文件齐全的
release manifest 检查，但下一节的 deployment admission 会验证所选七个角色。
每次只加载一个 decode，加同一份 prefill1024 和 head，不同时加载三个 decode。

**v3 认证轮次**（每档一次捕获，2026-09-08）的目标板是 **Orange Pi AI Fly（Hi3403 /
SS928V100，内核 `6.6.86-hi3403`，Pegasus 社区运行时）**，machine_id `a3855d88…`、
hostname `orangepiaifly`、设备树型号 `Orange Pi Ai Fly eMMC`。发布证据与校验器的
目标板绑定只指该板；其他板、内核或运行时不因此获得资格。

*历史记录（2026-09-06，已不再作为认证证据）：*早期 strict11 捕获环境为 EulerPi-A /
SS928V100 / Linux 4.19.90 商业 SDK。该批捕获仅作跨板参照读数保留（按 v2 口径
357/365、360/365），永远不作为发布证据。

需要 Python 3.10+、兼容的 `tokenizers`、Jinja2 及 MarkupSafe；两轮均使用
tokenizers 0.23.1、Jinja2 3.1.6。预装匹配板端 Python ABI/glibc 的包；
运行此 CLI 不需要 PyTorch、Transformers、ONNX 或 ATC。

下面在板端执行，`app-source/` 和 `payload/` 是已复制的目录。两个库目录必须换成
板上已有的真实路径；executor 默认使用 checkout 内的已测文件。这里不安装、卸载、
覆盖驱动或 SDK。

```sh
set -eu
CAMERA_APP="$(pwd)/app-source"
CAMERA_DEPLOYMENT="$(pwd)/payload"
CAMERA_PYTHON=python3
CAMERA_CONTEXT=8192
CAMERA_EXECUTOR="$CAMERA_APP/app/bin/pico_persistent_acl_executor.aarch64"
CAMERA_SVP_LIB_DIR='/absolute/path/to/existing/svp_npu'
CAMERA_BASE_LIB_DIR='/absolute/path/to/existing/base-library-directory'

"$CAMERA_PYTHON" -c 'import sys,tokenizers,jinja2; assert sys.version_info >= (3,10); print(tokenizers.__version__,jinja2.__version__)'
test -c /dev/svp_npu
test -x "$CAMERA_EXECUTOR"
test -r "$CAMERA_SVP_LIB_DIR/libsvp_acl.so"
test -r "$CAMERA_SVP_LIB_DIR/libsvp_aicpu.so"
test -r "$CAMERA_SVP_LIB_DIR/libprotobuf-c.so.1"
test -r "$CAMERA_BASE_LIB_DIR/libsecurec.so"
printf '%s  %s\n' \
  cef4edb2ca71a3fd3b2f7ef9612d8090fb25fe95a19c465cd312383cf76a0374 \
  "$CAMERA_EXECUTOR" | sha256sum -c -
```

`cef4…` 是已测 executor 身份，不能静默替换。需自行构建时参阅
[executor 构建说明](EXECUTOR_BUILD.md)，新二进制身份必须重新验收，不能沿用本轮资格。
如果 Python 包在单独目录，先配置
`PYTHONPATH` 再检查导入；该环境值也会被封存。`test -c` 只证明设备节点存在。
必须另行保证 NPU 独占及足够 MMZ：没有视觉 worker、其他推理或系统服务竞争。
camera CLI 不接管实验室共享锁、不自动停止其他任务，也不验证 MMZ 恢复。

## 3. 在板端封存真实部署

使用包内现成的 `artifact-paths.json`，不要照自定义布局示例手写映射或填造 SHA。
封存命令只哈希，不启动 NPU。manifest 绑定模型、源码、executor、四个显式库及
三个环境变量，不代表完整系统依赖闭包。换机器、路径、context 或环境必须重新封存。

```sh
CAMERA_SVP_LIB_DIR="$(realpath "$CAMERA_SVP_LIB_DIR")"
CAMERA_BASE_LIB_DIR="$(realpath "$CAMERA_BASE_LIB_DIR")"
export LD_LIBRARY_PATH="$CAMERA_BASE_LIB_DIR:$CAMERA_SVP_LIB_DIR"
unset LD_PRELOAD

mkdir "$CAMERA_DEPLOYMENT/local"
CAMERA_MANIFEST="$CAMERA_DEPLOYMENT/local/ctx${CAMERA_CONTEXT}-deployment.json"
"$CAMERA_PYTHON" "$CAMERA_APP/app/camera/seal_manifest.py" \
  --deployment-root "$CAMERA_DEPLOYMENT" \
  --context "$CAMERA_CONTEXT" --prefill-context 1024 \
  --artifact-paths "$CAMERA_DEPLOYMENT/evidence/ctx${CAMERA_CONTEXT}/artifact-paths.json" \
  --executor "$CAMERA_EXECUTOR" \
  --library "$CAMERA_SVP_LIB_DIR/libsvp_acl.so" \
  --library "$CAMERA_SVP_LIB_DIR/libsvp_aicpu.so" \
  --library "$CAMERA_SVP_LIB_DIR/libprotobuf-c.so.1" \
  --library "$CAMERA_BASE_LIB_DIR/libsecurec.so" \
  --output "$CAMERA_MANIFEST"

CAMERA_MANIFEST_SHA256="$("$CAMERA_PYTHON" -c \
  'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' \
  "$CAMERA_MANIFEST")"
```

成功状态 `SEALED_FILES_NOT_QUALIFICATION` 不代表精度通过。已有 manifest 会被拒绝
覆盖；`local/` 只创建一次，切换下一档无需再 `mkdir`。部署 manifest 含本机路径，
不要上传公共 Git。保持源码及模型、库、环境不变后再执行。

## 4. 真正推理一次，动作仍为 dry-run

```sh
"$CAMERA_PYTHON" "$CAMERA_APP/app/camera/camera_agent.py" \
  --manifest "$CAMERA_MANIFEST" --manifest-sha256 "$CAMERA_MANIFEST_SHA256" \
  --deployment-root "$CAMERA_DEPLOYMENT" --context "$CAMERA_CONTEXT" \
  --prompt '摄像头左转' --max-new-tokens 128
```

它使用原生 resident KV、decode、head 和 ARGMAX，不是 Mock。会话关闭且文件身份
退出检查通过后，stdout 输出一个 JSON；诊断走 stderr。`raw` 是原文、IDs 和结束原因，
`parsed.status` 是独立 XML/schema 检查，`dry_run.hardware_dispatches` 始终为 0。
`REJECTED` 不等于模型没有生成；schema 合法也不等于用户意图正确或动作安全。

预期 11 条参考提示词中多数返回 `REJECTED`：模型输出与应用随附的 2026-09-04
工具契约已知不匹配（11 条 HF golden 输出中 10 条本身就违反该 schema），
`REJECTED` 是 fail-closed 过滤器的安全、预期结果，不是 OM 或部署故障。这些输出
是否符合客户训练时的工具契约尚不可知；见 `release/camera_agent/README.md`
中向客户的问题。

切到 10240 或 16384 时，更换 `CAMERA_CONTEXT`、准备对应 decode/evidence、重设
`CAMERA_MANIFEST` 并生成新的 manifest/SHA；shared 和 prefill_context=1024 不变。
本 CLI 没有 HTTP camera 服务、自动工具循环或摄像头硬件执行模式。

## 测试范围

camera11 是 822–826-token 的短提示词，不是 8K/10K/16K 原生历史。严格报告分别测
自由生成、原始 CPU 强制前缀全部 365 步的完整词表 cosine，以及同前缀自由步骤。
分叉后的不同前缀不作数值对照。v3 发布门只对每档那一次已审计捕获的 365 个强制前缀
设备 top-1 决策设阈值（至少 362 个与 golden 贪心 token 一致）；cosine 与自由文本
一致性仅报告。该计数是一台被表征为非确定性的板子上的一次采样，不是可复现的数字。
合成非零 KV 的 C−1 运行检查不证明真实长历史精度。

最终交付 CLI smoke 的状态将在完整三档审计和实际执行后写入交付证据。已测 strict
observer 流程不能代替用户 CLI，也不声称已经从发布归档解压或在板上 Git clone。
