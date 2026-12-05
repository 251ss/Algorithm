# Task 4：单文件 Rust QAIA 译码器验收

验收日期：2026 年 11 月 28 日。环境：Windows x86-64、Intel Core Ultra 7 270K Plus，`rustc 1.98.1 (48a229cea 2026-09-01)`，Python 3.12.13，PyTorch 2.11.0+cu128（对齐仅使用 CPU，AVX2，4 个线程，启用 `torch.use_deterministic_algorithms(True)`）。未运行 37 组公开数据，未进行 Git commit/push 或比赛平台提交。

## 1. 源码、权重与编译

- 提交文件只有 `submission/main.rs`，无外部 crate、`include!` 或运行时权重文件依赖。维护源为 `src/qaia_decoder.rs`，由 `src/export_rust.py` 从 `weights/params.json` 生成单文件。
- 逐配置、逐字段比对 generated `u32` 与 Python `float32` 位视图，**10,248 / 10,248 位模式相同**。重复导出文件 SHA-256 不变。
- `rustc --edition=2024 -O submission/main.rs -o submission/main.exe` 实测退出码 0、无诊断输出；额外的 `-Dwarnings` 编译也通过。源码 **149,217 字节**，小于 524,288。SHA-256：`838E91B47A53FDA00EFDD7EF57FBA9E5B02EED28B05C472F42C7BC8B80957EE8`。

```text
submission/main.rs: 149217 bytes; 12 x 854 float32 values
embedded float32 bits: 10248/10248; source: 149217 bytes
rustc --edition=2024 -O submission/main.rs -o submission/main.exe: exit 0
```

实现固定为 50 步节点态 `DULQALogBarrier`，每码字 6 条独立轨迹，按式(1)最小能量选择，等能量取最小下标；不含 BP、Min-Sum、Bit-Flip 或任何码字修补。`xorshift64` 全局流号为 `b*5+(s-1)`，各流两次预热后先生成全部位置噪声、再生成全部动量噪声。`H` 按动态 CSR 存储，校验贡献按行号、行内列号升序累加；系数按步预计算，不在步循环内调用 `exp`/`powf`。列重幂按 Python 参考等价的 `exp(-gamma * log(d))` 顺序计算，而不是改用舍入行为可能不同的 `powf`。热循环内侧为定长 8 lane（6 条真实轨迹 + 2 lane 填充），码字分块使用至多 8 个工作线程；无需额外目标架构编译选项。相同优化选项的汇编中查到 `mulps`、`addps`、`divps`、`sqrtps` 指令。

## 2. 样例及回退

题面 Sample 1（`14 7 1 6.0`）以 LF、CRLF 两种输入形式测试，均严格输出一行：

```text
1 1 1 1 1 1 1 0 0 0 0 0 0 0
```

另一个使用 `synth_data` 编码及生成 16-QAM/AWGN LLR 的边界用例 `(N,K,B)=(20,13,16)` 验证未知码率最近配置 `(648,432)`，包含行重 0、1、10 与零列重，320 个输出位与 Python 参考相同；不带尾部 `G` 也可正常结束。`src.test_export_rust` 的 3 项、既有 `src.test_qaia_infer` 的 3 项均通过。

## 3. 合成数据：Python CPU / Rust 逐位对齐

所有 LLR 由 `synth_data.sample_batch` 生成后以 6 位小数写入测试输入，Rust 与 `qaia_infer.decode(..., S=6)` 读取同一份序列化 LLR。全码字 `B×N` 参与一致率统计，前 `K` 位参与 BER 与式(8)得分。下表 BER 和得分是 Python/Rust **共同值**；各行 `Rust − Python` 的 BER 差与得分差均为 `+0`。

| 样本 | N / K / B | R | SNR (dB) | Seed | 行重 | 不一致比特 / 比较比特 | 信息位错误数 | BER | 式(8)得分 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| synth1 | 648 / 324 / 96 | 1/2 | 6.7 | 4101 | 7（规则） | 0 / 62,208 | 583 | 0.0187435699588 | 17.271476884872 |
| synth2 | 1296 / 864 / 96 | 2/3 | 9.2 | 4102 | 5–9（非正则） | 0 / 124,416 | 1,154 | 0.0139130015432 | 18.565791666987 |
| synth3 | 1944 / 1458 / 96 | 3/4 | 11.3 | 4103 | 7（规则） | 0 / 186,624 | 791 | 0.00565129172382 | 22.478522735238 |
| synth4 | 3888 / 2592 / 96 | 2/3 | 9.8 | 4104 | 5–9（非正则） | 0 / 373,248 | 1,328 | 0.00533693415638 | 22.727081552061 |
| synth_max | 3888 / 1944 / 500 | 1/2 | 6.7 | 4105 | 5–9（非正则） | 0 / 1,944,000 | 2,921 | 0.00300514403292 | 25.221347079527 |

五组均为 **100%**，合计 **2,690,496** 位无差异。四个对齐样本的式(8)总分为 `81.042872839159/81.042872839159`，差 `+0`。以下为 `eval.py --cmd submission\main.exe --input … --ans …` 四次独立运行输出的表头及数据行（Windows 路径写法）；均成功退出：

```text
Case        N    K   B   SNR          BER    Score   Time(s)  <120s
synth1    648  324  96   6.7 1.874357e-02  17.2715    0.0382    YES
synth2   1296  864  96   9.2 1.391300e-02  18.5658    0.0418    YES
synth3   1944 1458  96  11.3 5.651292e-03  22.4785    0.0469    YES
synth4   3888 2592  96   9.8 5.336934e-03  22.7271    0.0851    YES
```

## 4. 最大规模端到端性能

每次启动新进程，用真实管道送入完整 **48,832,162 字节**（含密集 `G`），回收 **3,888,000 字节**输出；独立写端须成功写满全部输入，不吞掉 `BrokenPipeError`。耗时包含进程启动、输入读取与排空、译码和输出，不含 Python 合成数据创建、输出解析或 CPU 参考推理。峰值是 Windows `GetProcessMemoryInfo` 给出的 Rust 子进程 `PeakWorkingSetSize`，不含 Python 测试器。三次输出字节完全一致。

```text
pipe run 1: wall=0.292070s peak_working_set=23379968 B (22.297 MiB) stdin=48832162 B stdout=3888000 B
pipe run 2: wall=0.286296s peak_working_set=23437312 B (22.352 MiB) stdin=48832162 B stdout=3888000 B
pipe run 3: wall=0.315236s peak_working_set=23400448 B (22.316 MiB) stdin=48832162 B stdout=3888000 B
```

三次均低于本机目标 5 s / 64 MiB 及题面红线 120 s / 1024 MiB。以上是当前本机合成实例的验收，不代表所有输入/平台的中间浮点状态逐位相同，也不是正式平台性能或公开/隐藏数据得分。

## 5. 复跑与保护文件

在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -B src/export_rust.py
rustc --edition=2024 -O submission/main.rs -o submission/main.exe
.\.venv\Scripts\python.exe -B -m unittest src.test_export_rust -v
.\.venv\Scripts\python.exe -B -u src/verify_task4.py
```

最后一条可用 `--only small` 或 `--only max` 分开运行。在项目目录内建立的临时 `.in`/`.ans` 均已清理；测试器没有使用公开数据。四份保护文件前后 SHA-256 校验一致：

```text
D217FC111F148D0393B14EBBB72D01CEE36AC8FC1005E534E6AEC33C9AD347E8  publish.in
BA52763CC60F3ED6F5A4F3E52A5FC7274BDF735F03E362EC28BEF777B863AC6F  publish.ans
582F72EB9ACC6AEC7FDA204067AE5C691F0F471B43B6A50776B377C967063907  publish_20261125.zip
93E0A3E7C2EFAE2AC673967308532B51A943CA4BBAFC7DE6A28EB5493E0FE033  weights/params.json
```
