# 21 SM90（Hopper）与 SM120（Blackwell）微架构实测差异及新架构扩展指南

> 语言：**中文** | [English](21-sm90-vs-sm120-and-extending.md) | [目录首页](README.zh.md)
>
> **本章目标**：系统梳理 AIKET 在 NVIDIA H100/H20（SM90）与 RTX 6000D（SM120）真卡上实证发现的六大编码、ABI、微架构冒险与工具链差异，理解为什么「`nvdisasm` 能反汇编通过 ≠ 真卡能安全跑通」，并掌握把 AIKET 扩展到下一代架构（如 SM100 / Blackwell B200）的 6 步验证清单。
>
> **对应源码与笔记**：[aiket/isa/arch.py](../../aiket/isa/arch.py)、[aiket/isa/emit.py](../../aiket/isa/emit.py)、[docs/isa_notes/sm90.md](../isa_notes/sm90.md)、[docs/isa_notes/sm120.md](../isa_notes/sm120.md)

---

## 21.1 同样是 128-bit SASS，SM90 到 SM120 到底变了什么、没变什么？

好消息是：SM90（Hopper）与 SM120（Blackwell 消费/工作站级）在底层二进制结构上高度一脉相承——**21-bit OPEX 控制字布局（bits `105..125`）、绝大多数标量/访存/分支编码（`CS2R`、`LEA`、`STG.E [RZ.U32+UR]`、`BRA`、`BSSY`、`WARPSYNC`）、以及末尾 2 个保留 GPR 规则完全一致**。

但坏消息是：**SM90 与 SM120 之间存在六类必须精确处理的编码、ABI、微架构与工具链差异，其中几类微架构写/读屏障冒险在 `nvdisasm` 反汇编里完全不可见，一旦遗漏就可能触发 `CUDA_ERROR_ILLEGAL_ADDRESS` 或在部分 warp 上静默写脏数据！**

---

## 21.2 六大 SM90 vs SM120 实证差异全景表

对照 [docs/isa_notes/sm90.md](../isa_notes/sm90.md) 与 [docs/isa_notes/sm120.md](../isa_notes/sm120.md)，全部真卡踩坑浓缩如下：

| 类别 | SM90（H100 / H20） | SM120（RTX 6000D） | 忽略后的真实后果 |
| :--- | :--- | :--- | :--- |
| **1. 统一常量加载指令** | `ULDC`（`0x7AB9`），`(off >> 2) << 40` | **`LDCU`**（`0x77AC`），`(off >> 2) << 39` + `0xFF << 24` | SM120 发 `ULDC` 会被解码器拒收；沿用 SM90 的 `<< 40` 会错位，漏写 `off >> 2` 则会把常量偏移乘 4 |
| **2. `URZ` 与统一寄存器空间** | `UR0..UR62`，**`URZ = 63`（`0x3F`）** | 可编码 `UR0..UR254`（实测 `ptxas` 曾用到 `UR63..UR69`），**`URZ = 255`（`0xFF`）** | SM120 的 `UIADD3` 若仍填 `0x3F` 会被解成 **`UR63`**，把垃圾值加进游标 |
| **3. `ELECT` 编码** | `lo=...3F3F782F`, `hi=0x08000100\|(Pd<<17)` | `lo=...00FF782F`, `hi=0x03800000\|(Pd<<17)` | 选主谓词错误，导致多写或漏写 |
| **4. `c[0x0]` 网格维度偏移** | `blockDim = 0x00..0x08`, `gridDim = 0x0C..0x14` | **`blockDim = 0x360..0x368`, `gridDim = 0x370..0x378`**，参数起于 `0x380`（注：`ArchSpec.c0_dim_offsets` 仅存 `INIT` 所需的 `blockDim.xyz` 与 `gridDim.xy`） | 用 SM90 偏移会在 SM120 算出错误的 `global_warp_id`，静默踩踏 slab |
| **5. 工具链边界（CUDA 13.2 `nvdisasm`）** | `UGPR` 生命表覆盖全部 `UR0..UR62` | ① `nvdisasm` 生命表截断在 **`UR62`**；<br>② 含 `REGCOUNT=255` 内核时 `--print-life-ranges` 报 `Invalid register count: 255` | ① 持久 UR 对仅用 `UR0..UR61`（`UR62` 可作单寄存器 `INIT` 临时量）；当 SM120 `UGPR` 表存在且末列 `<= 62` 时，`operands.py` 将 `UR63+` 显式操作数保守回填进读写集；<br>② `pipeline.py` 先带 `--cuda-function-index` 隔离 `<255` 目标核（报错时另保留一次不带该参数的重试），但目标自身 `REGCOUNT=255` 时仍受工具限制 |
| **6. ELF 元数据与指令族** | 无 Mercury 节；异步张量用 `HGMMA`/`QGMMA`（`gsb0`） | 含 `.nv.capmerc.*`/`.nv.merc.*`（驱动运行仍以 `.text` 为准）、标量属性 `0x4A`；warp 级块缩放 FP8/FP4 用 **`QMMA`**（走普通 scoreboard，非 `gsb0`）；支持 `BRA.U !UP0` | `elf.py` 注册 `0x4A` 并原样保留 Mercury 节；`hazards.py` 将 `QMMA` 归入普通记分牌族 |

---

## 21.3 最隐蔽的三大「`nvdisasm` 看不见的真卡微架构冒险」

下面三条硬件冒险全都是在 RTX 6000D（156 SM，单次压测覆盖 **62,400 个 warp 样本**；注：SM120 每 SM 最多同时驻留 48 个 warp，全卡瞬时驻留上限为 `7,488` warps）隔离测试里抓出来的——**它们的反汇编 100% 合法，但会在真卡执行期暴露**：

### 冒险 A：`LDCU` 写屏障布防延迟（`pointer_load_stall = 6`）
- **现象**：在 SM120 硅片上，如果 `LDCU.64 UR10, c[0x0][0x388] (write_barrier=0)` 只设 `stall = 1`，紧接着下一条指令（间隔仅 1 周期）就用 `wait_mask = 1` 去等 `SB0`，**硬件来不及把 `SB0` 布防完成，`wait_mask` 直接放行**！结果 `UIMAD.WIDE.U32` 读到旧的 `UR10`，解引用指针立刻触发 `CUDA_ERROR_ILLEGAL_ADDRESS`！
- **实证与代码不变量**：5 组隔离硅片实验证明，只要 `LDCU(wb=k)` 到第一条等待 `wait_mask & (1<<k)` 的消费者之间间隔 **`>= 6` 个 stall 周期**，5/5 全通；于是 `ArchSpec(120)` 设定 `pointer_load_stall = 6`、`dim_load_stall = 2`（配合 `S2R` 的 `stall=4`，合计 `2+4=6` 周期）。

### 冒险 B：`STG` 读屏障对统一数据通路 `UIADD3.64` 的布防竞态（`stg_wait_stall = 4`）
- **现象**：在 SM120 `m2c_kernel` 隔离样本（覆盖 `62,400` warp）中，5 指令极简探针里 `@P STG.E [RZ.U32+UR], Rval (read_barrier=sb)` 紧挨着统一数据通路指令 `UIADD3.64 (wait_mask=1<<sb)`，当 `STG` 设 `stall = 1` 时出现 **`640 / 62,400`（约 1%）** 槽位损坏（后续 `CS2R` 提前覆写了尚未被 LSU 抓走的源寄存器）。
- **实证与代码不变量**：在同批 SM120 隔离实验中，`stall = 2` 与 `stall = 4` 均达到 **`0 / 62,400`**；当前代码在 SM90 与 SM120 的 `ArchSpec` 中均保守配置 `stg_wait_stall = 4`，不增加指令条数。

### 冒险 C：无写屏障的死加载 `LDC R1, c[0x0][0x37c]`
- **现象**：在 SM120 隔离样本中观察到 `nvcc` 在内核序言发射从未被读过的 `LDC R1, c[0x0][0x37c]`（栈指针 `0x00fffc00`）且 `write_barrier = 7`；常量缓存未命中时（该样本中约 `0.25%` 的 warp），异步返回的数据会砸毁中途借用 `R1` 的探针寄存器。该风险机理同样适用于 SM90。
- **代码不变量**：[第 11 章](11-opex-scoreboard-and-wgmma-hazards.zh.md) 的 `_unbarriered_async_writes()` 前向锁定所有未设写屏障的异步加载目的寄存器，**直到遇到一条无谓词的原指令读取该寄存器为止**；SM120 实测错误率清零至 `0 / 62,400`。

> **顺带一提 SM120 的惊喜实证**：虽然 `nvcc -arch=sm_120` 自己生成的全局写全用的是 `STG.E desc[URx][R.64]`，但真卡测试证实 SM120 硬件**依然原生支持无描述符的 `@P STG.E[.64] [RZ.U32+URbase+offset], Rval`**（零额外 GPR，且 `max_err = 0.0`）！这让 Standalone 探针在 SM120 上同样保住了静态 `+0 GPR` 极限。

---

## 21.4 向下一代架构（如 SM100 / Blackwell B200）扩展的 6 步验证清单

如果你准备把 AIKET 移植到一台全新的 GPU 架构（例如 `sm_100`），**绝不能只改一行 `SUPPORTED_ARCHS` 就宣称支持**。按 [docs/isa_notes/README.md](../isa_notes/README.md) 的工程规程，必须逐项完成下面 6 步并在 `docs/isa_notes/sm<N>.md` 留档：

1. **编译最小探针核核对 `c[0x0]` 与 ELF ABI**：写一个把 `blockDim`/`gridDim` 和首个参数写进输出数组的小核，用 `nvcc -arch=sm_N` 编译并 `nvdisasm -c`，确认 `e_flags` 编码、`c0_dim_offsets`、新增 `EIATTR` 种类（scalar / PC / structured）以及是否支持 `KPARAM_INFO` 追加；
2. **逐一往返核对全部 19 个 `emit.py` 编码器与 `INIT` 路径**：重点验证 `ULDC`/`LDCU`、`URZ` 编号、`ELECT`、以及 `@P STG.E [RZ.U32+UR]` 在 `nvdisasm -b SM<N> -c` 下正确解码，并在真卡上端到端验证 `INIT`（含 3D Grid 如 `(4,3,2) × (64,2,1)` 唯一 slab 索引与 header 写出）；
3. **验证控制流重定位、7/7 谓词借用与 `ring` 回绕**：测试 `BRA`/`BSSY`/`BRX`/`CALL.REL`/`RET.REL` 位移公式，以及真卡上全 7 谓词存活时的 `SEL`/`ISETP` 保存还原与 `ring` 模式 3 指令回绕；
4. **实测硬件尾保留 GPR 与 `nvdisasm` 工具链上限**：在 `regs=240`/`255` 生产核上确认 `RESERVED_TAIL_GPRS` 数量，以及 `nvdisasm --print-life-ranges` 的 `UGPR` 列上限与高寄存器数兼容边界；
5. **按目标设备能力跑大覆盖微架构冒险压测**：针对 `LDCU` `write_barrier` 布防间隔、`STG` `read_barrier` 对 `UIADD3.64` 的布防间隔以及无屏障死加载跑跨全卡 SM 的高覆盖零错写测试（例如 RTX 6000D 既有样本在 156 SM 上覆盖 `62,400` warp 达到 `0` 错写）；
6. **把抽象收敛进 `ArchSpec`、回归单测与跨代支持矩阵**：将实证常数集中放进 `aiket/isa/arch.py` 的新 `ArchSpec` 实例，在 `tests/test_standalone.py` 固化机器字往返单测，并同步更新 `docs/isa_notes/README.md` 的跨代矩阵，绝不在业务代码里到处写 `if arch == ...` 补丁！

---

## 21.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 Python 检查 `aiket/isa/arch.py` 中 `SM90` 与 `SM120` 两个 `ArchSpec` 的全部差异字段，并验证 SM120 独有的两项规则（`check_ur` 放行 `UR65` 同时 `_select_unused_ur_pairs` 保守限制在 `<= 62`，以及用合成 `BRA.U !UP0` 机器字验证统一谓词取反分支解码）：

```python
from dataclasses import fields
from aiket.isa.arch import SM90, SM120, arch_spec
from aiket.isa.emit import check_ur, encode_bra
from aiket.isa.sm90 import Control, decode_predicate_instruction
from aiket.standalone import _select_unused_ur_pairs

print("ArchSpec deltas (SM90 vs SM120):")
for f in fields(SM90):
    v90, v120 = getattr(SM90, f.name), getattr(SM120, f.name)
    if v90 != v120:
        print(f"  {f.name:28s}: SM90={v90!r}  |  SM120={v120!r}")

# 1. SM120 允许编码 UR65 (如用户 payload_ur=65)，但 SM90 拒绝
check_ur(65, arch_spec(120))
try:
    check_ur(65, arch_spec(90))
    sm90_ur65 = "accepted"
except ValueError as exc:
    sm90_ur65 = f"rejected ({exc})"
print("UR65 on SM90 :", sm90_ur65)

# 2. 即使在 SM120 上，AIKET 自身分配的持久化 UR 对依然严格落在 <= 62 追踪区间内
used_low = {f"UR{i}" for i in range(56)}  # 占满 UR0..UR55
base_p, cursor_p, tmp_u = _select_unused_ur_pairs(used_low, max_scratch_ur=SM120.max_scratch_ur)
print(f"SM120 allocated UR pairs: cursor=UR{cursor_p}:UR{cursor_p+1}, base=UR{base_p}:UR{base_p+1}, init_tmp=UR{tmp_u}")

# 3. 合成 SM120 取反统一谓词分支 BRA.U !UP0, target（opcode 0x547）验证解码投影
bra_u_word = (encode_bra(7, False, 0x10, 0x40, Control()) & ~0xFFF) | 0x547
row = decode_predicate_instruction(0x10, bra_u_word, "BRA.U !UP0, 0x40")
print(f"BRA.U !UP0 decode: flow={row.flow} reads={sorted(row.reads)} target={hex(row.target)}")
```

预期输出：

```text
ArchSpec deltas (SM90 vs SM120):
  arch                        : SM90=90  |  SM120=120
  c0_dim_offsets              : SM90=(0, 4, 8, 12, 16)  |  SM120=(864, 868, 872, 880, 884)
  max_encodable_ur            : SM90=62  |  SM120=254
  urz_encoding                : SM90=63  |  SM120=255
  use_ldcu                    : SM90=False  |  SM120=True
  elect_uses_sm120_encoding   : SM90=False  |  SM120=True
  dim_load_stall              : SM90=1  |  SM120=2
  pointer_load_stall          : SM90=1  |  SM120=6
  nvdisasm_ugpr_life_cap      : SM90=None  |  SM120=62
UR65 on SM90 : rejected (SM90 UR index out of range: UR65)
SM120 allocated UR pairs: cursor=UR56:UR57, base=UR58:UR59, init_tmp=UR62
BRA.U !UP0 decode: flow=branch reads=['UP0'] target=0x40
```

---

## 小结与下一章

本章把 SM90 与 SM120 之间每一处经过真卡血泪验证的 ISA、ABI、微架构冒险和工具链边界都整理成了清晰清单，并给出了扩展新架构的标准路径。

有了全链路理论与硬件认知，下一章我们直接进入真刀真枪的性能诊断实战：[22 实战案例拆解：像专家一样读懂 FA3 / FlashMLA / KDA 生产 Trace](22-reading-production-traces.zh.md)，对着 4 个真实 H100 / RTX 6000D 大模型内核波形图，一步步把时间线里的色块与空白翻译成可执行的性能优化方案！
