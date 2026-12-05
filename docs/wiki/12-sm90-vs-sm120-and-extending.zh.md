# 12 Hopper (SM90) 与 Blackwell (SM120) 差异及扩展指南

> 语言：**中文** | [English](12-sm90-vs-sm120-and-extending.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 AIKET 如何通过 `aiket/isa/` 抽象层把 SM90（Hopper）与 SM120（Blackwell）的硬件差异收口在极少的代码里，看懂我们在真实 RTX 6000D 与 H100 上踩过的底层微架构坑，并掌握未来扩展新架构（如 SM100 B200/B300）的最小工程清单。
> **对应源码**：[aiket/isa/arch.py](../../aiket/isa/arch.py)、[aiket/isa/emit.py](../../aiket/isa/emit.py)、[aiket/isa/sm90.py](../../aiket/isa/sm90.py)、[docs/isa_notes/sm90.md](../isa_notes/sm90.md)、[docs/isa_notes/sm120.md](../isa_notes/sm120.md)

---

## 12.1 为什么要把架构差异集中到 `ArchSpec`？

打个比方：如果把 SM90 和 SM120 想象成同一品牌的两代汽车发动机，它们 80% 以上的螺丝规格（控制字 OPEX 布局、大多数算术/访存/分支编码）完全一致，但有几处关键接口变了——例如机油尺长度、油箱口位置和点火提前角。

早期如果在拼接器、编码器、行号解析器里到处写 `if arch >= 120:`，只要漏改一处就会埋下极难排查的隐蔽 Bug（例如行号解析层把 SM120 的 `UR64` 误当越界拒绝，或者在 `UIADD3` 里错把 `0x3F` 当成零寄存器 `URZ`）。

因此，AIKET 把所有经过实证验证的架构差异收口到一个 40 行的不可变配置类 `ArchSpec`（见 [aiket/isa/arch.py](../../aiket/isa/arch.py)）：

```python
@dataclass(frozen=True)
class ArchSpec:
    arch: int
    c0_dim_offsets: tuple[int, int, int, int, int]  # blockDim.xyz, gridDim.xy
    max_encodable_ur: int
    urz_encoding: int
    use_ldcu: bool
    elect_uses_sm120_encoding: bool
    dim_load_stall: int
    pointer_load_stall: int
    stg_wait_stall: int
    nvdisasm_ugpr_life_cap: int | None
    max_scratch_ur: int
```

整套代码库只需通过 `spec = arch_spec(image.arch)` 查询一次，就能拿到所有硬件边界，且对未支持架构（如尚未验证的 `sm_100`）立刻抛出 `ValueError('Unsupported architecture: sm_100')`，绝不盲猜。

---

## 12.2 SM90 与 SM120 核心差异对照表

下面这 7 项差异全部经过 H100 / H20（SM90）和 RTX 6000D（SM120）真机验证（完整十六进制位域与复现实验记录见 [docs/isa_notes/sm90.md](../isa_notes/sm90.md) 与 [docs/isa_notes/sm120.md](../isa_notes/sm120.md)）：

| 维度 | Hopper (`SM90`) | Blackwell (`SM120`) | 搞错的后果 |
| :--- | :--- | :--- | :--- |
| **常量 bank 网格维度偏移 (`c[0x0]`)** | `0x00, 0x04, 0x08, 0x0C, 0x10` | `0x360, 0x364, 0x368, 0x370, 0x374` | `INIT` 算错 `warp_index`，所有 warp 写串缓冲或越界崩溃 |
| **统一常量加载指令** | `ULDC`（`0x7AB9`，偏移右移 2 后左移 40） | `LDCU`（`0x77AC`，偏移右移 2 后左移 39） | 在 SM120 上发 `ULDC` 直接解码失败（`Unrecognized operation`） |
| **统一零寄存器 `URZ` 编码** | `0x3F`（63） | `0xFF`（255） | 在 SM120 上沿用 `0x3F` 会被解成 `UR63`，把垃圾值加进指针！ |
| **`ELECT` 选举指令编码** | SM90 编码格式 | `lo = 0x00FF782F`，`hi = 0x03800000 \| (pred << 17)` | 选举结果错乱，全 warp 重复写同一槽位 |
| **可编码 UR vs. 可安全分配 Scratch UR** | `max_encodable_ur = 62`，`max_scratch_ur = 62` | `max_encodable_ur = 254`，`max_scratch_ur = 62` | 必须区分「用户显式 `--payload UR100`（可读）」与「拼接器借用临时寄存器（受 `nvdisasm` 活性表 62 上限限制，只能用 `<= 62`）」 |
| **`LDCU` 写屏障生效延迟** | `dim_load_stall = 1`, `pointer_load_stall = 1` | `dim_load_stall = 2`, `pointer_load_stall = 6` | SM120 上 `LDCU` 后 1 周期立刻 `wait_mask` 不会卡住消费者，直接读到脏 `trace_buf` 指针触发 `ILLEGAL_ADDRESS` |
| **`STG` 读屏障 vs. Uniform 管线冒险** | `stg_wait_stall = 4` | `stg_wait_stall = 4` | 若 `STG.E` 后 1 周期紧跟 `UIADD3.64` 消费 `wait_mask`，约 1% 的 warp 会发生静默覆盖（SM90 与 SM120 真机均已复现并统一用 `stall = 4` 封死） |

---

## 12.3 两个最容易踩的「隐形微架构坑」

普通读反汇编看不出来、只有在真卡跑几万个 warp 才会暴露的两个经典案例，非常值得所有做 GPU 底层工具的工程师了解：

### 坑 1：SM120 `LDCU` 与 `STG` 的屏障武装延迟（Barrier Arming Latency）

在软件直觉里，如果第 1 条指令设了 `write_barrier = SB0`、第 2 条指令紧接着设了 `wait_mask = (1 << 0)`，硬件应该死等第 1 条完成再放行第 2 条。但在 SM120 真机（RTX 6000D）上，`LDCU.64`（加载 `trace_buf` 指针）如果 `stall = 1`，紧邻下一条 `UIMAD.WIDE.U32` 的 `wait_mask` 会「扑空」，因为屏障状态位还没来得及在发射级武装完成！

实证隔离测试表明，当 `LDCU.64` 与首个 `wait_mask` 消费者之间拉开 `>= 6` 个 stall 周期（与 `ptxas` 自身生成的 SM120 代码一致）后，故障率从 100% 降到 `0 / 5`。同理，对 `STG.E` 后紧跟 `UIADD3.64` 的路径把 `stg_wait_stall` 设为 `4` 后，62,400 个 warp 的静默污染从 `640` 降到了 `0`。

### 坑 2：`nvdisasm --print-life-ranges` 遇到 `regs=255` 直接罢工

在生产级 Triton 内核（例如第 13 章里的 Kimi KDA，正好吃满硬件极限 `255` 个 GPR）上，CUDA 13.0/13.2 的 `nvdisasm --print-life-ranges` 会直接报错退出：`Invalid register count : '255'`。

AIKET 的应对策略非常务实：静态解码器（[aiket/operands.py](../../aiket/operands.py)）优先直接解析干净的反汇编指令，只有遇到尚未建模的罕见指令时才抛出具体异常 `UnsupportedStaticDecodeError` 并回退到 `--print-life-ranges`；同时把 SM120 常见但未在 SM90 出现的指令（如 `MOV.64`、`UMOV.64`、`IADD.64`、`I2FP`、`LDSM.16.M88`、`STSM.16.M88`）补全到静态解码器里，从而让 **255 GPR 满载的 Triton 内核也能零回退直接拼接**。

---

## 12.4 扩展新架构（例如未来的 SM100 B200/B300）最小工程清单

AIKET 遵循 `AGENTS.md` 原则：**只有拿到真实目标硬件与工具链的实证数据，才把新架构加进产品代码**，绝不靠猜写占位配置。当你拿到一台新架构 GPU（例如 SM100）准备扩展 AIKET 时，只需按下面 5 步走：

1. **采集最小探针样本（5 分钟）**：用 `nvcc -arch=sm_100a -cubin` 编译一个 10 行写全局变量的小核，用 `nvdisasm -b SM100 -c -hex` 查清 4 件事：`blockDim`/`gridDim` 的 `c[0x0]` 偏移、统一常量加载指令（`ULDC` 还是 `LDCU`）、`URZ` 编码值、`ELECT` 和 `STG.E [RZ.U32+UR]` 编码是否变化。
2. **在 [aiket/isa/arch.py](../../aiket/isa/arch.py) 注册新的 `ArchSpec`**：把实测得到的偏移、上限和 stall 值填进去，加进 `SUPPORTED_ARCHS`。
3. **补齐增量编码与静态解码**：若某条探针指令位域有变，只在 [aiket/isa/emit.py](../../aiket/isa/emit.py) 和 [aiket/operands.py](../../aiket/operands.py) 按 `ArchSpec` 字段做分支。
4. **先跑离线反汇编与 CPU 单元测试**：在 [tests/test_isa.py](../../tests/test_isa.py) 和 [tests/test_standalone.py](../../tests/test_standalone.py) 固化位级编码与 `nvdisasm` 往返断言。
5. **真机隔离验证并归档文档**：先跑 `examples/mla_decode/` 校验数值 `max_abs_err`、全 warp `Unmatched = 0` 与 `STG`/`LDCU` 屏障压力测试，再把实证结论写入 `docs/isa_notes/sm100.md`。

---

## 小结与下一章

本章展示了 `aiket/isa/arch.py` 如何用极克制的 40 行配置优雅隔离 SM90 与 SM120 的 7 处底层差异，并拆解了两个真实的硅片微架构坑。

原理已经全部打通，下一章 [13 实战案例拆解：读懂 FA3 / FlashMLA / KDA Trace](13-reading-production-traces.zh.md) 将带你拿着前面学会的所有视角，逐张精读 H100 和 SM120 上的真实生产内核时间线图，看看瓶颈是如何从图里直接「跳出来」的。
