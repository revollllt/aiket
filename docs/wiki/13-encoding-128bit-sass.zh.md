# 13 手搓 128-bit SM90 / SM120 SASS 机器码：`aiket/isa/emit.py` 编码器全解

> 语言：**中文** | [English](13-encoding-128bit-sass.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 AIKET 为何不经过 `ptxas` 重编译而直接拼装 128-bit SASS 机器字，逐位掌握 NVIDIA SM90 / SM120 机器字的三段布局，通览 `aiket/isa/emit.py` 中的全部 19 个最小完备编码器，以及 `ArchSpec` 抽象出的 SM90（Hopper）与 SM120（Blackwell）五大硬件编码与时序差异。
>
> **对应源码**：[aiket/isa/emit.py](../../aiket/isa/emit.py)、[aiket/isa/arch.py](../../aiket/isa/arch.py)、[aiket/isa/sm90.py](../../aiket/isa/sm90.py)

---

## 13.1 为什么直接拼 128-bit SASS，而不是改 PTX 重编译？

第 01 章提到过：只要往 CUDA 源码里加一行内联汇编（或者修改 PTX 重新过一遍 `ptxas`），编译器就会彻底重排指令调度、破坏原有寄存器分配、甚至把 `240` 个寄存器挤爆成 `255` + 局部内存溢出。

要想在**保留原 SASS 调度顺序不重编、且不引入显式寄存器扩张时维持静态 `+0 GPR`**，唯一干净的办法就是把原 `.cubin` 里的机器指令原封不动保留下来，再在选定的精确 PC 上**直接缝入一小段手搓好的 128-bit SASS 机器字**。

幸运的是，AIKET Standalone 探针要做的事情极其纯粹——读时钟、算地址、写内存、挪游标——因此它完全不需要实现一整套通用的全指令集汇编器，只需要 [aiket/isa/emit.py](../../aiket/isa/emit.py) 里 **19 个经过 `nvcc`/`nvdisasm` 往返实测校验的精简编码器**就足够覆盖从 `INIT`、`RECORD`、`SYNC`、`EXIT` 到环形缓冲与全谓词借用的全部场景！

---

## 13.2 一条 128-bit SM90 / SM120 SASS 指令的三段解剖

在 SM90（Hopper）与 SM120（Blackwell）上，每条 SASS 指令定长 **16 字节（128 bit，小端存储）**。在 Python 中 AIKET 把它表示为一个 128 位整数 `(hi << 64) | lo`，逻辑上分成三段：

```text
128-bit SASS 指令字 = (hi << 64) | lo

低 64 位 lo（bits 0..63）：
  bits  0..11   (12 bit) : 主操作码（opcode，如 0x947=BRA, 0x986=STG, 0x897=UIADD3.64）
  bits 12..15   ( 4 bit) : 守卫谓词 guard_field（0..6=P0..P6, 7=PT；最高位 bit15=1 表示取反 @!P）
  bits 16..23   ( 8 bit) : 常见目的寄存器 Rd / URd（如 R0..R254, 255=RZ）
  bits 24..31   ( 8 bit) : 常见源操作数 1 Ra / URa
  bits 32..63   (32 bit) : 32 位立即数 imm32 / 源操作数 2 Rb / 24 位偏移（按指令格式变化）

高 64 位 hi（bits 64..127，对应 hi 内部偏移 0..63）：
  bits  64..104 (41 bit) : 源操作数 3 Rc / 修饰符 / 特殊寄存器号 / 目的谓词 Pd (hi<<17 即 bit 81..83)
  bits 105..125 (21 bit) : OPEX 调度控制字（stall 105..108 / !yield 109 / write_barrier 110..112 /
                           read_barrier 113..115 / wait_mask 116..121 / reuse 122..125）
  bits 126..127 ( 2 bit) : 高位保留位（Control.apply() 原样保留不改写）
```

注意两条跨指令复用的通用编码规律（可在 [aiket/isa/emit.py](../../aiket/isa/emit.py) 里一眼印证）：
1. **守卫谓词总是占 bits `12..15`**：无谓词指令（恒真 `PT` / `UPT`）对应 `guard_field = 7`，正谓词 `@Pk` 为 `k`，负谓词 `@!Pk` 为 `k | 8`（`PT` 永不取反）。所以你在代码里看到的 `0x7919`、`0x7805`、`0x7811` 这些 16 位十六进制常量，其实都是 `(7 << 12) | opcode12` 的简写！
2. **OPEX 控制字永远由 `control.apply(word)` 统一打入 bits `105..125`**：所有 19 个编码器都在最后一步调用 `control.apply((hi << 64) | lo)`，并且 SM90 与 SM120 的 21-bit OPEX 位域完全一致，绝不手写混淆控制位。

---

## 13.3 最小完备指令集总表（全部 19 个 `encode_*` 函数）

按功能把 [aiket/isa/emit.py](../../aiket/isa/emit.py) 的 19 个编码器与 [aiket/isa/sm90.py](../../aiket/isa/sm90.py#L402) 的 `encode_nop` 归成五大类，每类都带有严格的寄存器范围与偶对齐校验（`check_gpr`、`check_ur`、`check_pred`）：

| 类别 | 编码函数 | 产出 SASS 助记符 | 低 12 位 Opcode | 在 AIKET 中的用途 |
| :--- | :--- | :--- | :---: | :--- |
| **常量与特殊寄存器读** | `encode_uldc_u32` | `ULDC` (SM90) / `LDCU` (SM120) `URd, c[0x0][off]` | `0xAB9` / `0x7AC` | `INIT` 读 `gridDim` / `blockDim` |
| | `encode_uldc_u64` | `ULDC.64` / `LDCU.64 URd, c[0x0][off]` | `0xAB9` / `0x7AC` | `INIT` 读追加的 64-bit `trace_buf` 指针 |
| | `encode_s2r` | `S2R Rd, SR_*`（`TID`/`CTAID`/`VIRTUALSMID`） | `0x919` | `INIT` 算 `global_tid` 与物理 `smid` |
| | `encode_cs2r_clock32` | `CS2R.32 Rd, SR_CLOCKLO` | `0x805` | 热路径读 32-bit SM 时钟（`hi=0x5000`） |
| | `encode_cs2r_globaltimer64` | `CS2R Rd, SR_GLOBALTIMERLO`（偶对 `Rd:Rd+1`） | `0x805` | `INIT`/`SYNC`/`EXIT` 读 64-bit 全局计时器（`hi=0x15200`） |
| **标量与移位算术** | `encode_imad_ru` | `IMAD Rd, Ra, URb, Rc` | `0xC24` | `INIT` 用 Horner 法则累乘算 `global_tid` |
| | `encode_shf_r_u32_hi` | `SHF.R.U32.HI Rd, RZ, shift, Rsrc` | `0x819` | `INIT` 右移 5 位算 `global_warp_id = global_tid >> 5` |
| | `encode_lea_imm` | `LEA Rd, Rsrc, imm32, shift` | `0x811` | 热路径 1 条指令打包 `(clk << 6) \| site_id` |
| **统一数据通路 (`UR`/`UP`)** | `encode_r2ur` | `R2UR URd, Rsrc` | `0x2CA` | `INIT` 把 `global_warp_id` 搬入统一寄存器 |
| | `encode_mov_r_ur` | `MOV Rd, URs` | `0xC02` | 采集 `UR` payload 或把 `ring_head` 搬回 GPR 写出 |
| | `encode_uimad_wide_u32_imm` | `UIMAD.WIDE.U32 URd, URa, imm32, URc` | `0x8A5` | `INIT` 算 64-bit `ur_base = trace_buf + warp_id * slab_bytes` |
| | `encode_uiadd3_64_imm` | `[@[!]UP] UIADD3.64 URd, URs, imm32, URZ` | `0x897` | 推进 `ur_cursor += 8/16`，或在 ring 模式下带 `@UP` 复位游标 |
| | `encode_uiadd3_sub_ur` | `UIADD3 URd, URa, -URb, URZ` | `0x290` | 计算 `offset = ur_cursor - ur_base`（ring 环绕与退出头写） |
| | `encode_uisetp_ge_u32_imm` | `UISETP.GE.U32.AND UPd, UPT, URs, imm32, UPT` | `0x88C` | 判断 `offset >= ring_limit_bytes` |
| **选主与访存** | `encode_elect` | `ELECT Pd, URZ, ~URZ` (SM90) / `PT` (SM120) | `0x82F` | 选出 warp 内唯一写者线程写入全局缓冲 |
| | `encode_stg_ur` | `@P STG.E[.64] [RZ.U32+URbase+off], Rval` | `0x986` | 零 GPR 基址写 32/64-bit 记录（有符号 24-bit 偏移） |
| **谓词借用与控制流** | `encode_sel_save_pred` | `SEL Rd, RZ, 0x1, !Psrc` | `0x807` | 7 谓词全活时把 `Psrc` 存成 `0/1` 放进 `r_save_pred` |
| | `encode_isetp_restore_pred` | `ISETP.NE.AND Pd, PT, Rsrc, RZ, PT` | `0x20C` | 探针末尾把 `0/1` 还原回 `Pd` |
| | `encode_bra` | `[@[!]P] BRA target_pc` | `0x947` | 条件 `EXIT` 改写成冷桩跳转（调用 `relocate_branch`） |
| | `encode_exit` | `[@[!]P] EXIT` | `0x94D` | 冷退出桩末尾的真正 `EXIT` 指令 |

> 特别欣赏 `encode_lea_imm` 与 `encode_stg_ur` 这两颗明珠：
> - **`LEA Rd, Rclk, site_id, 6`** 用一条 `LEA` 指令同时完成「左移 6 位 + 加上 1-based `site_id`」，省掉单独的 `SHL` + `OR`；
> - **`@P STG.E [RZ.U32 + URcursor + offset], Rval`** 用 `RZ.U32` 作线程地址、用 64-bit 偶数对 `URcursor` 作统一基址（`hi` 低 8 位填 `ur_base_pair`，`lo` bits `40..63` 填有符号 24-bit 字节偏移），让所有 32 个线程完全不耗费任何 GPR 来保存写缓冲指针！

---

## 13.4 SM90 vs SM120 硬件编码与微架构时序差异（`ArchSpec`）

把 [aiket/isa/arch.py](../../aiket/isa/arch.py#L5-L32) 摊平对比，SM90（Hopper）和 SM120（Blackwell）在机器码编码和调度时序上的 6 个实证差异一目了然：

| `ArchSpec` 字段 | SM90（Hopper） | SM120（Blackwell） | 工程影响 |
| :--- | :---: | :---: | :--- |
| **`c0_dim_offsets`** | `(0x00, 0x04, 0x08, 0x0C, 0x10)` | `(0x360, 0x364, 0x368, 0x370, 0x374)` | `INIT` 读 `blockDim.xyz`、`gridDim.xy` 的 `c[0x0]` 偏移完全不同 |
| **`use_ldcu`** | `False`（`ULDC 0x7AB9`，`(offset >> 2) << 40`） | `True`（`LDCU 0x77AC`，`(offset >> 2) << 39` + `0xFF<<24`） | 统一常量加载指令换了新操作码与位移 |
| **`max_encodable_ur` / `urz_encoding`** | `62` / `63` | `254` / `255` | SM120 的 UR 编号空间扩到 8-bit，`UIADD3` 的 `URZ` 从 `63` 变成 `255`！ |
| **`max_scratch_ur`** | `62` | `62`（受 `nvdisasm_ugpr_life_cap=62` 限制） | SM120 上 `nvdisasm --print-life-ranges` 只报告 `UR0..UR62`，因此探针保守限制在 `<= 62` 区间内分配 |
| **`elect_uses_sm120_encoding`** | `False`（`lo=...3F3F782F`, `hi=0x08000100\|...`） | `True`（`lo=...00FF782F`, `hi=0x03800000\|...`） | SM120 `ELECT` 的源掩码与高位常量不同 |
| **`dim_load_stall` / `pointer_load_stall` / `stg_wait_stall`** | `1` / `1` / `4` | `2` / `6` / `4` | SM120 `LDCU` 实测需留 `>= 6` 周期才能被 `wait_mask` 观测到；`STG` `read_barrier` 设保守值 `stg_wait_stall=4`（SM120 隔离实验中 `2` 和 `4` 均零出错） |

> 注意最后一行血泪踩坑记录：`stg_wait_stall = 4` 与 SM120 的 `pointer_load_stall = 6` 并非拍脑袋拍出来的，而是真卡实测发现——如果 `STG` 后只设 `stall=1` 就立刻在下一条统一数据通路指令 `UIADD3.64` 上用 `wait_mask` 等待，硬件流水线可能还没把 `read_barrier` 记进记分牌就被 `UIADD3.64` 冲过去了，进而引发地址自增与源捕获竞态！多留的 3 个 stall 周期完全藏在 LSU 源操作数捕获延迟里，**不增加一条指令**。

---

## 13.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 `aiket/isa/emit.py` 编码 SM90 与 SM120 两组典型指令，亲手拆出它们的低 12 位 opcode、位 `12..15` 谓词槽、`URZ` 字段以及高位 21-bit OPEX 控制字，验证 `Control.from_word()` 往返完全一致：

```python
from aiket.isa import Control
from aiket.isa.emit import (
    encode_cs2r_clock32,
    encode_elect,
    encode_lea_imm,
    encode_stg_ur,
    encode_uiadd3_64_imm,
    encode_uldc_u64,
)

def inspect(label: str, word: int) -> None:
    op12 = word & 0xFFF
    guard = (word >> 12) & 0xF
    ctrl = Control.from_word(word)
    print(f"{label:22s} | op=0x{op12:03x} | guard={guard:2d} | stall={ctrl.stall:2d} wb={ctrl.write_barrier} rb={ctrl.read_barrier} wm=0x{ctrl.wait_mask:02x} | word=0x{word:032x}")

inspect("SM90  ULDC.64 UR4", encode_uldc_u64(4, 0x160, Control(stall=1, yield_flag=False, write_barrier=0), arch=90))
inspect("SM120 LDCU.64 UR4", encode_uldc_u64(4, 0x380, Control(stall=6, yield_flag=False, write_barrier=0), arch=120))
inspect("SM90  ELECT P2",    encode_elect(2, Control(stall=2, yield_flag=False), arch=90))
inspect("SM120 ELECT P2",    encode_elect(2, Control(stall=2, yield_flag=False), arch=120))
inspect("CS2R.32 R5",        encode_cs2r_clock32(5, Control(stall=6, yield_flag=False)))
inspect("LEA R5,R5,7,6",     encode_lea_imm(5, 5, 7, 6, Control(stall=6, yield_flag=False)))
inspect("@P2 STG.E [UR4+0]", encode_stg_ur(5, 4, 0, 2, 32, Control(stall=4, yield_flag=False, read_barrier=3), arch=90))
inspect("SM90  UIADD3.64",   encode_uiadd3_64_imm(4, 4, 8, Control(stall=2, yield_flag=False, wait_mask=1 << 3), arch=90))
inspect("SM120 UIADD3.64",   encode_uiadd3_64_imm(4, 4, 8, Control(stall=2, yield_flag=False, wait_mask=1 << 3), arch=120))
```

预期输出：

```text
SM90  ULDC.64 UR4      | op=0xab9 | guard= 7 | stall= 1 wb=0 rb=7 wm=0x00 | word=0x000e220000000a000000580000047ab9
SM120 LDCU.64 UR4      | op=0x7ac | guard= 7 | stall= 6 wb=0 rb=7 wm=0x00 | word=0x000e2c0008000a0000007000ff0477ac
SM90  ELECT P2         | op=0x82f | guard= 7 | stall= 2 wb=7 rb=7 wm=0x00 | word=0x000fe40008040100000000003f3f782f
SM120 ELECT P2         | op=0x82f | guard= 7 | stall= 2 wb=7 rb=7 wm=0x00 | word=0x000fe400038400000000000000ff782f
CS2R.32 R5             | op=0x805 | guard= 7 | stall= 6 wb=7 rb=7 wm=0x00 | word=0x000fec00000050000000000000057805
LEA R5,R5,7,6          | op=0x811 | guard= 7 | stall= 6 wb=7 rb=7 wm=0x00 | word=0x000fec00078e30ff0000000705057811
@P2 STG.E [UR4+0]      | op=0x986 | guard= 2 | stall= 4 wb=7 rb=3 wm=0x00 | word=0x0007e8000810090400000005ff002986
SM90  UIADD3.64        | op=0x897 | guard= 7 | stall= 2 wb=7 rb=7 wm=0x08 | word=0x008fe4000fffe03f0000000804047897
SM120 UIADD3.64        | op=0x897 | guard= 7 | stall= 2 wb=7 rb=7 wm=0x08 | word=0x008fe4000fffe0ff0000000804047897
```

仔细核对最后两行 `SM90 UIADD3.64` 与 `SM120 UIADD3.64` 的高 64 位最低字节：SM90 是 `0x3f`（`URZ = 63`），SM120 是 `0xff`（`URZ = 255`），而两者的 `wm=0x08`（`1 << 3` 等待 `SB3`）和高位控制字 `0x008fe4` 分毫不差！

---

## 小结与下一章

本章把 AIKET 手搓 128-bit SASS 的底层砖块彻底摊开：三段位域布局、19 个最小完备编码器，以及 SM90 与 SM120 之间精确到单字节与单周期的 `ArchSpec` 差异。

手里有了砖块，下一章我们就来看看 AIKET 如何用这 19 条指令，砌出整套零原子操作、零持久 GPR、支持 `stop`/`ring` 双溢出模式与冷 `EXIT` 去重的 Standalone 探针序列：[14 Standalone 零原子无外部运行时探针：`INIT`、`RECORD`、`SYNC`、冷 `EXIT` 与环形缓冲](14-standalone-probes-and-ring.zh.md)。
