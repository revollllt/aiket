# 08 读懂 NVIDIA SASS：128-bit 指令字、操作数与宽寄存器解码

> 语言：**中文** | [English](08-reading-sass-and-operands.md) | [目录首页](README.zh.md)
>
> **本章目标**：零基础读懂 SM90 / SM120 的 NVIDIA SASS 汇编语法与四类寄存器文件（`R` / `UR` / `P` / `UP`），理解 AIKET 为什么把指令解码拆成「谓词/控制流投影」与「完整寄存器效应」两层，掌握宽寄存器与张量/TMA 操作数的真实展开宽度，并看懂静态解码器 `parse_listing()` 与 `--print-life-ranges` 原生生命表 `parse_life_listing()` 两条输入路径的取舍边界。
>
> **对应源码**：[aiket/isa/common.py](../../aiket/isa/common.py)、[aiket/isa/operands.py](../../aiket/isa/operands.py)

---

## 8.1 从 PTX 到 SASS：为什么分析必须在机器码层面做？

如果你写过 CUDA 内联汇编，一定见过 PTX（Parallel Thread Execution）。PTX 是一种带「无限虚拟寄存器（`%r1`, `%r2`, ...）」的中间表示——它就像厨师写的通用菜谱，只写「拿个锅炒、再拿个碗盛」，却不规定具体用灶台上的 3 号锅还是 8 号锅。

真正被 GPU 硬件发射执行的是 **SASS（Shader Assembly）**。在 SM90（Hopper）与 SM120（Blackwell）架构上，每条 SASS 指令严格占 **128 bit（16 字节）**：低 105 位编码操作码、源/目的物理寄存器、谓词与立即数，其中 20 位（`bits 105..124`）编码调度控制字 OPEX（第 11 章会逐位解剖）。

要做到「插入探针但 `+0 GPR`」，必须在 `ptxas` 完成寄存器分配之后的 **SASS 层**精准回答一个问题：**每一条指令究竟读了哪几个物理寄存器、写了哪几个物理寄存器？** 如果漏算了一个隐式高半字寄存器（比如 `LDG.E.64` 实际写了 `R8` 和 `R9`，你却只看到 `R8`），探针一借用 `R9`，内核输出立刻就会被静默算错。

---

## 8.2 五分钟看懂一条 SM90 / SM120 SASS 指令

先拆解一条极具代表性的真实全局内存加载指令：

```text
/*01a0*/  @!P0  LDG.E.64  R8,  desc[UR6][R4.64.reuse] ;
   │       │       │       │     │        │      │
   │       │       │       │     │        │      └── .reuse：寄存器缓存复用提示（不改变逻辑读写集合）
   │       │       │       │     │        └── R4.64：64-bit 地址占 2 个连续 GPR（R4, R5）
   │       │       │       │     └── desc[UR6]：64-bit 缓存策略描述符占 2 个连续 UR（UR6, UR7）
   │       │       │       └── 目的操作数：.64 表示 64-bit 写入，占 2 个连续 GPR（R8, R9）
   │       │       └── 操作码 + 修饰符（LDG=全局加载，.E=64-bit 寻址，.64=8 字节宽度）
   │       └── 执行谓词守卫：仅当线程谓词 P0 为假时执行；省略则无条件执行（等价于 @PT）
   └── 节内相对 PC（16 字节对齐）
```

SM90 / SM120 拥有四套相互独立的寄存器文件，外加四个硬连线常量符号：

| 寄存器族 | 作用域 | 编号范围 | 硬连线零 / 真值符号 | 核心用途 |
| :--- | :--- | :--- | :--- | :--- |
| **GPR (`R`)** | 每线程私有（32-bit） | `R0..R254` | `RZ`（恒为 0，写入丢弃） | 线程私有的算术、地址、累加器与访存数据 |
| **UR / UGPR (`UR`)** | 全 warp 32 线程共享（32-bit） | SM90: `UR0..UR62`<br>SM120: `UR0..UR79` | `URZ`（SM90 编码 `63`；SM120 编码 `255`） | 块索引、循环计数器、常量指针、TMA/缓存描述符 |
| **Predicate (`P`)** | 每线程私有（1-bit） | `P0..P6` | `PT`（恒为 True） | 条件执行守卫 `@P0`、条件分支、比较输出 |
| **Uniform Predicate (`UP`)** | 全 warp 共享（1-bit） | `UP0..UP6` | `UPT`（恒为 True） | 统一条件分支 `BRA.U UP0`、`USETMAXREG.TRY_ALLOC` 结果 |

> **关键规则**：`RZ`、`URZ`、`PT`、`UPT` 不会参与连续编号展开——写 `R8`（width=2）展开成 `{R8, R9}`，但写 `RZ` 永远只表示丢弃/零值，绝不会展开出 `R256`！

---

## 8.3 两层解码架构：为什么要拆开 `PredicateInstruction` 与 `Instruction`？

两种投影都定义在 [common.py](../../aiket/isa/common.py)。[operands.py](../../aiket/isa/operands.py) 在谓词与控制流信息上补全寄存器读写集。SM90 的 WGMMA 元组宽度由 [sm90.py](../../aiket/isa/sm90.py) 给出。

```text
  原始反汇编文本 + 16 B 机器字
              │
              ▼  decode_predicate_instruction()  (aiket/isa/common.py)
     PredicateInstruction
     ├── 精确提取：predicate 守卫、P/UP 读写集合、flow 控制流类型、
     │             target 直接跳转目标、barrier (B0..B15)
     └── 契约声明：绝不可作为 GPR 分配依据（只含谓词与控制流投影）
              │
              ▼  decode_register_instruction()   (aiket/isa/operands.py)
        Instruction
     └── 在 PredicateInstruction 基础上，按指令族展开全部 R/UR 读写宽度
```

为什么要多这一层拆分？因为有两个地方**只需要谓词与控制流，不需要（也不应重复实现）复杂的张量/访存 GPR 宽度规则**：
1. **原生生命表路径 `parse_life_listing()`**：GPR/UR 读写直接从 `nvdisasm --print-life-ranges` 表格里读，但控制流（`BRA`/`BRA.U`/`BRX`/`BSSY`/`BSYNC`/`BREAK`/`CALL.REL.NOINC`/`RET.REL.NODEC`/`EXIT`）依然共用 `decode_predicate_instruction()` 解析，确保两条路径的控制流图（CFG）100% 同源；
2. **Fail-Closed 隔离**：遇到未知指令族时底层抛出类型化异常 `UnsupportedStaticDecodeError`（见 [aiket/isa/common.py](../../aiket/isa/common.py)），遇到已知族但未支持的矩阵/张量形态（如 `LDSM.16.M88.8`）则抛 `ValueError`，绝不会悄悄给出空的 `reads`/`writes` 集合！

---

## 8.4 一个名字背后藏着几个物理寄存器？真实宽度规则全景

如果只用正则把指令里出现的 `R8` 抓出来，在现代 Hopper / Blackwell 内核里会错得一塌糊涂。看看 [aiket/isa/common.py](../../aiket/isa/common.py) 的 `operand_registers()` 与 [aiket/isa/operands.py](../../aiket/isa/operands.py) 如何逐类展开隐藏寄存器：

### 1. 寻址与描述符自带的隐式宽度（`operand_registers`）

```python
def operand_registers(operand: str, width: int = 1) -> set[str]:
    registers: set[str] = set()
    for match in re.finditer(r"(?<![A-Za-z0-9_])(UR|UP|R|P)(\d+)(?:\.(64|128))?", operand):
        family, index_text, address_width = match.groups()
        register_width = int(address_width) // 32 if address_width else width
        if operand.startswith("desc[") and family == "UR":
            register_width = 2
        else:
            register_width = register_width if family in ("R", "UR") else 1
        registers.update(f"{family}{int(index_text) + offset}" for offset in range(register_width))
    return registers
```

- 见到 `R4.64` → `address_width = 64` → 自动展开 `{R4, R5}`；
- 见到 `desc[UR6][R4.64]` → `desc[` 里的 `UR6` 固定按 64-bit 描述符展开 `{UR6, UR7}`，同时 `R4.64` 展开 `{R4, R5}`；
- 见到 `P0` / `UP0` → 即使外层传了 `width = 4`，谓词永远保持宽度 `1`。

### 2. 八大指令族的特殊宽度与易错点

下面这张表直接对照 [aiket/isa/operands.py](../../aiket/isa/operands.py) 源码，列出最容易漏算的 8 类真实 SM90 / SM120 形态：

| 指令形态 | 真实物理寄存器展开规则 | 如果天真地只看字面编号会发生什么 |
| :--- | :--- | :--- |
| **`MOV.64` / `UMOV.64` / `IADD.64` / `UIADD3.64`** | 目的与全部源操作数均按 **width = 2** 展开 | 漏掉高 32 位寄存器（如 `R9` / `UR5`） |
| **`IMAD.WIDE` / `UIMAD.WIDE`** | 目的按 **width = 2**，第 3 个源操作数（累加项）按 **width = 2** | 64-bit 累加项高半字被误判为空闲 |
| **`LDG.E.128` / `STG.E.128` / `STAS.128`** | 数据操作数按 **width = 4**（`.64` 按 `2`，无后缀按 `1`）；`STG.E [RZ.U32+URx]` 基址 `URx` 按 **width = 2** | 128-bit 向量加载/存储的后 3 个寄存器被探针覆写 |
| **`CS2R` vs. `CS2R.32`** | 带 `.32`（读 `SR_CLOCKLO`）**width = 1**；无 `.32`（读 64-bit `SR_GLOBALTIMER`）**width = 2** | `CS2R R6, SR_GLOBALTIMER` 的高半字 `R7` 被漏算 |
| **`LDSM.16.M88.4` / `STSM.16.M88.4`** | 按显式白名单映射：无尾缀=`1`、`.2`=`2`、`.4`=`4` | 误把 `M88` 解析成宽度，或漏掉 `.4` 占用的 4 个矩阵片段 GPR |
| **`HGMMA.64xNx16.F32[.BF16]` / `QGMMA.64xNx32.F32.E4M3.E4M3`** | 准入范围：F32 `HGMMA` 接受 `N ∈ {64, 128, 192, 256}`（支持 `gdesc` 与 4-GPR 寄存器 A 两种形态），FP8 `QGMMA` 接受 `N = 8..256`（步长 8）的 `gdesc` 形态。累加器目的与源宽度均为 **`N // 2`**（如 `64x64x16` 占 **32 个连续 GPR**，`64x256x16` 占 **128 个连续 GPR**！），`gdesc[...]` 占 4 个 | **灾难级漏算**：一个 `HGMMA.64x256x16 R0, ...` 实际读写 `R0..R127`，只看 `R0` 会漏掉 127 个寄存器！ |
| **`UTMALDG.2D/4D`、`UTMASTG.2D/4D/5D`、`UTMAPF.L2.4D`** | 按维度查表展开（如 `UTMALDG.4D`：`[URa]` 6 个、`[URb]` 2 个；`UTMASTG.5D`：`[URa]` 6 个、`[URb]` 2 个） | 借用 TMA 坐标/描述符 UR 导致 `ILLEGAL_ADDRESS` |
| **`P2R` / `R2P` 与 `VOTEU`** | `P2R`/`R2P` 按掩码 `0x00..0x7F` 逐位展开 `P0..P6`；`VOTEU.ANY UR8, UPT, PT` 同时识别第 1 目的 `UR8` 和第 2 目的谓词 `UPT`（`VOTEU.ANY UP1, !P4` 则为单谓词目的） | 漏掉谓词打包/解包依赖，或在 FA3 `D=128` 上遇到双目的 `VOTEU` 报错 |

> 顺带留意 [`commit_only`](../../aiket/isa/sm90.py) 里一个极有趣的真实编译器产物：`HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0`。当源码里两条指令之间插了屏障导致显式 `commit_group()` 独立落盘时，CUDA 13.1 会发射这样一条所有操作数全为零的「空壳 HGMMA」专门用来携带 `gsb0` 提交前序组！静态解码器对它精确放行（`accumulator_width = 2`，因为目的为 `RZ` 所以 `writes` 不含普通 GPR），而在第 11 章的张量冒险模型里依然能正确识别它的 `gsb0` 提交语义。

---

## 8.5 两条解码路径：`parse_listing()` 与 `parse_life_listing()` 如何配合？

AIKET 提供了两种把反汇编读成 `list[Instruction]` 的方法（见 [aiket/isa/operands.py](../../aiket/isa/operands.py)）：

| 维度 | `parse_listing()`（默认静态解码） | `parse_life_listing()`（`nvdisasm --print-life-ranges` 兜底/显式启用） |
| :--- | :--- | :--- |
| **输入来源** | `nvdisasm -c` 纯反汇编文本 + `Cubin.text` | `nvdisasm --print-life-ranges` 四列活性表（`GPR` / `PRED` / `UGPR` / `UPRED`） |
| **优势** | 速度极快；**支持 `regs=255` 满载内核**（如 SM120 Kimi KDA Triton）；不依赖 `nvdisasm` 的活性表 bug | 对未在静态解码器逐条建模的罕见算术/转换指令（如 `DADD`、`F2IP`、`REDUX`）直接读取 NVIDIA 官方输出的四库 `^`（写）/`v`（读）/`x`（读写）标记 |
| **已知限制** | 遇到尚未建模的指令族抛 `UnsupportedStaticDecodeError`；已知族但未支持的形态抛 `ValueError` | 1. CUDA 13.0/13.2 `nvdisasm --print-life-ranges` 遇到 `regs=255` 会直接崩溃报错；<br>2. SM120 上 `nvdisasm` 的 `UGPR` 列上限硬截断在 `UR62`，`parse_life_listing()` 必须把源码文本中出现但超出 `ugpr_max_col` 的 `UR63+` 保守同时标为读+写（[L276-L286](../../aiket/isa/operands.py)）；<br>3. `nvdisasm` 会省略末尾对齐 `NOP`，需逐条校验机器字低 105 位严格等于 `0x7918` 才保留原机器字补回（[L322-L330](../../aiket/isa/operands.py)） |

因此 `aiket/pipeline.py` 的 `optimize_standalone()` 在自动模式下采用**「静态解码优先，捕获 `UnsupportedStaticDecodeError` 再自动回退到 `--print-life-ranges`」**的策略（若直接调用底层 `splice_standalone_sm_clock()`，则严格使用参数选定的那一个解析器），同时把高频出现的指令持续沉淀进 `operands.py`（Code-as-Policy）。

两条路径最后都执行两道铁律校验：
1. `.nv.info` 的 `EIATTR 0x34` 间接跳转表与代码里的 `BRX` 指令 PC 严格匹配；
2. 解析出的指令 PC 序列必须严格覆盖 `[0, 16, 32, ..., len(image.text) - 16]`，绝不允许漏掉任何一条 16 字节指令！

---

## 8.6 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用真实 SM90 / SM120 汇编语句直接测试 `decode_register_instruction()`，亲眼验证宽寄存器、`HGMMA` 32 寄存器累加器、`P2R` 掩码展开、双目的 `VOTEU`、`UTMALDG.4D` 描述符宽度，以及未知指令触发 `UnsupportedStaticDecodeError`：

```python
from aiket.isa import UnsupportedStaticDecodeError
from aiket.operands import decode_register_instruction

samples = [
    (0x00, "@!P0 LDG.E.64 R8, desc[UR6][R4.64.reuse]"),
    (0x10, "HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], R24, !UPT, gsb0"),
    (0x20, "VOTEU.ANY UR8, UP2, P3"),
    (0x30, "P2R R4, PR, RZ, 0x15"),          # 0x15 = 0b0010101 -> P0, P2, P4
    (0x40, "LDSM.16.M88.4 R12, [R2]"),
    (0x50, "UTMALDG.4D [UR8], [UR16]"),
]

for pc, text in samples:
    ins = decode_register_instruction(pc, 0, text)
    print(f"{pc:#04x} | {ins.opcode}")
    print(f"     reads ({len(ins.reads):2d}): {sorted(ins.reads)[:8]}{' ...' if len(ins.reads) > 8 else ''}")
    print(f"     writes({len(ins.writes):2d}): {sorted(ins.writes)[:8]}{' ...' if len(ins.writes) > 8 else ''}")

try:
    decode_register_instruction(0x60, 0, "MYSTERY_OP.64 R0, R1")
except UnsupportedStaticDecodeError as exc:
    print(f"Fail-closed check OK -> {type(exc).__name__}: {exc}")
```

预期输出：

```text
0x00 | LDG.E.64
     reads ( 5): ['P0', 'R4', 'R5', 'UR6', 'UR7']
     writes( 2): ['R8', 'R9']
0x10 | HGMMA.64x64x16.F32.BF16
     reads (36): ['R24', 'R25', 'R26', 'R27', 'R28', 'R29', 'R30', 'R31'] ...
     writes(32): ['R24', 'R25', 'R26', 'R27', 'R28', 'R29', 'R30', 'R31'] ...
0x20 | VOTEU.ANY
     reads ( 1): ['P3']
     writes( 2): ['UP2', 'UR8']
0x30 | P2R
     reads ( 3): ['P0', 'P2', 'P4']
     writes( 1): ['R4']
0x40 | LDSM.16.M88.4
     reads ( 1): ['R2']
     writes( 4): ['R12', 'R13', 'R14', 'R15']
0x50 | UTMALDG.4D
     reads ( 8): ['UR10', 'UR11', 'UR12', 'UR13', 'UR16', 'UR17', 'UR8', 'UR9']
     writes( 0): []
Fail-closed check OK -> UnsupportedStaticDecodeError: Unsupported predicate/control semantics at 0x60: MYSTERY_OP.64
```

---

## 小结与下一章

本章我们学会了把单条 SASS 文本精准翻译成 `Instruction(reads, writes, predicate, flow, target, barrier)`：看清了四类寄存器文件、`PredicateInstruction` vs. `Instruction` 的两层设计、八大宽操作数与张量/TMA 展开规则，以及静态解码与 `--print-life-ranges` 的协作边界。

现在每条指令都是一个信息完备的「节点」，下一步就是把成百上千个节点按真实执行顺序连成一张**控制流图（CFG）**。下一章 [09 SASS 控制流图（CFG）：分支、`BSSY`/`BSYNC`/`BREAK` 收敛栈与 `BRX`](09-sass-cfg-and-convergence.zh.md) 将揭示 GPU 上最容易被 CPU 编译器工程师忽略的发散收敛机制与子函数调用连边。
