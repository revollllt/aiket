# 06 零侵入宏扫描与循环归纳变量（Payload）自动推断

> 本章涉及的旧版兼容接口已归档至 `archive/official-iket-compat`。当前用法见[入门指南](../../GETTING_STARTED.md)。

> 语言：**中文** | [English](06-macro-scan-and-loop-payloads.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 AIKET 如何做到「源码里写语义化宏，同时在默认构建下不发射任何哨兵指令」，分清三类宏族在参数求值上的差异，拆解 `scan_source_markers()` 的注释剥离、跨文件声明与单行语法边界，并逐行推演**循环归纳变量启发式推断算法**（包括它为什么能推出 `UR4 - 1`，以及它在什么条件下会静默失准）。
>
> **对应源码**：[aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh)、[aiket/lines.py](../../aiket/placement/lines.py)

---

## 6.1 两个看似矛盾的需求：既要语义稳定，又不想往机器码里插宏指令

第 05 章的 `--range qk_gemm=mla_decode.cu:25-33` 已经无需改源码，但迭代自研 CUDA / CUTLASS 内核时，你会很快遇到两个痛点：

1. **行号随手改代码就漂移**：在文件前部增删几行代码，命令行里所有 `--range` 行号都要重改；
2. **丢失循环迭代号（Payload）**：一个 Attention 循环跑 32 个 KV block，只用 `--range` 默认记录的 payload 全是 `0`，很难区分某次慢延迟发生在冷启动第 0 轮还是稳态中间轮次。

如果在源码里直接写计时宏，宏发射的 PTX 指令又会打断 `ptxas` 调度、增加寄存器压力。AIKET 采用了一条「隐形墨水」路线：
**在默认单编译构建下，让宏在 C++ 预处理器里变成不发射任何指令的空语句（注意：增加宏行本身仍会改变后续源码行在 `-lineinfo` 中的行号）；编译完成后，由 AIKET 扫描源码中的宏行号与变量名，结合 `-lineinfo` 与 SASS 循环模式把 PC 和循环寄存器找回来！**

---

## 6.2 先分清三类宏族：哪些彻底丢弃参数，哪些仍会求值？

打开 [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L61-L91) 与 [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh#L101-L114)，同样是在默认单编译模式（`-DAIKET_ENABLE=0`）下，三类宏对 `payload` 参数的展开行为并不完全相同：

| 宏族 | 默认展开结果（`-DAIKET_ENABLE=0`） | 是否发射哨兵指令 | 是否求值 `payload` 参数 |
| :--- | :--- | :---: | :---: |
| **`AIKET_START/END/POINT/SYNC`**（推荐命名宏） | `do {} while (0)` | 否 | **否**（参数在预处理阶段直接丢弃） |
| **`IKET_RANGE_START/END/PUSH/POP/MARK/SYNC`**（兼容宏） | `do {} while (false)` | 否 | **否**（参数直接丢弃） |
| **`AIKET_MARK_PAYLOAD` 与 `AIKET_*_PAYLOAD`**（ID 宏） | `((void)(payload_u32))` | 否 | **是！若 `payload_u32` 带副作用（如 `f(++i)`），表达式仍会执行** |

这条边界非常实用：如果你希望参数表达式绝对不会被求值，优先选用 `AIKET_START/END/POINT/SYNC` 或禁用态下的 `IKET_RANGE_*`；如果使用了 `AIKET_*_PAYLOAD`，不要把有副作用的表达式直接塞进宏参数里。

---

## 6.3 源码扫描器：`scan_source_markers()` 的工作原理与语法边界

执行 `aiket trace --cubin U.cubin --source kernel.cu`（或省略 `--source`）时，AIKET 按四步把源码里的标记翻译成 `LineRangeSpec` / `LinePointSpec`：

```text
  U.cubin (-lineinfo)
        │  未传 --source 时调用 discover_source_files_from_listing()
        ▼  按 is_file() 收集可读文件，排除 /cuda/、/usr/ 及 3 个精确头文件名
  读取源码文本
        │  _strip_c_comments()
        ▼  处理字符串/字符字面量后剥离 // 与 /* ... */，严格保留所有 \n
  Pass 1：跨文件收集声明映射（同键后者覆盖）
        │  AIKET_DECLARE_RANGE / AIKET_DECLARE_POINT / IKET_DECLARE_*
        ▼  建立 ID / 标识符 ──► 人类可读阶段名
  Pass 2：按文件逐行正则扫描、按列号排序并配对
        │  AIKET_START / END（本文件按名称 FIFO 队列）
        │  IKET_RANGE_PUSH / POP（本文件 LIFO 栈）
        ▼  AIKET_POINT / AIKET_SYNC（单点）
  产出 LineRangeSpec[] + LinePointSpec[]（origin='source_macro'，file_hint 为 basename）
```

精读 [aiket/placement/lines.py](../../aiket/placement/lines.py#L540) 时，有五条决定实际行为的边界必须记牢：

1. **自动发现没有扩展名筛选**：`discover_source_files_from_listing()` 只检查 `Path(full_path).is_file()`，并跳过路径含 `/cuda/`、以 `/usr/` 开头、或 basename 恰好为 `aiket_markers.cuh` / `aiket_iket_compat.cuh` / `iket.cuh` 的文件。找不到任何可读文件时抛 `ValueError` 提示显式传 `--source` 或 `--range`。
2. **注释剥离的细节**：`_strip_c_comments()` 会维护 `in_str` / `in_chr` 状态机以避开普通字符串里的 `"http://..."` 或 `"/*...*/"`；对 `/* ... */` 块注释用等长空格替代并保留其中的 `\n`，而对 `//` 行注释会删掉 `//` 这两个字符、把后续内容换为空格并保留行尾 `\n`（行号仍绝对不变）。
3. **Pass 2 是逐行正则文本匹配（不运行 C 预处理器）**：
   - **支持的写法**：每个宏调用写在**单行内**，且 payload 参数里**不含嵌套圆括号 `)`**（因为调用正则 `([^)]+?)` 会在第一个 `)` 处截断）；
   - **已知边界（反例）**：`#if 0` 条件编译块里的宏和 C++ `R"(...)"` raw string 里的文本仍会被扫到；跨行折行的宏调用会被漏掉；写 `AIKET_START("p", f(x) + y)` 时 payload 会被截断成 `f(x`。
4. **声明跨文件、配对按文件独立**：Pass 1 声明表跨所有传入源码文件共享（同键后者覆盖），而 Pass 2 的 `open_named`（FIFO）与 `open_push_stack`（LIFO）**每个文件都会重建**，因此不支持把 `START` 和 `END` 拆在两个不同文件里。如果同一行写了 `AIKET_START("a"); work(); AIKET_END("a");`，扫描器虽能按列号配对，但后续 `-lineinfo` 只能按**行号**解析，无法保证只夹住中间的 `work()`。
5. **未闭合与多余结束报错**：已识别到的宏如果出现多余 `END`/`POP` 或文件末尾仍有未闭合的 `START`/`PUSH`，立刻抛 `ValueError`；全部文件一个宏都没扫到也会抛 `ValueError`。同时 `clean_payload_expr()` 会把 `0`、`0u`、`0UL` 归为 `None`（默认零载荷）。

---

## 6.4 核心算法精读：循环归纳变量启发式推断（与它的成立边界）

来看仓库内置示例 [examples/mla_decode/mla_decode.cu](../../examples/mla_decode/mla_decode.cu#L23-L58) 的循环骨架：

```cpp
#pragma unroll 1
for (int kv = 0; kv < num_kv_blocks; ++kv) {     // 第 23 行
    AIKET_START("qk_gemm", kv);                  // 第 24 行
    int page_id = block_pages[kv];               // 第 25 行
    // ... 第 27 行 score 计算也会读 kv ...
    AIKET_END("qk_gemm");                        // 第 34 行

    AIKET_START("softmax", kv);                  // 第 36 行
    // ... softmax ...
    AIKET_END("softmax");                        // 第 46 行

    AIKET_START("pv_gemm", kv);                  // 第 48 行
    // ... PV 计算 ...
    AIKET_END("pv_gemm");                        // 第 58 行
}
```

在第 02 章的 SM120 构建实测预览里，`AIKET_START("qk_gemm", kv)` 在编译前已消失，`-lineinfo` 也不含变量名到寄存器的 DWARF 位置表，AIKET 却自动推导出了：
- `qk_gemm start (0x0180)` → **`Payload : UR4`**
- `softmax start (0x0660)` → **`Payload : UR4 -1 (inc@0x210)`**
- `pv_gemm start (0x0730)` → **`Payload : UR4 -1 (inc@0x210)`**

下面拆解 `infer_loop_payload_register()` 与 `infer_single_loop_payload_register()`（[aiket/placement/payload.py](../../aiket/placement/payload.py#L125)）的**五步启发式推导**：

### 第一步：由内向外尝试包围循环

把包围 `site_pc` 的循环区间按 `tail - head` 从小到大排序依次尝试。如果内层循环**任何一步推断失败**（不仅限于找不到 `for` 语句），都会继续向外层循环尝试，并把排序中已检查且严格包含于当前外层的内层区间记为 `inner_loops` 以便排除干扰。

### 第二步：在引用到的源码行里找 `for (... <var> = <int_init>; ...)`

`find_for_loop_init_line()` 优先遍历循环体（排除 `inner_loops`），再遍历循环头前的 `12 × 16` 字节线性窗口，读出 `row.frames` 指向的磁盘源码行，要求**同一行内能正则匹配到整型字面量初值加分号**（如 `for (int kv = 0;`）。

### 第三步：在循环头前 `12 × 16` 字节线性窗口收集初始化寄存器

扫描 `[max(0, loop_head - 12*16), loop_head)` 里的三种常量初始化形态：`UMOV URd, URZ|imm`、`MOV Rd, RZ|imm`、`IMAD.MOV* Rd, RZ, RZ, RZ|imm`，记录 `(kind, reg) -> init_val`。

### 第四步：在循环体内筛选唯一的常量步长自增指令

在 `[loop_head .. loop_tail]` 内（跳过 `inner_loops` 和属于其他 `for` 变量的行），只精确识别三种 opcode，且允许 `UIADD3` / `IADD3` 带有 0–2 个谓词目的操作数（如 `UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ`）：
- `UIADD3 URd, [UP?, [UP?,]] URd, ±step, URZ`（要求 `step != 0`）
- `IADD3 Rd, [P?, [P?,]] Rd, ±step, RZ`（要求 `step != 0`）
- `VIADD Rd, Rd, ±step`（要求 `step != 0`）

要求该寄存器在第三步线性窗口里的初值恰好等于 `init_val`。优先只看 `-lineinfo` 归属 `for_line` 的候选 `on_for_line`；若为空且 `for` 行出现在循环体内，再看 `any_in_loop`。**必须恰好只有 1 条候选（`len(unique_regs) == 1 and len(chosen_pool) == 1`）**——哪怕是同一个寄存器在循环体里出现了两条自增指令，也会直接放弃并返回 `None`（保留默认零载荷并发出告警）。

### 第五步：为什么推出 `UR4 - 1`——以及它何时成立、何时失准？

核心计算只有一行（[aiket/placement/payload.py](../../aiket/placement/payload.py#L223)）：

```python
kind, reg_num, inc_pc, step = chosen_pool[0]
addend = -step if site_pc > inc_pc else 0
```

在 `mla_decode.cu` 里，当本轮 `kv` 的最后一次业务读取完成后，编译器为了提前准备下轮循环条件判断，常会把 `UIADD3 UR4, UR4, 0x1, URZ` 提前调度到循环体中前段（例如 `0x210`）：

```text
循环入口 (0x180)：UR4 刚被初始化为 0
  ├──► [站点 1] qk_gemm start (site_pc = 0x180 <= 0x210)  ──► addend = 0（读 UR4 = 0，还原为 0）
  ├──  /*0210*/ UIADD3 UR4, UR4, 0x1, URZ                  ◄── 提前自增！UR4 变成 1
  ├──► [站点 3] softmax start (site_pc = 0x660 > 0x210)   ──► addend = -1（读 UR4 = 1，解码加 -1 = 0）
  ├──► [站点 5] pv_gemm start (site_pc = 0x730 > 0x210)   ──► addend = -1（读 UR4 = 1，解码加 -1 = 0）
  └──  /*0970*/ @P0 BRA 0x180
```

这样 GPU 端探针省掉了运行时计算 `UR4 - 1` 的额外算术指令（注：读取 `UR` 载荷本身仍需要 `UR → GPR` 搬运，且普通事件记录仍照常写入），把 `addend = -1` 存在 `patched.json` 里，由离线解码器统一套用 `((raw_payload if has_payload else 0) + addend) & 0xffffffff` 还原（区间采用 `start`/`push` 端点的载荷）。

> **重要边界（启发式成立条件与反例）**：
> `site_pc > inc_pc` **纯粹是比较线性 PC 地址**，并不分析 `inc_pc` 上是否带执行谓词、是否支配 `site_pc`，也不检查 `inc_pc` 和 `site_pc` 之间有没有其他指令改写了同一个寄存器！
> 因此该推导仅在以下条件下准确：**每轮迭代的相关执行路径都会无条件经过这唯一一次自增，且在 `site_pc` 读取前该寄存器未被其他指令覆写**。
> 反例：如果把 `0x20` 的 `UIADD3` 加上谓词 `@UP0 UIADD3 UR4, UR4, 0x1, URZ`，或者在 `0x40` 处再插一条 `UMOV UR4, 0x7`，启发式目前仍会静默绑定 `UR4 -1` 而不报警！遇到复杂控制流时，务必结合 `--dry-run` 与 `nvdisasm` 核对，必要时用 `--payload` 覆写或转第 07 章的双编译哨兵。

---

## 6.5 另外两种 Payload 路径：字面量与 `--payload` 覆写

在 `apply_payload_binding()`（[aiket/placement/payload.py](../../aiket/placement/payload.py#L254)）与 `resolve_line_sites_from_listing()`（[lines.py:388](../../aiket/placement/lines.py#L388)）中，优先级从高到低为：

1. **CLI 显式覆写 `--payload NAME=UR4-1` / `NAME=R12+0`**：按站点 `name` 覆写（同一个 `name` 传多次时最后一项生效），同时作用于范围的 `start`/`end` 两个端点以及非 `sync` 单点；并通过 `validate_register(arch)` 校验寄存器可编码范围（SM90 `UR0..UR62`，SM120 `UR0..UR79`，GPR `R0..R254`）；
2. **纯整型字面量（如 `AIKET_POINT("done", 99)`）**：设置 `payload_register=None, payload_ur=None, payload_addend=99`，不读任何寄存器，离线解码按 `0 + 99` 还原（注：设备端是否能省掉写载荷字的 store，还取决于整份计划是否同时满足 `stop` 模式、无 `sync` 与全站点无寄存器载荷，见第 14 章）；
3. **自动循环变量推断**：仅在源码宏带了 payload 表达式时执行（因此下面示例里只有写了 `kv` 的两个 `start` 绑定了 `UR4`，未传参数的 `end` 保持默认零载荷）；推断失败时保留默认零载荷并发出 `WARNING`。

---

## 6.6 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`，当前环境有可写临时目录。下面是一份手写合成夹具（仅 `BRA` 机器字做真实编码，其余槽位用 `0` 占位，聚焦验证扫描器与推导器）。

实验分两轮：
- **第 1 轮（正常无条件自增）**：验证注释里的假宏被忽略、`qk_gemm` 推出 `UR4`、`softmax` 推出 `UR4 -1`、`done` 推出 `const 99`；
- **第 2 轮（两个边界演示）**：(a) 在 `0x20` 加上谓词 `@UP0` 演示启发式**不会检查谓词**，仍给出 `UR4 -1`；(b) 在循环内再加一条同寄存器 `UIADD3 UR4` 演示**多候选立刻降级为告警**！

```python
from pathlib import Path
import tempfile
from aiket.isa.emit import Control, encode_bra
from aiket.lines import (
    format_line_site_preview,
    resolve_line_sites_from_listing,
    scan_source_markers,
)

cuda_src = """\
// AIKET_START("fake_in_comment", kv);
__global__ void demo(int n) {
    /* AIKET_START("fake_block", kv); */
    for (int kv = 0; kv < n; ++kv) {
        AIKET_START("qk_gemm", kv);
        int x = kv;
        AIKET_END("qk_gemm");

        AIKET_START("softmax", kv);
        int y = x + 1;
        AIKET_END("softmax");
    }
    AIKET_POINT("done", 99);
}
"""

with tempfile.TemporaryDirectory() as tmp:
    cu_path = Path(tmp) / "demo.cu"
    cu_path.write_text(cuda_src)
    ranges, points = scan_source_markers([cu_path])
    print("Scanned ranges:", [(r.name, r.start_line, r.end_line, r.start_payload_expr) for r in ranges])
    print("Scanned points:", [(p.name, p.phase, p.line, p.payload_expr) for p in points])

    words = [0] * 7
    words[5] = encode_bra(0, False, 0x50, 0x10, Control())
    text_bytes = b"".join(w.to_bytes(16, "little") for w in words)

    def make_listing(inc_line: str, extra_inc: str = "FADD R7, R6, R4 ;") -> str:
        return f"""
        .section .text.demo,"ax",@progbits
demo:
        //## File "{cu_path}", line 4
        /*0000*/ UMOV UR4, URZ ;
        //## File "{cu_path}", line 6
        /*0010*/ LDG.E R4, [R2.64] ;
        //## File "{cu_path}", line 4
        /*0020*/ {inc_line}
        //## File "{cu_path}", line 10
        /*0030*/ MUFU.EX2 R6, R4 ;
        //## File "{cu_path}", line 4
        /*0040*/ {extra_inc}
        //## File "{cu_path}", line 4
        /*0050*/ @P0 BRA `(.L_x_1) ;
        //## File "{cu_path}", line 14
        /*0060*/ EXIT ;
"""

    plan = resolve_line_sites_from_listing(
        make_listing("UIADD3 UR4, UR4, 0x1, URZ ;"), "demo", text_bytes, ranges=ranges, points=points
    )
    print("\n--- Round 1: Normal unconditional increment ---")
    print(format_line_site_preview(plan))

    # 反例 A：给自增加上 @UP0 谓词，观察启发式仍返回 UR4 -1（无告警）
    plan_pred = resolve_line_sites_from_listing(
        make_listing("@UP0 UIADD3 UR4, UR4, 0x1, URZ ;"), "demo", text_bytes, ranges=ranges, points=points
    )
    sm_pred = plan_pred["sites"][2]
    print("\n--- Round 2A: Predicated @UP0 UIADD3 (heuristic caveate) ---")
    print("softmax start:", sm_pred.get("payload_ur"), sm_pred.get("payload_addend"), sm_pred["source_resolution"]["warnings"])

    # 反例 B：循环内出现两条同寄存器 UIADD3 UR4，唯一性校验立刻拒绝并告警
    plan_dup = resolve_line_sites_from_listing(
        make_listing("UIADD3 UR4, UR4, 0x1, URZ ;", "UIADD3 UR4, UR4, 0x1, URZ ;"),
        "demo", text_bytes, ranges=ranges, points=points,
    )
    sm_dup = plan_dup["sites"][2]
    print("--- Round 2B: Two UIADD3 UR4 candidates (rejected safely) ---")
    print("softmax start:", sm_dup.get("payload_ur"), sm_dup.get("payload_addend"), sm_dup["source_resolution"]["warnings"])
```

预期输出：

```text
Scanned ranges: [('qk_gemm', 5, 7, 'kv'), ('softmax', 9, 11, 'kv')]
Scanned points: [('done', 'mark', 13, '99')]

--- Round 1: Normal unconditional increment ---
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo   Sites : 5

[1] qk_gemm start  (demo.cu:macro L5 -> L6)
    PC      : 0x0010  (loop: 0x10..0x50)
    Prev    : /*0000*/ UMOV UR4, URZ  [demo.cu:4]
    At PC   : /*0010*/ LDG.E R4, [R2.64]  [demo.cu:6]  <-- probe inserted BEFORE this
    Source  : 6 | int x = kv;
    Payload : UR4 (inferred from loop 'kv' at demo.cu:4 (inc@0x20))

[2] qk_gemm end  (demo.cu:macro L7 -> L6)
    PC      : 0x0020  (loop: 0x10..0x50)
    Prev    : /*0010*/ LDG.E R4, [R2.64]  [demo.cu:6]
    At PC   : /*0020*/ UIADD3 UR4, UR4, 0x1, URZ  [demo.cu:4]  <-- probe inserted BEFORE this
    Source  : 6 | int x = kv;

[3] softmax start  (demo.cu:macro L9 -> L10)
    PC      : 0x0030  (loop: 0x10..0x50)
    Prev    : /*0020*/ UIADD3 UR4, UR4, 0x1, URZ  [demo.cu:4]
    At PC   : /*0030*/ MUFU.EX2 R6, R4  [demo.cu:10]  <-- probe inserted BEFORE this
    Source  : 10 | int y = x + 1;
    Payload : UR4 -1 (inferred from loop 'kv' at demo.cu:4 (inc@0x20))

[4] softmax end  (demo.cu:macro L11 -> L10)
    PC      : 0x0040  (loop: 0x10..0x50)
    Prev    : /*0030*/ MUFU.EX2 R6, R4  [demo.cu:10]
    At PC   : /*0040*/ FADD R7, R6, R4  [demo.cu:4]  <-- probe inserted BEFORE this
    Source  : 10 | int y = x + 1;

[5] done mark  (demo.cu:macro L13 -> L14)
    PC      : 0x0060  (loop: outside loop)
    Prev    : /*0050*/ @P0 BRA `(.L_x_1)  [demo.cu:4]
    At PC   : /*0060*/ EXIT  [demo.cu:14]  <-- probe inserted BEFORE this
    Source  : 14 | }
    Payload : const 99 (zero-overhead literal payload)

Static SASS ranges [start_pc, end_pc)
  qk_gemm [0x10, 0x20)  instructions=1
  softmax [0x30, 0x40)  instructions=1  MUFU.EX2=1

--- Round 2A: Predicated @UP0 UIADD3 (heuristic caveate) ---
softmax start: 4 -1 []
--- Round 2B: Two UIADD3 UR4 candidates (rejected safely) ---
softmax start: None 0 ["payload expr 'kv' could not be uniquely inferred from -lineinfo; pass --payload softmax=R<n>|UR<n> or --marked M.cubin"]
```

留意 Round 1 预览末尾自动附带的 `Static SASS ranges [start_pc, end_pc)`：`softmax [0x30, 0x40)` 确定性地统计出包含 `MUFU.EX2=1`，可作为后续硬件理论周期下界验真的静态依据（详见 [第 22 章](22-reading-production-traces.zh.md)）。

---

## 小结与下一章

本章拆解了单编译零侵入宏的全链路：三类宏族的求值边界、逐行源码扫描器的能力与限制，以及五步循环归纳变量启发式推导和它的成立条件；它产出的结果与第 05 章的 `--range` 一样，最终都收敛为同一份 `sites.json` 契约。

当你需要更高精度的确定性落点、想抓的 payload 是 `U` 中本来就算好的非循环 GPR（或其 `+imm` 仿射偏移），或者手头有一份 `iket-cuda` 编出的 `M.cubin` 时，就需要进入下一章 [07 双编译 `pmevent.mask` 哨兵与 `U <-> M` 上下文指纹匹配](07-sentinel-and-fingerprint-match.zh.md)——记住，双编译的 `M.cubin` 仅用于离线匹配、绝不上 GPU 执行，因此运行时开销与本章单编译完全一致。
