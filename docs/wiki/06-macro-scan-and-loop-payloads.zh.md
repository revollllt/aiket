# 06 零侵入宏扫描与循环归纳变量（Payload）自动推断

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：理解 AIKET 如何同时做到「源码里写语义化宏，但 `nvcc` 编出的 `U.cubin` 零字节变动」，拆解 `scan_source_markers()` 的注释剥离、两遍扫描与配对校验逻辑，并逐行推演最精妙的**循环归纳变量自动推断算法**——彻底搞懂为什么同一轮循环里 `qk_gemm` 绑定 `UR4`，而紧随其后的 `softmax` 和 `pv_gemm` 会自动绑定 `UR4 - 1`。
>
> **对应源码**：[aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket/include/aiket_iket_compat.cuh](../../aiket/include/aiket_iket_compat.cuh)、[aiket/lines.py](../../aiket/lines.py)

---

## 6.1 两个看似矛盾的需求：既要语义稳定，又要编译器「看不见」

第 05 章的 `--range qk_gemm=mla_decode.cu:25-33` 已经能做到零源码修改，但在日常开发调优自己的 CUDA / CUTLASS 内核时，你会很快遇到两个麻烦：

1. **行号会随手改代码而漂移**：只要在文件头部加 3 行调试常量，命令行里所有 `--range` 的行号全部作废；
2. **丢失循环迭代号（Payload）**：一个 Attention 循环跑 32 个 KV block，只用 `--range` 默认记录的 payload 全是 `0`。看到某次 `qk_gemm` 飙到 `545 ns` 时，你无法立刻判断它是冷启动的第 0 轮，还是中间某轮发生 bank conflict。

最直接的念头是在源码里写宏 `AIKET_START("qk_gemm", kv)`——但第 01 章刚说过，**只要宏往 PTX 里塞了指令，就会打断 `ptxas` 调度、抬高寄存器压力**。有没有办法鱼和熊掌兼得？

AIKET 给出的设计巧到令人拍案叫绝：
**把宏在 C++ 预处理器阶段全部变成空气（`do {} while (0)`），让 `nvcc` 编译出 100% 干净的 `U.cubin`；然后由 AIKET 在编译之后，自己去读 `.cu` 源码里的宏行号和变量名，再结合 `-lineinfo` 与 SASS 循环模式把 PC 和寄存器全找回来！**

打个比方：就像在建筑图纸上用**紫外线隐形墨水**标好传感器安装点——施工队（`nvcc`）在普通灯光下完全看不见这些标记，照常盖出结构最稳的房子；验收时质检员（AIKET）打开紫外线灯（源码扫描器），顺着标记对应的房间号（`-lineinfo`）精准贴上传感器。

---

## 6.2 宏在预处理器里如何「人间蒸发」？

打开 [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L88-L91)，单编译模式下使用的四个命名宏定义只有四行：

```cpp
#define AIKET_START(...) do {} while (0)
#define AIKET_END(...)   do {} while (0)
#define AIKET_POINT(...) do {} while (0)
#define AIKET_SYNC(...)  do {} while (0)
```

而在 [aiket/include/aiket_iket_compat.cuh](../../aiket/include/aiket_iket_compat.cuh#L101-L114) 中，只要不开启 `-DAIKET_ENABLE=1`（默认 `-DAIKET_ENABLE=0`），所有 `iket-cuda` 风格宏也同样展开为空操作：

```cpp
#define IKET_DECLARE_START_END(ident, id, name_str, ...) static_assert(true, "")
#define IKET_RANGE_START(ident, ...)                     do {} while (false)
#define IKET_RANGE_END(ident, ...)                       do {} while (false)
#define IKET_RANGE_PUSH(ident, ...)                      do {} while (false)
#define IKET_RANGE_POP()                                 do {} while (false)
```

这意味着你可以把这些宏**长期留在生产代码库里**，完全不用维护两套分支或两份 cubin，也不用担心忘了关宏拖慢线上推理。

---

## 6.3 源码扫描器：`scan_source_markers()` 如何精准提取所有站点

当你执行 `aiket trace --cubin U.cubin --source kernel.cu`（甚至省略 `--source`）时，AIKET 按以下四步把源码里的「隐形标记」翻译成标准的 `LineRangeSpec` / `LinePointSpec` 列表：

```text
  U.cubin (-lineinfo)
        │  若未传 --source，调用 discover_source_files_from_listing()
        ▼  自动过滤 /cuda/、/usr/ 与 aiket_*.cuh，找回本机可读的用户 .cu/.cuh
  读取源码文本
        │  _strip_c_comments()
        ▼  把 // 和 /* ... */ 替换成等长空格，同时严格保留每一个 \n（行号零偏移！）
  Pass 1：收集声明映射
        │  AIKET_DECLARE_RANGE / AIKET_DECLARE_POINT / IKET_DECLARE_*
        ▼  建立 ID / 标识符 ──► 人类可读阶段名
  Pass 2：逐行按列偏移扫描调用点并配对
        │  AIKET_START / END（按名称 FIFO 配对）
        │  IKET_RANGE_PUSH / POP（全局 LIFO 栈配对）
        ▼  AIKET_POINT / AIKET_SYNC（单点）
  产出 LineRangeSpec[] + LinePointSpec[]（origin='source_macro'）
```

精读 [aiket/lines.py](../../aiket/lines.py#L763-L986) 里三个体现工程细心之处的设计：

1. **为什么 `_strip_c_comments()` 要专门维护 `in_str` / `in_chr` 状态机，而不能直接用正则删注释？**
   如果代码里有一句 `AIKET_START("path/*not_comment*/")` 或者 `const char* url = "http://..."`，简单正则会把引号里的 `//` 和 `/*` 误当成注释删掉！此外，跨行 `/* ... */` 注释里的每一个 `\n` 都必须原样保留为 `\n`，才能保证注释后面每一行的行号与 `nvcc -lineinfo` 丝毫不差。
2. **同一行写了多个宏怎么办？**
   Pass 2 先把同一行命中的所有宏按起始列号 `m.start()` 排序，再依次入队/出栈，所以像 `AIKET_START("a"); work(); AIKET_END("a");` 写在同一行也能正确配对。
3. **两套配对模型 + 零容忍报错**：
   - `AIKET_START("x")` / `AIKET_END("x")` 与 `IKET_RANGE_START` / `IKET_RANGE_END` 按事件名各自维护队列（`open_named[name]`），支持交错重叠区间（例如 `WG0` 的 softmax 和 `WG1` 的 PV 交叉）；
   - `IKET_RANGE_PUSH` / `IKET_RANGE_POP` 维护经典后进先出栈（`open_push_stack`）；
   - 文件扫描结束如果还有未闭合的 `start`/`push`，或中途出现多余的 `end`/`pop`，立刻抛 `ValueError` 报错，绝不默默跳过。
4. **过滤无意义的 `0` payload**：`_clean_payload_expr()` 会把 `0`、`0u`、`0UL` 归为 `None`（默认零载荷），避免去无谓地搜索一个并不存在的循环变量。

---

## 6.4 核心算法精读：如何不改一行机器码，自动猜出 `kv` 放在哪个寄存器？

现在进入本章最精彩的部分。看回 `examples/mla_decode/mla_decode.cu` 的循环结构：

```cpp
#pragma unroll 1
for (int kv = 0; kv < num_kv_blocks; ++kv) {     // 第 23 行
    AIKET_START("qk_gemm", kv);                  // 第 24 行 -> 吸附到第 25 行 PC 0x0180
    int page_id = block_pages[kv];               // 第 25 行
    // ... QK 计算 ...
    AIKET_END("qk_gemm");                        // 第 34 行 -> PC 0x0660

    AIKET_START("softmax", kv);                  // 第 36 行 -> 吸附到第 37 行 PC 0x0660
    // ... softmax ...
    AIKET_END("softmax");                        // 第 46 行 -> PC 0x0720

    AIKET_START("pv_gemm", kv);                  // 第 48 行 -> 吸附到第 49 行 PC 0x0730
    // ... PV 计算 ...
    AIKET_END("pv_gemm");                        // 第 58 行 -> PC 0x0950
}
```

因为 `AIKET_START("qk_gemm", kv)` 在编译前被删掉了，**`U.cubin` 里完全没有「记录 `kv`」的痕迹**，而且 `-lineinfo` 只记录行号，**不记录变量名到寄存器的映射表**（那是 `-G` 才有的 DWARF location list）。

那 AIKET 是怎么在 `--dry-run` 时神奇地报出：
- `qk_gemm start (0x0180)` → **`Payload : UR4`**
- `softmax start (0x0660)` → **`Payload : UR4 -1 (inc@0x210)`**
- `pv_gemm start (0x0730)` → **`Payload : UR4 -1 (inc@0x210)`**

答案藏在 `_infer_loop_payload_register()` 与 `_infer_single_loop_payload_register()`（[aiket/lines.py](../../aiket/lines.py#L433-L556)）的**五步结构化推断**里！

### 第一步：先按「由内向外」遍历包围当前站点的自然循环

如果代码有两层嵌套循环（外层 `for (int tile = 0; ...)`，内层 `for (int kv = 0; ...)`），站点在最内层循环里。AIKET 先把包围当前 `site_pc` 的循环按跨度 `tail - head` 从小到大排序：
- 先检查最内层循环，如果它的源码里写着 `for (... kv = 0; ...)`，就锁定最内层；
- 如果站点传的 payload 是外层变量 `tile`，内层找不到 `for (... tile = ...)`，就自动往外一层找，同时把已检查过的内层循环记录为 `inner_loops` 以便后续排除干扰！

### 第二步：在源码里确认 `for (... <var> = <init_val>; ...)` 的初始值

`_find_for_loop_init_line()` 扫描循环体内（优先）或循环前 12 条指令（preheader）引用到的所有源码行，用正则匹配：

```python
for_re = re.compile(
    rf'\bfor\s*\([^;]*\b{re.escape(var_name)}\s*=\s*(-?(?:0x[0-9a-fA-F]+|\d+))\s*;'
)
```

在 `mla_decode.cu` 中，它命中第 23 行 `for (int kv = 0; kv < num_kv_blocks; ++kv)`，拿到三个铁证：
- 变量名：`kv`
- 声明行：`mla_decode.cu:23`
- 初始值：`init_val = 0`

### 第三步：在 Preheader（循环头前 12 条指令）里搜集所有初始化寄存器

进入循环之前，编译器必须把循环计数器设为 `init_val`（`0`）。AIKET 扫描 `[loop_head - 12*16, loop_head)` 窗口里的常量初始化指令：
- `UMOV UR4, URZ` → 记录 `('UR', 4) = 0`
- `MOV R5, RZ` 或 `IMAD.MOV.U32 R5, RZ, RZ, RZ` → 记录 `('R', 5) = 0`

### 第四步：在循环体内搜集「常量步长自增」候选并做唯一性校验

在 `[loop_head .. loop_tail]` 内，跳过嵌套内层循环 `inner_loops` 和属于其他 `for` 变量的行，寻找以下三种规范的常量步长自增指令（[aiket/lines.py](../../aiket/lines.py#L349-L357)）：

```text
UIADD3 URd, [UP?,] URd, ±step, URZ     (Uniform 寄存器自增，如 UIADD3 UR4, UR4, 0x1, URZ)
IADD3  Rd,  [P?,]  Rd,  ±step, RZ      (GPR 自增，如 IADD3 R5, R5, 0x1, RZ)
VIADD  Rd,  Rd,    ±step               (简化整数加)
```

并且要求**该寄存器在 preheader 里的初值恰好等于源码的 `init_val`**！

接下来 AIKET 采用「严格唯一性原则」：
- 优先只看 `-lineinfo` 恰好归属在 `for_line`（第 23 行）上的自增指令 `on_for_line`；
- 如果找不到，且 `for` 语句本身在循环体出现过，再退到循环体其他行 `any_in_loop`；
- **只有当候选池里恰好只有 1 个唯一寄存器（`len(unique_regs) == 1 and len(chosen_pool) == 1`）时才采纳！** 如果有两个不同的寄存器都从 0 开始加 1（存在歧义），AIKET 宁可返回 `None` 并发出告警提示你手动传 `--payload` 或用第 07 章的双编译哨兵，绝不盲猜！

### 第五步：揭秘最关键的一行代码——为什么是 `UR4 - 1`？

看到 [aiket/lines.py](../../aiket/lines.py#L529) 这一行，一切豁然开朗：

```python
kind, reg_num, inc_pc, step = chosen_pool[0]
addend = -step if site_pc > inc_pc else 0
```

**为什么编译器会在循环体刚开始就把 `kv++` 给做了？** 因为在 GPU `-O3` 调度里，循环变量 `kv` 一旦被 `block_pages[kv]`（第 25 行）用来算完地址，后面的 `softmax` 和 `pv_gemm` 根本不再用 `kv`！为了提前准备下轮循环条件判断（隐藏 `UIADD3` → `UISETP` 的指令延迟），`ptxas` 经常把 `UIADD3 UR4, UR4, 0x1, URZ` 提前调度到循环体靠前的位置（比如 `0x210`）！

画一张单轮迭代（以第 0 轮 `kv = 0` 为例）的 `UR4` 数值演变图，一眼看穿：

```text
循环入口 (0x180)：UR4 刚被初始化为 0
  │
  ├──► [站点 1] qk_gemm start (site_pc = 0x180)
  │             0x180 <= 0x210 ──► addend = 0
  │             探针读 UR4 = 0，解码值 = 0 + 0 = 0  ✓
  │
  ├──  /*0210*/ UIADD3 UR4, UR4, 0x1, URZ   ◄── 编译器提前执行了 kv++！此时 UR4 已经变成 1！
  │
  ├──► [站点 3] softmax start (site_pc = 0x660)
  │             0x660 > 0x210  ──► addend = -1
  │             探针零开销直接写原始 UR4 (= 1)，离线解码时加上 addend (-1) = 0  ✓
  │
  ├──► [站点 5] pv_gemm start (site_pc = 0x730)
  │             0x730 > 0x210  ──► addend = -1
  │             探针零开销直接写原始 UR4 (= 1)，离线解码时加上 addend (-1) = 0  ✓
  │
  └──  /*0970*/ @P0 BRA 0x180（进入第 1 轮，此时 UR4 恰好是 1！）
```

留意这个设计的巧妙之处：**探针本身在 GPU 上根本不需要额外插一条减法指令去算 `UR4 - 1`**！GPU 端直接把寄存器里的原值 `UR4` 写进 `trace.bin`，把 `payload_addend = -1` 记在 `patched.json` 里，由 CPU 端解码器在还原时做一次 `+ (-1)` 偏移即可——**零 GPU 指令成本，百分百还原真实迭代号**！

---

## 6.5 另外两种零成本 Payload 路径：字面量与显式 `--payload`

在 `_apply_payload_binding()`（[aiket/lines.py](../../aiket/lines.py#L559-L611)）中，AIKET 按优先级依次处理三种 payload 来源：

1. **最高优先级：CLI 显式覆写 `--payload NAME=UR4-1` 或 `NAME=R12+0`**
   - 适合自动推断遇到歧义或 Triton/第三方核没有源码宏的场景；
   - 通过 `PayloadOverride.validate_register(arch)` 做架构边界校验（SM90 允许 `UR0..UR62`，SM120 允许 `UR0..UR254`；GPR 均允许 `R0..R254`）。
2. **整型字面量：`AIKET_START("epilogue", 42)`**
   - 直接正则命中纯整数（含十六进制 `0x2A`），设置 `payload_register=None, payload_ur=None, payload_addend=42`；
   - GPU 探针甚至不读任何寄存器，离线解码时直接还原为常量 `42`，真正做到零运行开销。
3. **自动循环变量推断（如上文 6.4 节）**
   - 若遇到复杂表达式（例如 `req_id * 1024 + split_idx`）导致无法单靠循环归纳唯一推断，AIKET 会清晰给出告警并引导你使用 `--payload` 或进入第 07 章的双编译哨兵模式 `--marked M.cubin`。

---

## 6.6 动手小实验（纯 CPU 即可运行）

运行下面这段完整可执行的 Python 脚本：我们把一份带注释干扰、带 `AIKET_START/END` 宏和 `for (int kv = 0; ...)` 的临时 CUDA 源码交给 `scan_source_markers()`，再喂给 `resolve_line_sites_from_listing()`，亲眼看它如何自动剥离注释、配对起止宏，并在遇到提前 `UIADD3 UR4, UR4, 0x1, URZ` 时自动推导出 `UR4` 和 `UR4 -1`！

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
// AIKET_START("fake_in_comment", kv);  <- 注释里的假宏必须被忽略
__global__ void demo(int n) {
    /* 多行注释
       AIKET_START("fake_block", kv);
    */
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

    # 构造 7 条指令：0x00 初始化 UR4=0；0x10..0x50 是循环体，0x20 提前把 UR4 += 1；0x50 跳回 0x10
    words = [0] * 7
    words[5] = encode_bra(0, False, 0x50, 0x10, Control())
    text_bytes = b"".join(w.to_bytes(16, "little") for w in words)

    listing = f"""
        .section .text.demo,"ax",@progbits
demo:
        //## File "{cu_path}", line 6
        /*0000*/ UMOV UR4, URZ ;
        //## File "{cu_path}", line 8
        /*0010*/ LDG.E R4, [R2.64] ;
        //## File "{cu_path}", line 6
        /*0020*/ UIADD3 UR4, UR4, 0x1, URZ ;
        //## File "{cu_path}", line 12
        /*0030*/ MUFU.EX2 R6, R4 ;
        //## File "{cu_path}", line 12
        /*0040*/ FADD R7, R6, R4 ;
        //## File "{cu_path}", line 6
        /*0050*/ @P0 BRA `(.L_x_1) ;
        //## File "{cu_path}", line 16
        /*0060*/ EXIT ;
    """
    plan = resolve_line_sites_from_listing(listing, "demo", text_bytes, ranges=ranges, points=points)
    print()
    print(format_line_site_preview(plan))
```

预期输出：

```text
Scanned ranges: [('qk_gemm', 7, 9, 'kv'), ('softmax', 11, 13, 'kv')]
Scanned points: [('done', 'mark', 15, '99')]

AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo   Sites : 5

[1] qk_gemm start  (demo.cu:macro L7 -> L8)
    PC      : 0x0010  (loop: 0x10..0x50)
    Prev    : /*0000*/ UMOV UR4, URZ  [demo.cu:6]
    At PC   : /*0010*/ LDG.E R4, [R2.64]  [demo.cu:8]  <-- probe inserted BEFORE this
    Source  : 8 | int x = kv;
    Payload : UR4 (inferred from loop 'kv' at demo.cu:6 (inc@0x20))

[2] qk_gemm end  (demo.cu:macro L9 -> L8)
    PC      : 0x0020  (loop: 0x10..0x50)
    Prev    : /*0010*/ LDG.E R4, [R2.64]  [demo.cu:8]
    At PC   : /*0020*/ UIADD3 UR4, UR4, 0x1, URZ  [demo.cu:6]  <-- probe inserted BEFORE this
    Source  : 8 | int x = kv;

[3] softmax start  (demo.cu:macro L11 -> L12)
    PC      : 0x0030  (loop: 0x10..0x50)
    Prev    : /*0020*/ UIADD3 UR4, UR4, 0x1, URZ  [demo.cu:6]
    At PC   : /*0030*/ MUFU.EX2 R6, R4  [demo.cu:12]  <-- probe inserted BEFORE this
    Source  : 12 | int y = x + 1;
    Payload : UR4 -1 (inferred from loop 'kv' at demo.cu:6 (inc@0x20))

[4] softmax end  (demo.cu:macro L13 -> L12)
    PC      : 0x0050  (loop: 0x10..0x50)
    Prev    : /*0040*/ FADD R7, R6, R4  [demo.cu:12]
    At PC   : /*0050*/ @P0 BRA `(.L_x_1)  [demo.cu:6]  <-- probe inserted BEFORE this
    Source  : 12 | int y = x + 1;

[5] done mark  (demo.cu:macro L15 -> L16)
    PC      : 0x0060  (loop: outside loop)
    Prev    : /*0050*/ @P0 BRA `(.L_x_1)  [demo.cu:6]
    At PC   : /*0060*/ EXIT  [demo.cu:16]  <-- probe inserted BEFORE this
    Source  : 16 | }
    Payload : const 99 (zero-overhead literal payload)
```

看这 5 个站点，注释里的假宏全部被无视，第 1 站拿到了 `UR4`，越过 `0x20` 提前自增后的第 3 站自动变成了 `UR4 -1`，第 5 站自动识别为 `const 99`！

---

## 6.7 自检思考题

1. 如果循环写成倒计数 `for (int kv = 7; kv >= 0; --kv)`（preheader 里是 `UMOV UR4, 0x7`，循环体里是 `UIADD3 UR4, UR4, -0x1, URZ` 在 `0x20` 处），那么落在 `0x30` 处的站点推导出的 `payload_addend` 会是多少？（提示：看公式 `addend = -step if site_pc > inc_pc else 0`！）
2. 为什么 `_infer_single_loop_payload_register()` 只扫描 `loop_head` 之前 12 条指令的 preheader？如果一个超长内核把 `UMOV UR4, URZ` 提前到了更远的地方，结果会怎样？开发者该如何补救？
3. 为什么 `scan_source_markers()` 对 `AIKET_START/END` 采用按名称的 FIFO 队列，而对 `IKET_RANGE_PUSH/POP` 采用全局 LIFO 栈？

---

## 小结与下一章

本章我们打通了零编译侵入宏的完整链路：从预处理器「隐形化」、注释安全的两遍源码扫描，到无需任何运行期开销的循环归纳变量推断与 `addend = -step` 偏移补偿。

但如果你的 payload 根本不是循环计数器，而是一个复杂 C++ 表达式（例如 `req_id * 1024 + split_idx`），或者你手里有一份用 `iket-cuda` 编好的 `M.cubin`，单靠 `-lineinfo` 已经无力推断这个表达式落在哪个寄存器里。下一章 [07 双编译 `pmevent.mask` 哨兵与 `U <-> M` 上下文指纹匹配](07-sentinel-and-fingerprint-match.zh.md) 将揭示 AIKET 如何用「两行不访存的幽灵哨兵指令 + 多维度指令指纹打分 + 寄存器重命名投票」把复杂表达式精准搬回干净的 `U.cubin`！
