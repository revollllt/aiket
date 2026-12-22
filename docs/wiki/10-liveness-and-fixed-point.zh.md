# 10 寄存器活性分析（Liveness）：谓词语义、循环回边与多轮不动点手推演

> 语言：**中文** | [English](10-liveness-and-fixed-point.md) | [目录首页](README.zh.md)
>
> **本章目标**：建立寄存器活性分析（Liveness Analysis）的清晰直觉，掌握反向不动点方程，彻底理解「为什么带谓词的写入（`@P0 MOV R2, R3`）**绝不能**杀死（kill）`R2` 的活性」，逐轮手推一个带循环回边的真实多轮收敛表，并看清 AIKET 在调用活性分析前后的两个关键工程细节（`payload_reads` 注入与 `PC 0x0` 回边特例）。
>
> **对应源码**：[aiket/isa/flow.py](../../aiket/isa/flow.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)

---

## 10.1 什么是「活性」？用路口的共享白板秒懂

想象一栋大楼里每个楼层拐角挂着一块共享白板（寄存器 `R2`）。此时你在 `0x20` 号拐角想临时借用 `R2` 写个时间戳——**擦掉白板上原来的数字安全吗？**

判断标准只有一句大白话：
**从当前位置出发，沿着未来所有可能走到的路线，会不会有哪怕一个人，在白板被彻底重写之前，还要来读现在上面写着的旧数字？**

- 如果**会** → 这个寄存器在当前指令执行**前**是**活的（Live）**，探针绝不能碰它；
- 如果**所有未来路径**要么再也不读它，要么在读它之前必定先把它彻底重写覆盖 → 它在当前位置是**逻辑死的（Dead）**，成为零额外 GPR 借用的第一道候选！

记住这句话：**活性分析永远「向后看未来」，所以信息在控制流图上是从出口往入口**逆向传播**的。**

---

## 10.2 反向数据流方程与最容易写错的「谓词陷阱」

[`register_liveness()`](../../aiket/isa/flow.py#L199-L216) 可以直接复用已有的控制流图。下面展示省略可选参数的算法。

```python
def register_liveness(instructions: Sequence[Instruction | PredicateInstruction]) -> dict[int, frozenset[str]]:
    """Backward fixed point over exactly the operand domain of the decoder."""
    successors = control_flow(instructions)
    live: dict[int, frozenset[str]] = {instruction.pc: frozenset() for instruction in instructions}
    changed = True
    while changed:
        changed = False
        for instruction in reversed(instructions):
            outgoing = frozenset().union(*(live[pc] for pc in successors[instruction.pc]))
            killed = instruction.writes if instruction.predicate is None else frozenset()
            incoming = instruction.reads | (outgoing - killed)
            changed |= incoming != live[instruction.pc]
            live[instruction.pc] = incoming
    return live
```

把它写成标准的数学方程，`live[pc]` 表示**执行 `pc` 这条指令之前（Before `pc`）**的活寄存器集合 `IN(pc)`：

```text
OUT(pc)  = ⋃_{s ∈ succ(pc)} IN(s)                     （并集：只要任意一条后继路径要读，就算活）
KILL(pc) = writes(pc)   若 predicate(pc) is None      （仅无条件写入才能杀死旧值！）
         = ∅            若 predicate(pc) is not None  （带谓词写入绝不能杀死旧值！）
IN(pc)   = reads(pc) ∪ (OUT(pc) - KILL(pc))           （本指令要读的，加上后续要读且未被本指令杀死的）
```

### 为什么带谓词的写入（`@P0 MOV R2, R3`）必须设 `KILL = ∅`？

这是 GPU 汇编分析与普通无谓词 CPU IR 最大的区别之一。看下面这两条指令：

```text
  0x10: @P0 MOV R2, R3     # 只有 P0 == True 的线程才会覆盖 R2！
  0x20: FADD R4, R2, R5    # 所有线程都要读 R2！
```

- 对 `P0 == True` 的线程，`0x10` 确实用 `R3` 覆写了 `R2`；
- 但对 **`P0 == False` 的线程**，`0x10` 被硬件跳过变成空操作，它们到了 `0x20` 读到的仍然是 **`0x10` 之前 `R2` 里存的旧值**！

因此，如果在 `0x10` 之前插探针并把 `R2` 当成死寄存器借走，`P0 == False` 的线程就会算错！只有在 **`instruction.predicate is None`**（无条件写入，32 个活跃线程必定覆盖 `R2`）时，`R2` 才允许进入 `KILL` 集合。

---

## 10.3 多轮不动点手推演：为什么循环必须算多遍？

只要图中每条后继边的目标 PC 都大于当前 PC（无任何指向更低 PC 的边），按 `reversed(instructions)` 从出口往入口扫一遍就能算完。**但只要图里出现向低地址的边（最常见的是循环回边，或编译器重排后的基本块），一遍逆序扫描是不够的！**

我们拿一个 6 条指令的真实小循环逐轮手推一遍（循环体在 `0x10..0x40`，`0x40` 跳回 `0x10`）：

```text
  0x00: MOV R1, R0          # 入口初始化 R1（循环内每轮累加用）
  ┌──► 0x10: FADD R1, R1, R2    # 读 R1, R2；无条件写 R1
  │    0x20: @P0 MOV R2, R3     # 条件写 R2（读 P0, R3；KILL = ∅！）
  │    0x30: IADD3 R5, R5, -1, RZ  # 循环计数 R5 递减
  └─── 0x40: @P1 BRA 0x10       # 回边跳回 0x10，或顺序落到 0x50
  0x50: STG.E [R6.64], R1   # 退出前写出最终 R1（读 R6, R7, R1）
  0x60: EXIT
```

初始所有 `IN(pc) = ∅`。开始逆序（`0x60 → 0x00`）迭代：

### 第 1 轮逆序扫描（此时 `0x40` 回边看向 `IN(0x10)` 还是空的 `∅`！）

| PC | 后继 | `OUT` | `KILL` | `IN = reads ∪ (OUT - KILL)` | 本轮发生了什么 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0x60` | `∅` | `∅` | `∅` | `∅` | 出口 |
| `0x50` | `0x60` | `∅` | `∅` | `{R1, R6, R7}` | `STG` 读地址与数据 |
| `0x40` | `0x10, 0x50` | `{R1, R6, R7}` | `∅` | `{P1, R1, R6, R7}` | `IN(0x10)` 此时还是 `∅`，回边需求还没传过来！ |
| `0x30` | `0x40` | `{P1, R1, R6, R7}` | `{R5}` | `{P1, R1, R5, R6, R7}` | `IADD3` 既读又写 `R5` |
| `0x20` | `0x30` | `{P1, R1, R5, R6, R7}` | **`∅`（带谓词！）** | `{P0, P1, R1, R3, R5, R6, R7}` | 注意 `R2` 此轮还没从回边传回来 |
| `0x10` | `0x20` | `{P0, P1, R1, R3, R5, R6, R7}` | `{R1}` | `{P0, P1, R1, R2, R3, R5, R6, R7}` | `0x10` 读 `R2`！现在 `IN(0x10)` 终于含 `R2` 和 `P0, R3` 了 |
| `0x00` | `0x10` | `{P0, P1, R1, R2, R3, R5, R6, R7}` | `{R1}` | `{P0, P1, R0, R2, R3, R5, R6, R7}` | `MOV R1, R0` 杀死 `R1`、引入 `R0` |

**第 1 轮结束后 `changed = True`！** 留意第 1 轮里 `0x20`、`0x30`、`0x40` 都**还不知道**下一轮循环开头的 `0x10` 需要读 `R2`、`P0`、`R3` 和 `R5`！

### 第 2 轮逆序扫描（回边把 `IN(0x10)` 的需求灌回 `0x40 → 0x30 → 0x20`！）

| PC | 本轮 `OUT` 新增了什么 | 更新后的 `IN` |
| :--- | :--- | :--- |
| `0x40` | 并入 `IN(0x10)` 新增 **`{P0, R2, R3, R5}`** | `{P0, P1, R1, R2, R3, R5, R6, R7}` |
| `0x30` | 继承新增 `{P0, R2, R3}` | `{P0, P1, R1, R2, R3, R5, R6, R7}` |
| `0x20` | 继承新增 `{R2}`；因为 **`KILL = ∅`**，`R2` 没被杀掉！ | **`{P0, P1, R1, R2, R3, R5, R6, R7}`** |
| `0x10` | 集合未变 | 不变 |
| `0x00` | 集合未变 | 不变 |

### 第 3 轮逆序扫描（收敛检查）

所有 7 个 PC 的 `IN(pc)` 都与第 2 轮完全相同，`changed = False`，算法在有限步内必然终止（因为寄存器集合有限且每轮单调增长）！

现在对比一个关键结果：
- 在 `0x20: @P0 MOV R2, R3` 之前：**`R2` 依然在 `IN(0x20)` 里**（不能借用！）；
- 如果把 `0x20` 改成**无谓词** `MOV R2, R3`，那么 `KILL(0x20) = {R2}`，`R2` 就会在 `0x20` 被杀死——此时 `IN(0x20)` 里**不含 `R2`**（逻辑死），但 `IN(0x10)` 依然含 `R2`（因为 `0x10` 要读 `R2`）！

---

## 10.4 AIKET 实战中的两个关键工程细节

懂了标准教科书算法后，看 [aiket/instrumentation/scratch.py](../../aiket/instrumentation/scratch.py#L244) 里两个直接关系到真卡正确性的实战处理：

### 细节 1：先把站点的 Payload 寄存器注入 `reads`，再算活性！

假设你在 `0x30` 插了一个探针记录 `payload_register = R14`，而业务代码在 `0x30` 之后再也不读 `R14` 了。如果直接对原内核跑 `register_liveness()`，`live[0x30]` 里会不含 `R14`——随后探针选临时寄存器时就可能把 `R14` 挑出来当 `r_clk`，一写时间戳就把待记录的 payload 给覆盖了！

因此 [aiket/instrumentation/scratch.py](../../aiket/instrumentation/scratch.py#L244) 在跑活性分析前，先把每个观测站点的 `payload_register` / `payload_ur` 并入对应 `row.reads`：

```python
live = register_liveness([
    replace(row, reads=row.reads | payload_reads.get(row.pc, frozenset()))
    for row in rows
])
```

顺便一提，这一步连同 `standalone.py:984`（`unavailable.add(payload_name)`）一起形成了双重保险：哪怕站点被局部微移到相邻 PC，payload 寄存器也绝不会被探针自己当成 scratch 覆写。

### 细节 2：当循环回边直接跳回 `PC 0x0` 时，`INIT` 探针为什么反而不用避开 `live[0x0]`？

这是一个非常真实的生产内核现象（在紧致循环的 Triton / CUDA 内核中出现过）：编译器有时把循环头直接排在 `PC 0x0`，末尾的 `@P0 BRA 0x0` 直接跳回 `PC 0x0`！

此时 `live[0x0]` 会把整个循环体的所有活寄存器都算进来——仿佛内核入口一个空闲寄存器都没有。但请想清楚硬件实际执行的先后顺序：
- `INIT` 探针被插在**硬件内核入口之前**，而回边 `@P0 BRA 0x0` 经重定位后会跳到 `branch_entry_map[0]`——也就是 **`INIT` 之后、原 `PC 0x0` 之前**（如果用户在 `PC 0x0` 恰好还放了一个事件探针，回边会先经过该事件探针，再执行 `pc_map[0]` 处的原指令！）；
- 也就是说，**`INIT` 在整个内核生命周期里只在最初启动那一刻执行 1 次**，此时没有任何业务指令跑过，GPR 和谓词上还不存在业务活值！

因此 [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py#L203) & [standalone.py:226](../../aiket/instrumentation/standalone.py#L226) 显式检测 `entry_is_branch_target = any(0 in targets for targets in successors.values())`：一旦为真，入口 `INIT` 的 `entry_unavailable` 设为空集（同时 `ur_base_pair`/`ur_cursor_pair` 依然严格要求全内核未使用，确保回边后绝不冲突）。

---

## 10.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用真实 `decode_register_instruction()` 与 `register_liveness()` 跑一遍 10.3 节手推的 7 指令循环，亲眼对比 `@P0 MOV R2, R3`（带谓词）与 `MOV R2, R3`（无谓词）在 `0x20` 处的 `R2` 活性变化：

```python
from aiket.flow import register_liveness
from aiket.isa.emit import Control, encode_bra
from aiket.operands import decode_register_instruction

def build_loop(*, predicated_mov: bool):
    bra_word = encode_bra(1, False, 0x40, 0x10, Control())
    mov_text = "@P0 MOV R2, R3" if predicated_mov else "MOV R2, R3"
    rows = [
        (0x00, 0, "MOV R1, R0"),
        (0x10, 0, "FADD R1, R1, R2"),
        (0x20, 0, mov_text),
        (0x30, 0, "IADD3 R5, R5, -1, RZ"),
        (0x40, bra_word, "@P1 BRA 0x10"),
        (0x50, 0, "STG.E [R6.64], R1"),
        (0x60, 0, "EXIT"),
    ]
    return [decode_register_instruction(pc, word, text) for pc, word, text in rows]

live_pred = register_liveness(build_loop(predicated_mov=True))
live_unpred = register_liveness(build_loop(predicated_mov=False))

print("=== With predicated '@P0 MOV R2, R3' at 0x20 ===")
for pc in sorted(live_pred):
    print(f"  {pc:#04x}: {sorted(live_pred[pc])}")

print("\n=== Compare R2 liveness at 0x20 ===")
print("  predicated   '@P0 MOV R2, R3' -> R2 in live[0x20]:", "R2" in live_pred[0x20])
print("  unpredicated 'MOV R2, R3'     -> R2 in live[0x20]:", "R2" in live_unpred[0x20])
```

预期输出：

```text
=== With predicated '@P0 MOV R2, R3' at 0x20 ===
  0x00: ['P0', 'P1', 'R0', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x10: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x20: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x30: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x40: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x50: ['R1', 'R6', 'R7']
  0x60: []

=== Compare R2 liveness at 0x20 ===
  predicated   '@P0 MOV R2, R3' -> R2 in live[0x20]: True
  unpredicated 'MOV R2, R3'     -> R2 in live[0x20]: False
```

---

## 小结与下一章

本章我们完整走通了反向不动点活性分析：理解了带谓词写入必须设 `KILL = ∅` 的硬件根源，手推了循环回边的多轮收敛，并看懂了 `payload_reads` 注入与 `PC 0x0` 回边特例。

但请立刻警觉——**在 GPU 上，「逻辑死（`R8 not in live[pc]`）」远远不等于「物理上可以安全覆写 `R8`」**！如果一条异步 `LDG` 或 `HGMMA` 正在后台默默读写 `R8`，哪怕后续源码不再用它，探针一碰 `R8` 照样触发灾难。下一章 [11 为什么「逻辑死 ≠ 物理可用」：OPEX 控制字、Scoreboard 6 号牌与异步 WGMMA 冒险](11-opex-scoreboard-and-wgmma-hazards.zh.md) 将彻底拆解 GPU 硬件的异步飞行冒险模型。
