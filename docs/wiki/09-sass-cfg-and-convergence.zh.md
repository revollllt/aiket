# 09 SASS 控制流图（CFG）：分支、`BSSY`/`BSYNC`/`BREAK` 收敛栈与 `BRX`

> 语言：**中文** | [English](09-sass-cfg-and-convergence.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解如何把线性排列的 SASS 指令连接成保守完备的控制流图（CFG），掌握条件/无条件 `BRA`、`BRA.U`（统一谓词分支）、`.DIV` 发散分支、`EXIT`、`BRX` 间接跳表与内部子函数 `CALL.REL.NOINC`/`RET.REL.NODEC` 的连边规则，并彻底搞懂 GPU 独有的 `BSSY`/`BSYNC`/`BREAK` 显式收敛栈为何必须用**前向可达绑定数据流**追踪（以及如果偷懒按文本全局合并会怎样制造虚假死循环）。
>
> **对应源码**：[aiket/flow.py](../../aiket/flow.py)、[aiket/isa/common.py](../../aiket/isa/common.py)

---

## 9.1 为什么看懂控制流不能只顺着 `pc + 16` 往下读？

如果把一个 GPU 内核想象成一座立体交通枢纽：
- 普通算术指令是单行直道，走完 `pc` 只能去 `pc + 16`；
- 条件跳转 `@P0 BRA target` 是岔路口，32 个线程里可能 18 个往左拐、14 个直行；
- `BSSY` / `BSYNC` 是发散后的「强制集合点」；
- `BRX` 是查表多出口环岛（`switch-case`）；
- `CALL.REL.NOINC` / `RET.REL.NODEC` 是进出匝道再回到原路口的内部子程序。

只要控制流图（CFG）**漏画了哪怕一条合法的后继边**，后续所有分析都会全盘崩塌：活性分析会以为某个分支后面的寄存器再也没人读，探针借来一写，刚好走那条分支的线程数据全毁！反之，如果图里**多画了不存在的虚假回边**，又会把原本已经死掉的寄存器永久拖活，导致根本找不到空闲寄存器。

`control_flow(instructions)`（[aiket/flow.py](../../aiket/flow.py#L14-L133)）的核心任务，就是产出既**绝不漏边（保守完备）**、又**不乱造假环**的映射 `successors: dict[int, set[int]]`。

---

## 9.2 七类 SASS 指令的后继连边规则

先记 `next_pc = instruction.pc + 16`，`fallthrough = {next_pc}`（若 `next_pc` 落在当前代码节内，否则为空集）。精读 [aiket/flow.py](../../aiket/flow.py#L21-L60)，每一类控制指令的连边一目了然：

| 指令类别 | `flow` 字段 | 后继集合 `targets` | 关键细节与容易忽略的坑 |
| :--- | :--- | :--- | :--- |
| **普通指令 / `BREAK` / `BSSY`** | `fallthrough` / `reconverge` | `fallthrough` | `BSSY` 只登记集合点，本身顺序流向下一条 |
| **直接分支 `BRA` / `BRA.U`** | `branch` | `{target}`（若带谓词或含 `.DIV`，再并上 `fallthrough`） | 注意 `BRA.U UP0, target`（opcode `0x1547`）没有 `@P0` 前缀，`decode_predicate_instruction()` 会把显式操作数 `UP0` 提升为 `predicate`，从而正确保留 `fallthrough`！而 **`BRA.DIV`** 哪怕无显式谓词，也可能部分 lane 发散直行，必须保留 `fallthrough` |
| **间接跳表 `BRX`** | `branch` | `set(indirect_targets)`（若带谓词或 `.DIV` 再并 `fallthrough`） | 目标列表来自 ELF `.nv.info` 的 `EIATTR 0x34`；若缺失 `indirect_targets` 直接报错拒绝 |
| **内部子函数调用 `CALL.REL.NOINC`** | `call_rel` | `{target}`（带谓词则再并 `fallthrough`） | 同时登记 `call_sites_by_callee[target].add(next_pc)`，供子函数返回边使用 |
| **内部子函数返回 `RET.REL.NODEC`** | `ret_rel` | 初始为 `fallthrough`（带谓词）或 `∅`；随后由 BFS 补上调用者返回地址 | `ret_rel_base == 0` 校验通过后，把能通过前置静态边到达该 `RET` 的 `call_pc + 16` 连为后继（见 9.3 节边界） |
| **集合同步 `WARPSYNC.COLLECTIVE`** | `warpsync` | `fallthrough \| {target}` | `0x348` 和 `0x948` 都带直接目标，同时保留顺序边 |
| **退出 `EXIT`** | `exit` | 无谓词为 `∅`；**带谓词 `@P0 EXIT` 为 `fallthrough`** | 条件退出时，未满足条件的线程会继续顺序执行下一条！ |
| **收敛点 `BSYNC B<n>`** | `reconverge` | 初始为 `fallthrough`，随后由**可达 `BSSY` 绑定数据流**补上所有合法汇聚目标 | 见下文 9.4 节深度拆解 |

并且对每一条指令执行越界检查：`if not targets.issubset(known_pcs): raise ValueError(...)`。任何试图跳出当前 `.text.<kernel>` 代码节的边都会被当场拦截。

---

## 9.3 内部子函数 `CALL.REL.NOINC` 与 `RET.REL.NODEC` 如何连回调用点？

现代复杂内核（如 FlashAttention / FlashMLA）里，编译器有时不把大型辅助函数全部内联，而是在同一个 `.text.<kernel>` 节末尾生成内部子函数，用 `CALL.REL.NOINC`（opcode `0x944`）调用、用 `RET.REL.NODEC`（opcode `0x950`）返回。

难点在于：**同一份子函数代码可能在主函数里被 3 个不同位置（`0x100`、`0x300`、`0x500`）调用！** 子函数结尾的那条 `RET.REL.NODEC` 究竟能返回到哪里？

[aiket/flow.py](../../aiket/flow.py#L61-L88) 用一个极其干净的 BFS 解决了它：

```text
  主函数调用点 A (0x100: CALL.REL 0x800) ──► 返回点 0x110 ──┐
  主函数调用点 B (0x300: CALL.REL 0x800) ──► 返回点 0x310 ──┼──► 从 callee_pc=0x800 做 BFS
                                                            │    到达 0x860: RET.REL.NODEC
                                                            ▼
                                            successors[0x860] |= {0x110, 0x310}
```

如果在全函数里发现了某个 `RET.REL.NODEC` 未被解析（`unresolved = ret_pcs - resolved_rets` 非空），立刻抛 `ValueError: Unresolved RET.REL` 拒绝分析。注意当前实现的两条边界（见 [aiket/flow.py](../../aiket/flow.py#L61-L86)）：第一，该 BFS 执行在 `BSYNC` 补边之前；第二，BFS 沿某条路径遇到第一条 `RET.REL.NODEC` 就停止继续向下探索（即便它带了 `@P0` 谓词且后面还紧跟着第二条 `RET`——这种串联条件返回形态会被明确以 `Unresolved RET.REL` 拒绝，不会静默漏边）。

---

## 9.4 GPU 独有的硬骨头：`BSSY` / `BSYNC` / `BREAK` 显式收敛栈

这是几乎所有只写过 CPU 编译器的人第一次读 NVIDIA Volta / Hopper / Blackwell SASS 时最困惑的地方。

### 为什么现代 GPU 要发明 `BSSY` 和 `BSYNC`？

在老架构里，硬件在底层偷偷维护一套隐藏栈，遇到 `if/else` 分叉就压栈，走到汇合点自动重新同步 32 个线程。从 Volta（SM70）开始，NVIDIA 引入了 **Independent Thread Scheduling（独立线程调度）**，允许同一个 warp 里走 `if` 分支和走 `else` 分支的线程自由交错执行，甚至互相通过共享内存做细粒度锁同步！

代价是编译器必须在机器码里**显式声明「哪里是集合点」**，这就诞生了三条配对指令（使用硬件收敛屏障寄存器 `B0..B15`）：
- **`BSSY B0, 0x40`**（Branch Synchronize Set Yield）：相当于队长出发前宣布——「大伙在 `B0` 号集合牌登记一下：不管一会儿谁往左、谁往右，最后都到 **`0x40`** 汇合！」
- **`BREAK B0`**：跳出循环或提前脱离当前 `B0` 收敛域（不产生额外跳转边，保持 `fallthrough`）；
- **`BSYNC B0`**：到达分叉末端，线程在这里停下来等所有带 `B0` 集合牌的队友齐了，再一起跳转到 `B0` 里登记的目标地址 `0x40`！

### 为什么绝不能「按文本把所有 `BSSY B0` 的目标全合并给所有 `BSYNC B0`」？

因为硬件只有 16 个屏障号（`B0..B15`），编译器在一个函数里会**反复复用 `B0`**！看下面这段再普通不过的两段顺序 `if` 代码：

```text
  ── 第一个 if 块（使用 B0）──
  0x00: BSSY B0, 0x30        # 登记 B0 -> 0x30
  0x10: @P0 BRA 0x30
  0x20: BSYNC B0             # 真正合法的汇聚目标只有 0x30！
  0x30: ...                  # 第一个 if 结束

  ── 第二个 if 块（复用了同一个 B0！）──
  0x40: BSSY B0, 0x70        # 覆盖登记 B0 -> 0x70
  0x50: @P1 BRA 0x70
  0x60: BSYNC B0             # 真正合法的汇聚目标只有 0x70！
  0x70: EXIT
```

如果图省事把全函数所有 `BSSY B0` 的目标 `{0x30, 0x70}` 统统塞给 `0x60: BSYNC B0`，就会画出一条 **`0x60 → 0x30` 的虚假向后回边**！这凭空捏造了一个根本不存在的死循环，后续活性分析和硬件冒险分析会把 `0x30..0x60` 之间所有已经死掉的寄存器全污染成「循环活变量」！

### 核心源码精读：`flow.py` 的前向可达绑定数据流（Reaching Bindings）

打开 [aiket/flow.py](../../aiket/flow.py#L89-L133)，看 AIKET 如何用短短 40 行前向不动点算法精准追踪每个 PC 上 `B0..B15` 当前到底绑定了哪个目标：

```python
bindings: dict[int, frozenset[tuple[int, int]]] = {pc: frozenset() for pc in by_pc}
barriers = {instruction.barrier for instruction in instructions if instruction.barrier is not None}
# 1. 入口处把所有出现过的屏障号初始化为哨兵 (barrier, -1)，表示「尚未被任何 BSSY 绑定」！
bindings[instructions[0].pc] = frozenset((barrier, -1) for barrier in barriers)

queue = deque([instructions[0].pc])
while queue:
    pc = queue.popleft()
    instruction = by_pc[pc]
    outgoing = bindings[pc]
    if instruction.opcode.split('.')[0] == 'BSSY':
        # 2. 无谓词 BSSY 会杀掉旧的 B_k 绑定；带谓词 @P0 BSSY 则必须保留旧绑定（可能跳过！）
        retained = outgoing if instruction.predicate is not None else frozenset(
            binding for binding in outgoing if binding[0] != instruction.barrier)
        outgoing = retained | {(instruction.barrier, instruction.target)}
    elif instruction.opcode.split('.')[0] == 'BSYNC':
        # 3. 仅把当前可达绑定里 target >= 0 的目标加入 successors[pc]！
        successors[pc].update(target for barrier, target in outgoing
                              if barrier == instruction.barrier and target >= 0)
    # ... 沿 successors[pc] 传播合并 bindings[target] |= outgoing，有变化则重新入队 ...

# 4. 终审校验：如果任意 BSYNC 可达绑定里仍含哨兵 (B_k, -1) 或根本没绑定，立即报错！
for instruction in instructions:
    if instruction.opcode.split('.')[0] == 'BSYNC' and (
        not any(barrier == instruction.barrier for barrier, target in bindings[instruction.pc])
        or (instruction.barrier, -1) in bindings[instruction.pc]
    ):
        raise ValueError(f'Unresolved BSYNC at {instruction.pc:#x}')
```

细品这个算法的四个精妙之处：
1. **无谓词覆盖、带谓词保留**：无谓词的 `0x40: BSSY B0, 0x70` 直接清掉旧绑定 `(0, 0x30)` 并写入 `(0, 0x70)`，因此 `0x60: BSYNC B0` 只看到 `0x70`，绝不产生虚假回边 `0x60 → 0x30`；而如果 `BSSY` 带了 `@P0` 谓词，跳过路径仍保留旧绑定，保守无遗漏；
2. **`(barrier, -1)` 哨兵抓漏绑定路径**：如果某条路径绕过了 `BSSY B0` 直接闯进了 `BSYNC B0`，入口放下的 `(0, -1)` 哨兵就会一路流到 `BSYNC B0` 触发 `ValueError: Unresolved BSYNC`！
3. **动态发现新边再继续迭代**：一旦 `BSYNC` 拿到新目标并加入 `successors[pc]`，后续循环立刻把 `outgoing` 沿着新边继续传下去，直到整张 CFG 和绑定集合共同收敛到不动点。
4. **反直觉但完全正确的一点**：在 `0x20: BSYNC B0` 处，`successors[0x20]` 同时包含 `fallthrough`（`0x30`）与收敛目标（此例恰好也是 `0x30`；若 `BSYNC` 位于分支块末尾且下一条是 `else` 块 `0x30`、汇聚点在 `0x50`，`fallthrough` 边也会被保守保留）。

---

## 9.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

下面构造两份微型指令流直接喂给 `control_flow()`：
- **实验 A（复用 `B0` + 内部子函数 `CALL.REL.NOINC`）**：验证第二段 `BSYNC B0` 绝不会错误连回第一段的 `0x30`，且 `RET.REL.NODEC` 自动连回调用者返回点 `0x40`；
- **实验 B（绕过 `BSSY B0` 闯入 `BSYNC B0`）**：验证 `(0, -1)` 哨兵立刻触发 `Unresolved BSYNC`！

```python
from aiket.flow import control_flow
from aiket.isa import Instruction

def insn(pc: int, opcode: str, *, flow: str = "fallthrough", target: int | None = None,
         pred: str | None = None, barrier: int | None = None) -> Instruction:
    return Instruction(pc, 0, opcode, frozenset(), frozenset(), pred, target, flow, opcode, barrier)

# 实验 A：两段复用 B0 的 BSSY/BSYNC + 0x30 调用 0x80 内部子函数
prog_a = [
    insn(0x00, "BSSY", flow="reconverge", target=0x30, barrier=0),
    insn(0x10, "BRA", flow="branch", target=0x30, pred="P0"),
    insn(0x20, "BSYNC", flow="reconverge", barrier=0),
    insn(0x30, "CALL.REL.NOINC", flow="call_rel", target=0x80),
    insn(0x40, "BSSY", flow="reconverge", target=0x70, barrier=0),   # 复用同一个 B0！
    insn(0x50, "BRA", flow="branch", target=0x70, pred="P1"),
    insn(0x60, "BSYNC", flow="reconverge", barrier=0),
    insn(0x70, "EXIT", flow="exit"),
    # 内部子函数（位于同一 .text 节内）
    insn(0x80, "FADD"),
    insn(0x90, "RET.REL.NODEC", flow="ret_rel"),
]
cfg_a = control_flow(prog_a)
print("=== Experiment A: B0 reuse + CALL.REL/RET.REL ===")
for pc in sorted(cfg_a):
    print(f"  {pc:#04x} ({prog_a[pc // 16].opcode:14s}) -> {[hex(t) for t in sorted(cfg_a[pc])]}")

# 实验 B：0x00 的 @P0 BRA 直接跳过 0x10 的 BSSY B0，闯入 0x20 的 BSYNC B0
prog_b = [
    insn(0x00, "BRA", flow="branch", target=0x20, pred="P0"),
    insn(0x10, "BSSY", flow="reconverge", target=0x30, barrier=0),
    insn(0x20, "BSYNC", flow="reconverge", barrier=0),
    insn(0x30, "EXIT", flow="exit"),
]
print("\n=== Experiment B: Path bypassing BSSY triggers guard ===")
try:
    control_flow(prog_b)
except ValueError as exc:
    print(f"  Caught expected error: {exc}")
```

预期输出：

```text
=== Experiment A: B0 reuse + CALL.REL/RET.REL ===
  0x00 (BSSY          ) -> ['0x10']
  0x10 (BRA           ) -> ['0x20', '0x30']
  0x20 (BSYNC         ) -> ['0x30']
  0x30 (CALL.REL.NOINC) -> ['0x80']
  0x40 (BSSY          ) -> ['0x50']
  0x50 (BRA           ) -> ['0x60', '0x70']
  0x60 (BSYNC         ) -> ['0x70']
  0x70 (EXIT          ) -> []
  0x80 (FADD          ) -> ['0x90']
  0x90 (RET.REL.NODEC ) -> ['0x40']

=== Experiment B: Path bypassing BSSY triggers guard ===
  Caught expected error: Unresolved BSYNC at 0x20
```

看实验 A 的两处关键边：`0x60 (BSYNC) -> ['0x70']`（完全没有被前半段的 `0x30` 污染！），且 `0x90 (RET.REL.NODEC) -> ['0x40']` 自动连回了调用者 `0x30` 的下一条指令；而实验 B 中一旦存在未经过 `BSSY B0` 的路径，立刻被 `Unresolved BSYNC at 0x20` 拦下。

---

## 小结与下一章

本章我们把静态指令流连成了保守、精准的 GPU 控制流图：梳理了七类控制指令的后继边、`CALL.REL`/`RET.REL` 的 BFS 返回边绑定，以及用前向可达绑定数据流解决 `B0..B15` 复用与未绑定检测的完整机制。

图已经建好，下一章 [10 寄存器活性分析（Liveness）：谓词语义、循环回边与多轮不动点手推演](10-liveness-and-fixed-point.zh.md) 将在这张图上反向跑数据流方程，手把手算出每个 PC 上哪些寄存器是「逻辑活」的、哪些已经「逻辑死」了。
