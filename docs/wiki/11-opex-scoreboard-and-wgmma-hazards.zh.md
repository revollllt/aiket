# 11 为什么「逻辑死 ≠ 物理可用」：OPEX 控制字、Scoreboard 6 号牌与异步 WGMMA 冒险

> 语言：**中文** | [English](11-opex-scoreboard-and-wgmma-hazards.md) | [目录首页](README.zh.md)
>
> **本章目标**：彻底理解在异步发射的现代 GPU 上「逻辑死寄存器」为何仍可能是危险雷区，逐位解剖 SM90 / SM120 的 21-bit OPEX 调度控制字，掌握 AIKET 的四大硬件冒险模型——Scoreboard 6 组记分牌屏障（`SB0..SB5`）、异步 WGMMA `open`/`committed` 飞行窗口、极隐蔽的 `tensor_fence_uses()` 栅栏保护、以及无屏障异步加载与 `EXIT` 前未设读屏障的内存指令，最终看懂 `standalone.py` 的六路 `unavailable` 物理禁用并集。
>
> **对应源码**：[aiket/isa/sm90.py](../../aiket/isa/sm90.py)、[aiket/flow.py](../../aiket/flow.py)、[aiket/hazards.py](../../aiket/hazards.py)、[aiket/standalone.py](../../aiket/standalone.py)

---

## 11.1 一个让人后背发凉的反例：逻辑死，但一碰就炸！

假设第 10 章的活性分析告诉你：在 `0x20` 这条指令之前，`R8` 和 `R4` 都不在 `live[0x20]` 里——它们「逻辑上已经死了」。于是探针开心地借用 `R8` 或 `R4` 存了个时钟值。结果一上真卡，要么数值偶发错乱，要么探针记录全成了垃圾！

**为什么？因为 GPU 的访存和张量管线是高度异步的——指令「发射出去」远远不等于「读写完了寄存器」！**

看两个最典型的异步碰撞现场：

1. **正在空中飞行的写入（Write-After-Write 冲突）**：
   `0x00` 发了一条 `LDG.E R8, [R4.64]`（从 HBM 读数据，需要 300 个周期才回来）。哪怕后面代码因为某种原因还没读 `R8`，探针如果在 `0x10` 借用了 `R8` 存时间戳，50 个周期后 HBM 返回的数据会异步砸进 `R8`，把探针刚算好的时间戳直接覆盖掉！
2. **还没被 LSU 取走的读取（Write-After-Read 冲突）**：
   `0x00` 发了一条 `STG.E [R4.64], R2`，之后业务代码再也不读 `R2` 了——所以逻辑活性认为 `R2` 在 `0x10` 已经「死了」！但实际上 LSU（Load/Store Unit）可能还在排队，**尚未从寄存器文件把 `R2` 的值抄进写缓冲**！如果探针在 `0x10` 抢先往 `R2` 里写时间戳，`STG.E` 真正发往 HBM 的就会变成你的时间戳而不是用户的计算结果！

打个比方：你在餐厅吃完盘子里的菜准备走（逻辑死），但服务员手里拿着你的「3 号取餐震动牌」还没把刚点的打包盒端过来（`write_barrier`），或者快递员还没把你放在柜台上的包裹扫码取走（`read_barrier`）——在震动牌归还（`wait_mask`）之前，这个台面在**物理上仍处于锁定状态**！

---

## 11.2 逐位解剖 21-bit OPEX 控制字（bits `105..125`）

不同于 CPU 靠庞大昂贵的硬件乱序执行引擎（ROB）在运行期自动检测寄存器依赖，NVIDIA GPU 把大量调度与屏障信息直接静态编进了**每条 128-bit SASS 指令的高位控制字（OPEX）**里。

打开 [aiket/isa/sm90.py](../../aiket/isa/sm90.py#L33-L55)，`Control.from_word()` 和 `Control.apply()` 精确展示了 SM90 / SM120 控制字在 128 位机器字中的 21-bit 位域布局：

```text
128-bit SASS 机器字高位（bits 105..125，共 21 bit）：

bit:   125..122   121..116     115..113       112..110        109       108..105
      +----------+-----------+--------------+---------------+---------+----------+
      |  reuse   | wait_mask | read_barrier | write_barrier | !yield  |  stall   |
      |  4 bits  |  6 bits   |    3 bits    |    3 bits     |  1 bit  |  4 bits  |
      +----------+-----------+--------------+---------------+---------+----------+
```

| 字段 | 位宽 | 合法值与精确含义 |
| :--- | :---: | :--- |
| **`stall`** | 4 bit | 发射本条指令后，warp 调度器必须等待多少个周期才能发射下一条指令（`0..15`） |
| **`yield_flag`** | 1 bit | 位 109 存的是 **`not yield_flag`**（`0` = 允许切给其他 warp，`1` = 禁止切换）。注意 SM90 约束：当 `yield_flag == False` 时，`stall` 只能在 **`1..11`**（见 [sm90.py:49](../../aiket/isa/sm90.py#L49)） |
| **`write_barrier`** | 3 bit | 本指令的**变延迟写入**挂载到哪块记分牌号牌：`0..5` 表示占用 `SB0..SB5`；**`7` 表示不挂号牌** |
| **`read_barrier`** | 3 bit | 本指令的**源寄存器读取**挂载到哪块记分牌号牌：`0..5` 表示占用 `SB0..SB5`（直到硬件抄完源操作数才释放）；**`7` 表示不挂号牌** |
| **`wait_mask`** | 6 bit | 6 位掩码（位 `k` 对应 `SBk`）：本条指令发射前，必须**阻塞等待**掩码中所有置 1 的号牌全部归还！ |
| **`reuse`** | 4 bit | 源操作数寄存器缓存复用位（供硬件省寄存器文件读端口功耗） |

---

## 11.3 冒险模型 1：Scoreboard 6 组记分牌屏障（`pending_register_holds`）

看懂了 OPEX 里的 `read_barrier`、`write_barrier` 和 `wait_mask`，[aiket/flow.py](../../aiket/flow.py#L187-L234) 的 `scoreboard_holds()` 与 [aiket/hazards.py](../../aiket/hazards.py#L115-L176) 的 `pending_register_holds()` 逻辑就非常直观了：它是一个**前向可达数据流分析**，在每个 PC 上维护 `ScoreboardHolds(reads, writes)`，每一项都是二元组 `(sb_slot, register_name)`：

```python
control = Control.from_word(instruction.word)
# 1. 只有「无谓词」指令的 wait_mask 才允许释放对应的记分牌槽位！
released = control.wait_mask if instruction.predicate is None else 0
reads  = {hold for hold in pending[pc].reads  if not released & (1 << hold[0])}
writes = {hold for hold in pending[pc].writes if not released & (1 << hold[0])}
# 2. 若本指令挂了 read_barrier / write_barrier (0..5)，把它的全部读/写寄存器锁定在该槽位
if control.read_barrier < 6:
    reads.update((control.read_barrier, reg) for reg in instruction.reads)
if control.write_barrier < 6:
    writes.update((control.write_barrier, reg) for reg in instruction.writes)
```

牢记四条铁律：
1. **带谓词的 `wait_mask` 按保守规则不释放号牌**：在静态分析模型中，如果指令是 `@P0 FADD`（带谓词）且设了 `wait_mask = 0x1`，由于 `P0 == False` 路径上的状态无法静态证明已释放，分析器统一令 `released = 0`，保守保留 `SB0` 上的全部锁定。
2. **逻辑重写绝不能释放硬件锁定**：即使中间有另一条指令往 `R8` 写了新值，只要没经过无谓词 `wait_mask`，之前 `LDG` 在 `SB0` 上对 `R8` 的硬件写锁依然存在。
3. **汇合点与回边取并集**：任意一条路径可能还没等完，汇合后都继续锁住。
4. **严格准入校验**：`pending_register_holds()` 先检查每条指令都属于已知的 `ordinary`、`{'HGMMA', 'QGMMA'}` 或 `asynchronous` 白名单（否则抛 `UnsupportedStaticDecodeError`），并明确拒绝 `HGMMA`/`QGMMA` 占用普通 `SB0..SB5` 槽位（张量指令有自己独立的 `gsb0` 管线！）。

---

## 11.4 冒险模型 2：异步 WGMMA 生命周期与极隐蔽的 `tensor_fence_uses`

Hopper（SM90）的 Warpgroup 异步张量指令（`HGMMA` / `QGMMA`）**不走普通的 `SB0..SB5`**，而是走独立的 Warpgroup 队列 `gsb0`，需要两套互补的数据流模型才能护全（见 [aiket/hazards.py](../../aiket/hazards.py#L22-L113)）：

### 保护 A：发射之后（`pending_tensor_holds` — 前向模型）

在 Hopper 上，多个 `HGMMA` 先被放进一个未提交的 **`open` 组**；当某条 `HGMMA` 末尾带上 `, gsb0`（commit）时，整个 `open` 组连同本条指令一起打包提交进硬件队列成为 **`committed` 组**；最后靠 `WARPGROUP.DEPBAR.LE gsb0, N` 等待直到剩余未完成组数 `<= N`：

```text
  HGMMA (无 gsb0)            ──► open |= (reads | writes)
  HGMMA (带 , gsb0)          ──► committed |= open | (reads | writes)
                                 open = ∅（若带谓词则保留 open！）
  WARPGROUP.DEPBAR.LE gsb0, 0 (无谓词) ──► committed = ∅  （全部归零才释放！）
  WARPGROUP.DEPBAR.LE gsb0, k (k > 0)  ──► 保持 committed 不变（保守模型：部分等待不猜测哪组先完）
```

> 关键点：`WARPGROUP.ARRIVE` 和普通 `SB0..SB5` 的 `wait_mask` **都不会释放** `open` 或 `committed`！只有无谓词的 `WARPGROUP.DEPBAR.LE gsb0, 0` 才能证明全部已提交的 WGMMA 彻底写完累加器。

### 保护 B：发射之前（`tensor_fence_uses` — 反向栅栏模型）

这是真卡调优中最隐蔽的一个 Hopper 硬件规则（见 [aiket/hazards.py](../../aiket/hazards.py#L87-L113)）：

```text
  0x00: ... 标量指令准备寄存器 ...
  0x10: WARPGROUP.ARRIVE                  ◄── 硬件要求：标量写与后续 HGMMA 之间必须有这堵栅栏！
  0x20: [如果探针插在这里，借用了 R24！]    ◄── 危险！R24 属于下面初始化型 HGMMA 的累加器！
  0x30: HGMMA.64x64x16.F32.BF16 R24, ...  ◄── 即使这是初始化累加（不读旧 R24），在 0x20 写 R24
                                              也会破坏 0x10 刚建好的 WARPGROUP.ARRIVE 栅栏！
```

为什么危险？即使 `0x30` 是一条初始化型 `HGMMA`（源累加器为 `RZ`，逻辑活性分析认为 `R24..R55` 在 `0x20` 是**死的**），NVIDIA Hopper 硬件规约要求：**在向异步 `HGMMA`/`QGMMA` 交付寄存器访问前，前面所有对这些寄存器（包括累加器 GPR 以及寄存器 A 片段 GPR）的标量写操作都必须位于 `WARPGROUP.ARRIVE` 栅栏之前！** 如果探针插在 `WARPGROUP.ARRIVE` **之后**、`HGMMA` **之前**借用了 `R24`（或寄存器 A 片段中的任意 GPR），就等于绕过栅栏偷偷改写了张量管线即将访问的寄存器！

AIKET 的解法干净利落——`tensor_fence_uses()` 跑一个**反向不动点**：
- 遇到任何 `HGMMA` / `QGMMA`，把其读写的全部 `R*` 寄存器（累加器与寄存器 A 片段 GPR）都加入 `future[pc]`；
- 逆向传播，**只在遇到无谓词 `WARPGROUP.ARRIVE` 时清空 `incoming = frozenset()`**（注意：`WARPGROUP.DEPBAR.LE` 不会清空它！）；
- 于是介于 `WARPGROUP.ARRIVE` 和 `HGMMA` 之间的每一个 PC，都会自动把该 `HGMMA` 访问的全部 GPR 纳入禁用集合，完整保留原内核的栅栏语义，不需要额外插任何新栅栏！

---

## 11.5 冒险模型 3：没有挂记分牌的「隐形异步指令」

除了显式挂了 `SB0..SB5` 或 `gsb0` 的指令，在真实 `nvcc` 产出的 SM90 / SM120 二进制里还存在两类**根本没挂屏障（`barrier == 7`）但仍在异步执行的指令**，[aiket/standalone.py](../../aiket/standalone.py#L486-L570) 为它们专门补了两道防护：

1. **无写屏障的异步加载（`_unbarriered_async_writes`）**：
   编译器有时在内核序言里发出一条死加载，例如 `LDC R1, c[0x0][0x37c]`，因为后面没人读 `R1`，`ptxas` 懒得给它挂写屏障（`write_barrier = 7`）。结果逻辑活性说 `R1` 是死的、scoreboard 也说 `R1` 没锁——但真卡上如果常量缓存未命中，几百周期后回来的数据依然会异步砸进 `R1`！
   因此 `_unbarriered_async_writes()` 前向追踪所有 `UNBARRIERED_ASYNC_LOAD_FAMILIES`（`LDC`/`LDCU`/`ULDC`/`LD`/`LDG`/`LDS`/`LDL`/`LDSM`/`ATOM*`）且 `write_barrier >= 6` 的写目的寄存器，**一直保持禁用，直到遇到一条无谓词的原指令读过该寄存器**（证明其值已就绪）。
2. **`EXIT` 前无读屏障的内存指令（`_unbarriered_pre_exit_reads`）**：
   内核最后几条 `STG`/`STS`/`ATOM` 紧贴着 `EXIT` 时，`nvcc` 经常不给它们挂 `read_barrier`（置 `7`），因为硬件执行 `EXIT` 时会排空在途内存操作。但 AIKET 需要在 `EXIT` 前插一段 Exit Anchor 探针！如果探针借用了那条 `STG` 的地址或数据寄存器，就可能在 LSU 取走源操作数之前把它们覆写掉。为此，`_unbarriered_pre_exit_reads()` 实现为一个保守的**最多 16 条指令的线性向后回扫**：遇到屏障族（`BAR`/`BSYNC`/`MEMBAR`/`FENCE`/`WARPGROUP`/`SYNCS` 等）或控制流标签（`branch`/`exit`/`call`/`ret`/`call_rel`/`ret_rel`）即停止，将回扫窗口内所有未设 `read_barrier`（`>= 6`）的内存指令源寄存器加入 `EXIT` 站点的保护集合。注意这属于面向 `EXIT` 锚点的保守局部回扫，并不依赖全局基本块切分或通用硬件退休模型。

---

## 11.6 汇总：Standalone 拼接器的六路 `unavailable` 物理禁用并集

现在打开 [aiket/standalone.py](../../aiket/standalone.py#L973-L980)，这 8 行代码就是整个 Part 3 前四章所有静态分析的大会师：

```python
unavailable = (
    set(live[cand_pc])                                               # 1. 第 10 章：逻辑活变量（含 payload）
    | tensors[cand_pc].open                                          # 2. 本章：未提交的 WGMMA 操作数
    | tensors[cand_pc].committed                                     # 3. 本章：已提交未等完的 WGMMA 操作数
    | future[cand_pc]                                                # 4. 本章：WARPGROUP.ARRIVE 后的未来 MMA 保护
    | unbarriered_writes[cand_pc]                                    # 5. 本章：无写屏障的异步加载目的寄存器
    | {reg for _, reg in holds[cand_pc].reads | holds[cand_pc].writes}  # 6. 本章：SB0..SB5 挂锁的读写寄存器
)
```

只有**不在上述六路并集之中**、且落在下一章将要讲的「动态寄存器配额有效前缀」以内的 GPR，才真正具备「**物理可用**」资格！

---

## 11.7 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

构造一段 6 条指令的 Hopper 微型内核，同时塞入三种硬件冒险，并且故意让 `HGMMA` 使用 **`RZ` 作为累加器源**（初始化型累加——因此 `R24` 在 `0x20` 上**逻辑已死**，不在 `live[0x20]` 里！）：
- `0x00`：`LDG.E R8, [R4.64]` 挂 **`write_barrier = SB0`**；
- `0x10`：`WARPGROUP.ARRIVE`（截断来自 `0x30` 的反向 `tensor_fence_uses`）；
- `0x20`：`NOP`（无等待——此时 `R24` **逻辑已死**，但依然被 `0x30` 的 `HGMMA` 经 `tensor_fence_uses` 死死锁住，且 `R8` 被 `SB0` 锁住！）；
- `0x30`：`HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0`（不读旧 `R24`，提交 `R24..R55` 与 `UR4..UR7` 到 `committed`）；
- `0x40`：`WARPGROUP.DEPBAR.LE gsb0, 0x0` 并附带 **`wait_mask = 1 << 0`（等 `SB0`）**；
- `0x50`：`EXIT`（所有锁彻底释放！）。

运行并对照每个 PC 上的逻辑活性（`R24 in live`）与物理保护集合：

```python
from aiket.flow import register_liveness
from aiket.hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from aiket.isa import Control
from aiket.operands import decode_register_instruction

def make_word(ctrl: Control) -> int:
    return ctrl.apply(0)

rows = [
    decode_register_instruction(0x00, make_word(Control(stall=1, yield_flag=False, write_barrier=0)), "LDG.E R8, [R4.64]"),
    decode_register_instruction(0x10, make_word(Control(stall=1, yield_flag=False)), "WARPGROUP.ARRIVE"),
    decode_register_instruction(0x20, make_word(Control(stall=1, yield_flag=False)), "NOP"),
    decode_register_instruction(0x30, make_word(Control(stall=1, yield_flag=False)), "HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0"),
    decode_register_instruction(0x40, make_word(Control(stall=1, yield_flag=False, wait_mask=1 << 0)), "WARPGROUP.DEPBAR.LE gsb0, 0x0"),
    decode_register_instruction(0x50, make_word(Control(stall=1, yield_flag=False)), "EXIT"),
]

live = register_liveness(rows)
sb = pending_register_holds(rows)
th = pending_tensor_holds(rows)
tf = tensor_fence_uses(rows)

for r in rows:
    pc = r.pc
    sb_w = sorted(sb[pc].writes)
    print(f"{pc:#04x} ({r.opcode:24s}) | R24_live={str('R24' in live[pc]):5s} | sb_writes={sb_w} | tensor_comm={len(th[pc].committed):2d} | fence_gprs={len(tf[pc]):2d}")
```

预期输出：

```text
0x00 (LDG.E                   ) | R24_live=False | sb_writes=[] | tensor_comm= 0 | fence_gprs= 0
0x10 (WARPGROUP.ARRIVE        ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm= 0 | fence_gprs= 0
0x20 (NOP                     ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm= 0 | fence_gprs=32
0x30 (HGMMA.64x64x16.F32.BF16 ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm= 0 | fence_gprs=32
0x40 (WARPGROUP.DEPBAR.LE     ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm=36 | fence_gprs= 0
0x50 (EXIT                    ) | R24_live=False | sb_writes=[] | tensor_comm= 0 | fence_gprs= 0
```

细看 `0x10 → 0x20 → 0x40 → 0x50` 这四行，整个 GPU 异步物理世界一览无余：
- 在 `0x20`，**`R24_live = False`**（逻辑上已死），但因为 `0x20` 位于 `WARPGROUP.ARRIVE` 之后、`HGMMA` 之前，`fence_gprs = 32` 依然把 `R24..R55` 牢牢保护起来；而 `0x10`（`WARPGROUP.ARRIVE` 本身）成功截断了反向传播（`fence_gprs = 0`）；
- `0x40` 之前：`R8` 被 `SB0` 锁住、`36` 个张量操作数（32 个 GPR + `UR4..UR7`）被 `committed` 锁住；
- 跨过无谓词的 `0x40`（`WARPGROUP.DEPBAR.LE gsb0, 0x0` + `wait_mask=0x1`）后，`0x50` 处全部物理锁干净归零！

---

## 小结与下一章

本章拆穿了 GPU 底层插桩最危险的幻觉：「逻辑死 ≠ 物理可用」。我们解剖了 21-bit OPEX 控制字，打通了 Scoreboard 6 号牌、异步 WGMMA `open`/`committed` 队列、`tensor_fence_uses` 反向栅栏，以及无屏障加载/`EXIT` 前读保护四大硬件模型。

但这还差最后一块拼图：**就算寄存器逻辑死了、物理上也没挂锁，它还必须在当前 warp 实际拥有的硬件配额之内！** 在 Hopper 上，生产者 warp 会把配额降到 24 个 GPR，消费者又会动态涨到 232 个；此外如果某个 PC 上 7 个谓词全活、或者 6 块记分牌全满、甚至 GPR 全满，AIKET 又靠什么绝招依然做到 `+0 GPR`？下一章 [12 Hopper `USETMAXREG` Warp 角色配额、末尾保留 GPR 与全谓词借用](12-usetmaxreg-roles-and-predicate-borrow.zh.md) 将揭开最后三道杀手锏。
