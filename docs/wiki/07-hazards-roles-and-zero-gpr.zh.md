# 07 硬件冒险、warp 角色与零额外 GPR

> 语言：**中文** | [English](07-hazards-roles-and-zero-gpr.md) | [目录首页](README.zh.md)
>
> **本章目标**：判断一个逻辑上已死的寄存器能否借用，并区分站点活性、硬件占用与 warp 配额。
>
> **对应源码**：[hazards.py](../../aiket/hazards.py)、[roles.py](../../aiket/roles.py)

餐厅把一张订单送进厨房后，服务员手里的菜单已经翻到下一页，但厨师可能还没读完旧订单。在 GPU 上，程序以后不再读取某个值，也不能保证先前发出的指令已经取走了它。探针需要在这两件事都成立时才能改写寄存器。

## 三个时间问题

| 问题 | 看向哪里 | 对应信息 |
| --- | --- | --- |
| 旧值还有人要读吗 | 从当前位置向后看可能的执行路径 | `register_liveness` |
| 已经发出的操作还占着寄存器吗 | 从入口向当前位置传播 | `pending_register_holds`、`pending_tensor_holds` |
| 在这里碰寄存器会破坏后续张量操作的顺序吗 | 逆着控制流查到原有 fence | `tensor_fence_uses` |

还要知道执行此处的 warp 当时拥有多少寄存器。即使 `R100` 完全空闲，配额只有 40 的 warp 也不能拿它来放时间戳。

## 看懂一张 scoreboard 票据

在这里，scoreboard 的一个槽关联仍待完成的读或写。`Control.from_word` 读出指令机器字里的控制字段。普通槽编号为 0 至 5，等待掩码的第 i 位对应槽 i。

```text
原程序发出 STG   read_barrier = 2
                         |
                         v
                   (2, 数据寄存器)
                   (2, 地址寄存器)
                         |
下一条普通指令             |    探针拟借其中一个寄存器
                         |
无条件 wait_mask = 0b100  +--> 对后继释放槽 2 的占用
```

若读取地址使用 `R4.64`，两半 `R4` 与 `R5` 都可能出现在占用集合中。一个 `STG` 的逻辑语义是读地址和数据，其 read barrier 可以约束何时复用这些**输入**。

`scoreboard_holds` 给出每条指令执行前的状态。所以带 wait 的指令本身在入口仍看得到旧占用，完成清除的是它的输出状态。插在 wait 前面的探针也要面对这个旧占用。

## 在 CPU 上复算一次释放

下面直接提供已经解码的寄存器集合，让机器字只承担控制字段的示意工作。

```python
from aiket.flow import scoreboard_holds
from aiket.isa import Control, Instruction

empty = frozenset()
store = Instruction(
    0, Control(read_barrier=2).apply(0), "STG", frozenset({"R4", "R5", "R8"}),
    empty, None, None, "fallthrough", "STG",
)
wait = Instruction(
    16, Control(wait_mask=4).apply(0), "NOP", empty, empty,
    None, None, "fallthrough", "NOP",
)
end = Instruction(
    32, Control().apply(0), "EXIT", empty, empty, None, None, "exit", "EXIT",
)
held = scoreboard_holds([store, wait, end])
for pc in (0, 16, 32):
    print(pc, sorted(held[pc].reads))
```

预期输出如下。

```text
0 []
16 [(2, 'R4'), (2, 'R5'), (2, 'R8')]
32 []
```

现在只改一个条件，让 wait 受谓词保护，重新计算。

```python
from dataclasses import replace

guarded = replace(wait, predicate="P0", reads=frozenset({"P0"}))
print(sorted(scoreboard_holds([store, guarded, end])[32].reads))
```

```text
[(2, 'R4'), (2, 'R5'), (2, 'R8')]
```

原因是谓词为假时 wait 可能未执行。类似地，汇合点取两条来路的并集。仅仅重写一个同名寄存器、或让另一条指令复用槽号，模型都不会据此删除旧占用。

读槽和写槽追踪的是寄存器文件依赖。即使某条 TMA store 的输入已可复用，要推断它写入的内存对其他线程可见，还需要该内核实际使用的同步协议。

## 张量指令有独立的生命周期

SM90 的 `HGMMA` 或 `QGMMA` 可以异步执行。`TensorHolds` 用 `open` 保存未提交组的操作数，用 `committed` 保存仍可能在途的已提交组。两个集合都包含完整的读写操作数。

```text
未提交 MMA A     open = A                 committed = {}
带 gsb0 的 MMA B  open = {}                committed = A ∪ B
部分等待          open = {}                committed = A ∪ B
无条件等到 0      open = {}                committed = {}
```

上图假设提交指令无谓词。若提交可被跳过，模型保留原有 open 集合。`WARPGROUP.DEPBAR.LE gsb0, 0` 只在无谓词时释放 committed。正的等待值不会在此模型中精确删去某个年龄的组。

```text
ARRIVE
   |
   |       在这里临时写入未来的累加器？
   v
HGMMA ... R24, ...
   |
   v
DEPBAR
```

即使未来的 MMA 首次写 `R24`，旧值不活跃，探针现在写它也会在原有 `WARPGROUP.ARRIVE` 与 MMA 之间增加一次寄存器访问。`tensor_fence_uses` 逆向收集这段区间内未来 MMA 的 GPR，使分配器能避开整组累加器。

| 操作 | 对前向未完成组的含义 | 对反向未来集合的含义 |
| --- | --- | --- |
| MMA | 加入本组或提交 | 加入所访问 GPR |
| 无条件 `WARPGROUP.ARRIVE` | 不清空已提交组 | 截断向前传播的未来访问 |
| 无条件等待 0 | 清空已提交组 | 不充当操作数 fence |

因此，在普通槽里看不到占用时，还要单独查询这两种张量集合。

## 没分配写槽的 load

原编译器有时会留下逻辑结果无人读取的载入。若它没有普通写槽，一个较慢的内存响应仍可能晚于探针返回，并覆盖探针的时间戳。

```text
原 LDC R1  ----- 发出 -----------------------------> 写回 R1
探针                          把时钟写在 R1   ...    读 R1
                                                        ^
                                                 可能已被覆盖
```

standalone 对指定的无写槽载入类型另做前向传播，保留其目的寄存器，直到遇到原程序的无条件读取。出口附近也检查无屏障内存操作的源寄存器。有关范围与实现见 [standalone.py](../../aiket/standalone.py)。

## warp 角色解释可达性

在生产者与消费者分工的内核中，两组 warp 会走不同代码路径。`warp_lifetime_accesses` 接收由调用方建立的 `RoleFacts`，按每个 warp 的分支选择遍历，计算谁能到某个 PC，再合并这些 warp 在整个可达生命周期内读写的寄存器。

```text
             分支 0
             /    \
warp 0 -> 16        32 <- warp 1
           |         |
         EXIT      EXIT
```

例如，块有 64 个线程，源码与当前二进制可以独立确认上述选择。对应事实的 JSON 形状如下，键中的数字是十进制 PC。

```json
{
  "block_threads": 64,
  "branch_choices_by_warp": {
    "0": {"0": [16]},
    "1": {"0": [32]}
  }
}
```

如果只有 warp 1 的路径访问 `R20`，那么 PC 16 的角色生命周期集合不会仅仅因为另一条路径使用它就包含 `R20`。如果两条路后来汇合，共享位置会看到两组 warp 的可能访问。

块需由完整 warp 组成，并给出每个 warp 的条目。未限定的分支保留全部后继，已限定的集合必须非空且真是对应分支的后继。角色事实描述当前内核，函数不会从「producer」这样的名字推导分支。

官方后端在 `restore.py` 中使用角色生命周期筛选候选。standalone 的站点选择直接使用活性、硬件占用等集合。读这两条路径时，要找到事实被实际消费的位置。见 [restore.py](../../aiket/restore.py)。

## 动态配额要跟着成功谓词走

`register_budgets` 从已建立的入口配额开始分析。`USETMAXREG.TRY_ALLOC.CTAPOOL` 请求一个绝对上限，可能成功或失败。即使立即数写着 160，失败路径仍持有原来的配额。

```text
入口 cap = 40
       |
       v
TRY_ALLOC ..., 160
       |
       +-- 成功：cap = 160，结果谓词为真
       |
       +-- 失败：cap =  40，结果谓词为假
```

对识别出的谓词复制与条件跳转，分析可以把成功与失败分别传到正确的边。若中间重写了结果谓词，相关事实会丢失，后续必须考虑两种可能。

| 字段 | 解释 |
| --- | --- |
| `possible_caps[pc]` | 在可达路径上可能拥有的配额集合 |
| `guaranteed_caps[pc]` | 此集合的最小值 |
| `cap_pairs[pc]` | 在同一路径上配对的原始与当前配额 |

在不知道申请是否成功的位置，`{40, 160}` 给出保证上限 40。配额是数量，选编号时还要应用后端的可用前缀规则。`roles.py` 记录了 SM90 实例中避开末尾两个编号的经验依据。

## 手算一次选号

`unused_gprs` 从可用前缀中挑全局未用且当前可用的 GPR，并排除 `R1`。下例把配额缩小，便于看清边界。

```python
from aiket.roles import unused_gprs

print(unused_gprs({"R0", "R2"}, {"R4"}, owned_count=8))
```

```text
[3, 5]
```

在这个函数中，8 减 2 后可检查编号 0 至 5。去掉 0、2、4 以及 1，剩下两个不连续的寄存器。若需要一个偶数起始的 64 位寄存器对，即使数量等于二，也组不成一对。

standalone 的普通时间戳站点可以临时借用局部已死的 GPR。其两个长寿命地址则需要两对在整个 U 中未触碰、以偶数编号起始的 UR。只在入口使用的临时 UR 可以退而选择入口处已死的编号。

如果 `P0` 至 `P6` 全部逻辑活跃，普通记录探针可以借一个未被硬件占用的谓词，用 `SEL` 将旧值保存在空闲 GPR，记录后用 `ISETP` 恢复。若七个都有未退役硬件占用，则不能靠保存旧布尔值解决。

```text
进入探针     Pk = 原程序条件
SEL         Rsave = 0 或 1
ELECT       Pk = 本次写记录的 lane
记录并等待   完成对临时操作数的取用
ISETP       Pk = (Rsave != 0)
返回原程序
```

所有普通槽都占用时，standalone 允许先等待以回收选定槽。这样可能增加停顿。「零额外 GPR」描述静态寄存器数的增量，临时寄存器、指令数和执行时间仍各有代价。

显式 `--extra-registers` 仅用于支持的静态配额情形。若原程序有 `USETMAXREG`，standalone 拒绝增加静态计数。站点报告中的 `scratch_gpr`、`preserved_predicate` 和 `reclaimed_scoreboard` 可以用来解释一次具体的选择。

## 小结与下一章

判断可借用性要同时核对未来读取、先前发出的工作、张量 fence 和实际配额。下一章用这些资源组装一条真正可写入缓冲区的记录。

[上一章 · 06](06-sass-cfg-and-liveness.zh.md) · [下一章 · 08](08-standalone-splicing.zh.md)
