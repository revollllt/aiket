# 08 在 cubin 里拼接 standalone 时钟探针

> 语言：**中文** | [English](08-standalone-splicing.md) | [目录首页](README.zh.md)
>
> **本章目标**：沿一次 warp 记录说明地址计算、选举写者、容量预算、出口探针和跳转重定位。
>
> **对应源码**：[standalone.py](../../aiket/standalone.py)、[emit.py](../../aiket/isa/emit.py)、[trace_format.py](../../aiket/trace_format.py)

给每支跑步队一卷专用纸带，经过检查点时由队里一人写下编号和时间。不同队不用争抢同一支笔。standalone 后端给每个逻辑 warp 安排一块连续设备内存，称为 slab。内核入口找到自己的 slab，每个站点沿自己的游标写入。

## 跟着一个 warp 走一遍

```text
U.cubin + 以 U 为坐标的 sites.json
             |
             v
     分配地址寄存器与局部临时寄存器
             |
             v
新代码：INIT -> 原计算 -> RECORD -> 原计算 -> EXIT 锚点
          |                  |                    |
          +-- entry header   +-- 8 B / 16 B       +-- exit header
```

`splice_standalone_sm_clock` 返回候选 cubin 的字节及报告。计划可含 1 至 63 个站点。输出的站点 ID 按计划顺序从 1 开始，0 留给空槽。

standalone 追加一个 8 字节对齐的指针参数。它指向整次 launch 的 trace buffer。入口探针从 constant bank 0 读这个参数，用 `UR` 存放 slab 基址和写游标。

## 把 CTA 和线程坐标换成地址

先用 x 维变化最快的次序展平 CTA，再展平块内线程。下面给出 INIT 中乘加计算对应的数学写法。

```text
cta     = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x
thread  = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x
threads = blockDim.x * blockDim.y * blockDim.z
warp_id = (cta * threads + thread) >> 5
base    = trace_buffer + warp_id * warp_slab_bytes
cursor  = base + 32
```

例如采用一维 block，128 个线程，`blockIdx.x = 2`，`threadIdx.x = 64`。全局线程序号是 320，逻辑 warp 序号为 10。这里的 10 用于定位文件内的数据块，与运行时被调度到的 SM 编号分别保存。

若 ELF 给出精确的 `EIATTR_REQNTID` 且 y、z 都为 1，INIT 可以省掉块内 y、z 的乘加。没有这一元数据时，生成通用坐标计算。读真实报告可查 `init_1d_cta`。

## 32 字节头部记什么

每个 slab 有自己的头。下表的偏移以本 warp 的 `base` 为起点。多 warp 的 `trace.bin` 由许多这样的 slab 排列而成。

```text
偏移       大小     内容
0x00       8 B     entry globaltimer
0x08       4 B     entry SM clock
0x0c       4 B     SM 标识（来自 SR_VIRTUALSMID）
0x10       8 B     exit globaltimer
0x18       4 B     exit SM clock
0x1c       4 B     ring 模式的下一写入偏移
0x20       ...     记录区
```

`globaltimer` 提供后续校准的时间参考。普通站点读取本 SM 的低位时钟。入口和出口把这两种读数都保存下来，第 11 章会用它们把不同 SM 的记录放在同一坐标上。

```text
slab[0]                 slab[1]                 slab[2]
+--------+------------+ +--------+------------+ +--------+----
| header | records    | | header | records    | | header |
+--------+------------+ +--------+------------+ +--------+----
^                        ^
trace_buffer             trace_buffer + warp_slab_bytes
```

## 8 字节记录如何装下时间与站点

普通记录含两个小端 32 位字。第一个字把时钟左移 6 位，再加站点 ID，写回 32 位后只保留低 26 位时钟。第二个字是原始载荷。

```text
             31                         6 5           0
cursor + 0   +---------------------------+-------------+
             | sm_clock[25:0]            | site_id     |
             +---------------------------+-------------+
cursor + 4   | raw payload (32 bits)                   |
             +-----------------------------------------+
```

```python
from struct import pack, unpack
from aiket.trace_format import SITE_ID_BITS, SITE_ID_MASK

clock = 100
site_id = 3
record = pack("<II", ((clock << SITE_ID_BITS) | site_id) & 0xffffffff, 7)
tag, payload = unpack("<II", record)
print(record.hex(" "))
print(tag >> SITE_ID_BITS, tag & SITE_ID_MASK, payload)
```

```text
03 19 00 00 07 00 00 00
100 3 7
```

`payload_addend` 保存在站点元数据中，由解码端应用。若观察 `UR4 - 1`，探针可以写出当前 `UR4` 的原值。在解释 `trace.bin` 时要使用与该二进制匹配的 `patched.json`。

## 看一段实际编码器能发出的指令形态

假设在 SM90 上已经为站点 3 选好 `R8`、`P0` 与游标寄存器对 `UR2:UR3`。载荷正好在 `R9`。以下省略调度控制位，用具体寄存器展示配对存储路径。

```text
ELECT P0, URZ, ~URZ
CS2R.32 R8, SR_CLOCKLO
LEA R8, R8, 0x3, 0x6
@P0 STG.E.64 [RZ.U32+UR2], R8
UIADD3.64 UR2, UR2, 0x8, URZ
```

`ELECT` 从参与的 lane 中选一名写者。计时和构造 tag 后，64 位 store 同时消费偶数起始的一对 GPR。游标前进时带 wait，须先让 store 取完地址和数据，再复用它们。

| 载荷所在位置 | 可以怎样发射 |
| --- | --- |
| 奇数 GPR，前一偶数 GPR 可借 | 用偶数半写 tag，配对写出 |
| UR，空闲偶数对充足 | 将 UR 复制到高半，再写 64 位 |
| UR，只能使用一个临时 GPR | 先写 tag，等源数据被取走，复用该 GPR 写载荷 |
| 可证明记录载荷字一直为零 | 可以省掉载荷字的 store |

最后一种优化要求 `stop` 模式、没有同步站点，且全体站点都无 GPR/UR 载荷。缓冲区从零开始，静态加数仍可由解码器应用。局部一个站点恰好记录 0 不足以推出整份计划都可省写。

`encode_cs2r_clock32` 等函数返回单条 128 位机器字。可以单独验证控制字段与长度，不需要启动 CUDA。

```python
from aiket.isa import Control
from aiket.isa.emit import encode_cs2r_clock32

control = Control(stall=6, yield_flag=False)
word = encode_cs2r_clock32(8, control)
print(len(word.to_bytes(16, "little")))
print(hex(word & 0xffff), (word >> 16) & 0xff)
print(Control.from_word(word) == control)
```

```text
16
0x7805 8
True
```

## 同步点占用两个槽

内联同步点同时读出完整的 32 位 SM clock 和 64 位 globaltimer。在游标处写四个 32 位字，并将游标前移 16 字节。

```text
同步记录内偏移
+0x00   (sm_clock << 6) | site_id
+0x04   globaltimer 低 32 位
+0x08   sm_clock，完整 32 位
+0x0c   globaltimer 高 32 位
```

解码器先凭站点 ID 查出 `phase == "sync"`，才能识别后 8 字节属于同一个锚点。全程按普通记录每次解两个字，会误把后半部分当成另一个事件。

## 选择容量时数动态执行次数

`stop` 使用线性写入，设备端没有逐条容量钳制。必须按最忙的单个 warp 计算槽数，否则线性游标可能进入相邻 slab。

```text
每轮三个范围，各有 start 和 end，循环 20 轮
  普通记录   3 × 2 × 20 = 120 槽
  循环后点标记                 1 槽
  两次内联同步             2 × 2 槽
  合计                       125 槽
```

若容量为 128，`stop` 下每个 warp 需要 `32 + 128 × 8 = 1056` 字节。入口和出口时间已放在头部，不扣记录槽。

`ring` 像循环纸带，写完一条记录后比较游标相对基址的字节偏移，达到 `32 + capacity × 8` 就回到记录区起点。该路径另用一个 UR 和一个 UP。

```text
capacity = 4
头部   [ 0 ][ 1 ][ 2 ][ 3 ]
         ^                 |
         +-----------------+
下次写入的位置在退出时保存为相对 base 的偏移
```

有内联同步点的 ring 在 slab 尾额外预留 8 字节，容纳从最后一个普通槽开始的双槽写入。ring 保留有限历史，起点被覆盖的范围可能只剩结束事件。

## 出口与重定位

无条件 `EXIT` 前插入出口锚点，并将相应 wait 并入退出指令。对于带条件的早退，拼接器把原退出改成同条件分支，只有准备退出的路径去执行锚点。

```text
原布局                    新布局
@P0 EXIT                  @P0 BRA cold
继续计算                  继续计算
                          ...
                          cold: 写 exit anchor
                                EXIT
```

条件分支继承原退出的控制字。多个冷出口只有在资源能兼容时才能共享 stub。报告中的 `cold_exit_stub_count` 显示实际生成的数量。

拼接器在真正发射前先为每条原指令计算两个地址。`entry_map` 指向应先执行的插入序列，`pc_map` 指向被保留或替换的原指令位置。内部跳到旧 PC 0 的分支要跳过 INIT，否则循环会反复把游标重置。

| 控制转移 | 布局后需要处理的对象 |
| --- | --- |
| 直接分支 | 新源 PC 到新目标入口的位移 |
| 受支持的 `BRX` | 指令基址关系、constant2 跳表的有符号 32 位条目、`0x34` 目标 |
| `CALL.REL.NOINC` 与 `RET.REL.NODEC` | 调用目标、返回基址及构造返回 PC 的立即数 |

例如只有间接目标声明、却找不到对应局部 `LDC` 常量表载入，无法确认该改哪些数据。实现还拒绝具有 ELF 重定位的目标 constant2 表。最后按原代码节对齐要求填 NOP。

## 把报告读回到源站点

```bash
aiket splice U.cubin sites.json --capacity 128 -o patched.cubin
```

成功时写出 `patched.cubin` 和同名报告 `patched.json`。报告描述生成结果，可在运行前检查以下字段。

| 字段 | 能回答的问题 |
| --- | --- |
| `appended_param_ordinal`、`appended_param_c0_offset` | host 参数位置与设备读取位置 |
| `warp_slab_bytes`、`capacity_per_warp` | 应分配多少字节与记录槽 |
| `sites[].requested_pc`、`sites[].original_pc` | 请求边界与实际选定的原程序边界 |
| `sites[].coalesced_record` | 是否使用配对写入 |
| `sites[].probe_instruction_count` | 该站点生成几条记录指令 |

成功生成与反汇编候选可以核对结构。采集到多少 warp、是否遵守容量以及对原内核耗时的影响，要到运行阶段检查。

## 小结与下一章

一条记录已经有明确的写者、地址、布局与时间来源。下一章改看官方 IKET 已经定义好事件和收集器时，AIKET 如何把原来的计算放回正式观测路径。

[上一章 · 07](07-hazards-roles-and-zero-gpr.zh.md) · [下一章 · 09](09-official-iket-backend.zh.md)
