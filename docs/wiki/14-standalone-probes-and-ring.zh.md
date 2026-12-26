# 14 Standalone 零原子无外部运行时探针：`INIT`、`RECORD`、`SYNC`、冷 `EXIT` 与环形缓冲

> 语言：**中文** | [English](14-standalone-probes-and-ring.md) | [目录首页](README.zh.md)
>
> **本章目标**：完整掌握 AIKET Standalone 模式的 per-warp slab 二进制缓冲布局、`UR` 全局游标分配策略，逐指令拆解 `INIT`、`RECORD`（普通 / 64-bit 合并 / 零 payload 省略 / 借谓词）、内联 16 字节 `SYNC`、无条件与冷桩 `EXIT` 去重，以及无分支 3 指令 `ring` 环形缓冲防溢出机制。
>
> **对应源码**：[aiket/timeline/trace_format.py](../../aiket/timeline/trace_format.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)

---

## 14.1 零原子、零持久 GPR、最低 5 条指令的秘密

传统的 GPU 内核追踪器（包括早期的共享缓冲方案）往往把所有 warp 的事件写进同一块全局数组，因此每打一次点都要发一条 `ATOMG.ADD` 抢全局下标——成千上万个 warp 同时砸向同一条缓存行，动辄制造数千周期的序列化排队，把原本想测的微秒级内核彻底测歪。

AIKET Standalone 的设计极简却彻底根治了这个问题：
1. **Per-Warp 独占 Slab**：在每个 CTA 的线程数是 `32` 的正整数倍这一前提下，给每个全局 warp（`global_tid >> 5`）分配一块互不重叠的定长连续内存，**彻底消灭全局原子操作**（若某个 launch 的每 CTA 线程数不是 `32` 的倍数，相邻 CTA 的尾部 warp 会共享同一个 `global_tid >> 5`，因此当前 Standalone 协议要求每 CTA 线程数为 `32` 的正整数倍，解码器 [scan.py:69](../../aiket/timeline/scan.py#L69) 也会显式拒绝非整 warp CTA）；
2. **双统一寄存器偶对驻留（`0` 个持久 GPR）**：用原内核**完全未触碰**的两对偶数统一寄存器 **`ur_cursor_pair`** 和 **`ur_base_pair`** 分别保存当前 warp 的「写入游标」与「slab 基址」——因为同一 warp 的 32 个线程共享同一套 UR，全内核生命周期不占用任何 1 个 GPR；
3. **热路径单写者直写**：每个事件站点只需 `ELECT` 选出 1 个活线程，读 32-bit `SR_CLOCKLO`，用 1 条 `LEA` 把 `site_id` 塞进低 6 位，`@P STG.E [RZ.U32 + URcursor]` 直写内存，最后 `UIADD3.64` 把游标 `+8`，**最短仅 5 条指令**！

---

## 14.2 Per-Warp Slab 内存布局与 `tag` 打包格式

打开 [aiket/timeline/trace_format.py](../../aiket/timeline/trace_format.py)，每个 warp 的 slab 由 **32 字节固定头部** + **`capacity` 个 8 字节事件槽位**组成：

```text
warp_id 的 slab 基址 = trace_buf + warp_id * slab_bytes
  ┌─────────────────────────────────────────────────────────────────────┐
  │ +0x00 .. +0x07 : entry_globaltimer (uint64, ns)   ← INIT 写入       │
  │ +0x08 .. +0x0B : entry_sm_clock    (uint32, cyc)  ← INIT 写入       │
  │ +0x0C .. +0x0F : virtual_smid      (uint32)       ← INIT 写入       │
  │ +0x10 .. +0x17 : exit_globaltimer  (uint64, ns)   ← EXIT 写入       │
  │ +0x18 .. +0x1B : exit_sm_clock     (uint32, cyc)  ← EXIT 写入       │
  │ +0x1C .. +0x1F : ring_head_offset  (uint32, 仅 ring 模式有效，否则 0)│
  ├─────────────────────────────────────────────────────────────────────┤
  │ +0x20 .. +0x27 : Record[0] = (tag: u32, payload: u32)               │
  │ +0x28 .. +0x2F : Record[1] = (tag: u32, payload: u32)               │
  │ ...                                                                 │
  │ +0x20 + 8*(C-1): Record[C-1]                                        │
  │ [若 overflow_mode=='ring' 且含 SYNC 站点：末尾额外追加 1 个 8B 护栏槽]  │
  └─────────────────────────────────────────────────────────────────────┘
```

事件槽位里的第一个 32-bit 字 `tag` 怎么同时装下时间戳与站点编号？靠 `SITE_ID_BITS = 6` 的紧凑位打包：

```text
  bit 31 ................................. 6 | bit 5 .......... 0
  +------------------------------------------+--------------------+
  |      (sm_clock32 << 6) & 0xFFFFFFFF      | site_id (1 .. 63)  |
  +------------------------------------------+--------------------+
```

- **`site_id == 0` 保留为空槽哨兵**：宿主机分配的 `trace_buf` 启动前整块清零，解码器扫到 `tag == 0` 即知该槽位未被写入；因此单个内核最多支持 `MAX_STANDALONE_SITES = 63` 个独立站点（1-based `1..63`）；
- **26-bit 时间戳回绕与解卷边界**：`sm_clock32 << 6` 相当于保留了 `SR_CLOCKLO` 的低 **26 位**（`2^26 = 67,108,864` 周期，在 1.5 GHz 下约 **44.7 ms** 一圈）；解码器利用头部 32-bit `entry_sm_clock` 锚点并按 26-bit 无符号模差单调推进——只要相邻记录或锚点间隔小于一整圈（`< 2^26` 周期），即可唯一还原时间线（若两次相邻记录之间跨过一整圈以上，模数圈数本身存在歧义，此时应插内联 `SYNC` 锚点重新锁定 32-bit 相位，详见 [第 19 章](19-sm-clock-calibration-and-wrap.zh.md)）；
- **那内联 `SYNC` 锚点（16 字节 = 2 槽）怎么装？** `SYNC` 用来在长内核中途刷新 `(globaltimer64, sm_clock32)` 锚点，占连续 16 字节（见 [probes.py:270](../../aiket/instrumentation/probes.py#L270)）：
  - `+0x00`：`(sm_clock32 << 6) | site_id`（非零 tag，标识这是 sync 站点）
  - `+0x04`：`globaltimer_lo`（低 32 位）
  - `+0x08`：`sm_clock32`（完整的 32-bit SM 周期数）
  - `+0x0C`：`globaltimer_hi`（高 32 位）

---

## 14.3 统一寄存器分配

因为 `ur_base_pair` 和 `ur_cursor_pair` 必须在整个内核运行期间保持不被业务指令覆盖，[aiket/instrumentation/scratch.py](../../aiket/instrumentation/scratch.py#L21) 制定了严格的 UR 挑选优先级：

1. **两个持久偶数对**：在 `0, 2, 4, ..., max_scratch_ur - 2`（上限 `62`）里找两个原内核**完全未出现过**（`not in used_registers`）的偶对——低号给 `ur_cursor_pair`，次低号给 `ur_base_pair`（少于 2 对则 fail-closed 报错）；
2. **一次性 `INIT` 临时 `ur_init_tmp`**：只在 `INIT` 阶段用完就扔，因此从高号往下找：优先挑全局未使用的 UR，找不到则退而求其次挑任何**在内核入口 `PC 0x0` 不活**的 UR；
3. **边界检查**。只要存在记录站点，[`allocate_warp_slab()`](../../aiket/instrumentation/scratch.py#L63) 就会为 `stop` 和 `ring` 两种模式保留一个全程未用的 UR 和一个统一谓词（`UP0..UP6`）。偏移量可以复用 `INIT` 的临时 UR，前提是原内核和所有站点的载荷都不使用它。

---

## 14.4 四大探针逐指令拆解

### 1. `INIT` 入口探针（`build_init_words`，[probes.py:82](../../aiket/instrumentation/probes.py#L82)）

`INIT` 插在原内核 `PC 0x0` 之前，每个进入该内核的 warp 启动时各执行一次（循环回边经 `branch_entry_map[0]` 跳过 `INIT`），做三件事：
1. **用 Horner 展开算 3D `global_tid`**（`((((ctaid.z * gridDim.y + ctaid.y) * gridDim.x + ctaid.x) * blockDim.z + tid.z) * blockDim.y + tid.y) * blockDim.x + tid.x`），再 `SHF.R.U32.HI >> 5` 得到 `global_warp_id`；
   - **1D CTA 快捷优化（`init_1d_cta`）**：如果 cubin 的 `.nv.info` 声明了 `EIATTR_REQNTID` 且 `blockDim.y == 1`、`blockDim.z == 1`，直接跳过 `tid.z` 和 `tid.y` 两轮乘加，**立省 6 条指令**！
2. **算 `ur_base_pair` 与 `ur_cursor_pair`**：`R2UR` 把 `warp_id` 搬进 `ur_tmp`，`ULDC.64`/`LDCU.64` 读入追加参数 `trace_buf`，`UIMAD.WIDE.U32` 一步算出 64-bit `ur_base = trace_buf + warp_id * slab_bytes`，`UIADD3.64` 加 `32` 得到 `ur_cursor`；
3. **写 16 字节入口锚点并退休**：`ELECT` → `CS2R`（`globaltimer64`）→ `CS2R.32`（`sm_clock`）→ `S2R`（`SR_VIRTUALSMID`）→ 写出 `+0x00`（64-bit）与 `+0x08..+0x0C`（若 `r_acc, r_tmp` 恰好是连续偶对，合并成单条 `STG.E.64` 省 1 条指令！）→ 最后 1 条 `NOP` 带 `wait_mask = 1 << sb_stg` 确保所有 `STG` 源操作数捕获完毕，才把控制权交回原内核！

### 2. `RECORD` 热路径事件探针（`build_record_words`，[probes.py:214](../../aiket/instrumentation/probes.py#L214)）

这是影响观测开销的核心路径，根据 payload 类型有 **4 种精简形态**：

```text
[最简形态：elide_zero_payload=True（stop 模式下每个无 payload 的站点，与其他站点无关）—— 仅 5 条指令！]
  1. ELECT p_guard
  2. CS2R.32 r_clk, SR_CLOCKLO
  3. LEA r_clk, r_clk, site_id, 6
  4. @p_guard STG.E [RZ.U32 + URcursor + 0], r_clk       (read_barrier = sb_slot, stall = 4)
  5. UIADD3.64 URcursor, URcursor, 8, URZ                (wait_mask = 1 << sb_slot)
```

> 为什么 `elide_zero_payload` 可以省掉写 `+4` 的第二条 `STG.E`？因为整块 `trace_buf` 启动前已清零，`stop` 模式下每个保留的槽位只写一次，没写过的高 32 位始终是 `0`。溢出后反复覆盖的只有末尾的 sink 槽位，解码器只读它的 tag。因此每个站点可以单独判断，同一计划里带 payload 的站点照常写入。`ring` 模式会重复使用槽位，仍需写满两个字。

其余 3 种形态的精巧设计同样值得一提：
- **偶数对合并写（`coalesced = True`）**：当站点采集的是奇数编号 GPR payload（如 `R15`）且紧挨着它的偶数搭档 `R14` 恰好空闲时（或者采集 `UR` payload 且有空闲偶对 `r_clk:r_clk+1`），把 `r_clk` 放在偶号 `R14` 上，用单条 **`STG.E.64 [URcursor + 0], R14`** 把原本两条 32-bit 写合并为一条 64-bit 写！
- **`UR` payload 零额外 GPR 复用**：非合并路径下，先发 `STG.E.32` 写出 `r_clk`（`tag`），紧接着在 `MOV r_clk, URpayload` 上挂 `wait_mask = 1 << sb_slot`（等前一条 `STG` 抓完 `r_clk` 后原地覆写 `r_clk`！），再发 `STG.E.32 [URcursor + 4], r_clk`——全程依然只需 **1 个免费 GPR**！
- **7 谓词全活借用（`r_save_pred`）**：入口插 `SEL r_save_pred, RZ, 0x1, !p_guard`，末尾插 `ISETP.NE.AND p_guard, PT, r_save_pred, RZ, PT`（见第 12 章）。
- **自包含退休**：注意 `wait_mask = 1 << sb_slot` 始终打在探针自己的 `UIADD3.64` 上，**完全不修改原内核的任何一条后续指令**！

### 3. `SYNC` 周期校准锚点探针（`build_sync_anchor_words`，[probes.py:270](../../aiket/instrumentation/probes.py#L270)）

当单个长内核运行超过数十毫秒、SM 频率可能动态漂移（DVFS）时，除了头尾锚点，还可以在循环中插入 `phase='sync'` 的内联锚点：连读 `globaltimer64`（偶对 `r_gt_pair`）与 `sm_clock32`（`r_clk`），发 4 条 `STG.E.32` 写入 16 字节，最后 `UIADD3.64` 推进 `ur_cursor += 16`。

### 4. `EXIT` 退出锚点与冷桩去重（[relocation.py:175](../../aiket/instrumentation/relocation.py#L175)）

一个真实 GPU 内核里往往不只有末尾 1 条无条件 `EXIT`，还会散落着许多**条件早退指令**（如边界检查 `@!P0 EXIT`）。如果在每条 `@!P0 EXIT` 之前直接塞进 5–8 条退出锚点指令，那些**根本不退出**的活跃 warp 每次路过都要白白跑一遍 `CS2R` + `STG`！

AIKET 的解法漂亮得像编译器后端教科书：
- **无条件 `EXIT`**：直接在 `EXIT` 前内联 `build_exit_anchor_words()`，并在原 `EXIT` 指令的 OPEX `wait_mask` 上打入 `1 << sb_slot`；
- **条件 `@[!]P EXIT`**：**原地改写成 `@[!]P BRA cold_stub`**（且保留原 `EXIT` 的控制字 `stall`/`wait_mask`！），把退出锚点 + 真正的无条件 `EXIT` 全部搬到 `.text` 末尾的冷代码区！于是活跃的 fall-through warp 走过时**零额外退出锚点开销**！
- **贪心兼容分组与按机器字去重**：多个条件 `EXIT` 若 `reclaimed` 标志一致，且在取**最小可用 GPR 配额**、**合并 `unavailable` 集合**与**合并占用 scoreboard 槽位**后仍能通过 `try_exit_resources()` 分配出公共 `(gt_pair, clk, pred, sb_slot)`，就会合并进同一分组；最终生成的冷桩再按完整机器字序列去重，报告中的 `deduplicated_cold_exit_stubs` 等于条件 `EXIT` 站点数减去唯一冷桩数。

---

## 14.5 线性 `stop` 容量前提与 `ring` 无分支环形缓冲模式

首先必须明确默认 **`--overflow-mode stop`** 的精确语义：
- **设备端并不在达到 `capacity` 时主动停写！** `stop` 模式的探针只做线性 `ur_cursor += 8`（普通 `RECORD` 占 **1 槽**，内联 `SYNC` 占 **2 槽**）；如果运行期单 warp 写入槽数超过 `--capacity`，游标会继续向后写穿并踩到相邻 warp 的 slab（乃至越出整块 `trace_buf`）。因此 `stop` 模式要求用户提前预估足够大的 `--capacity`；
- 宿主机解码器在 `stop` 模式下最多只扫描前 `capacity` 个槽位，只要 `used >= capacity`（包括恰好写满）即把该 warp 标记为 `overflow` 并提示调大 `--capacity` 或切换 `ring` 模式。

对于迭代次数极长或未知的循环，启用 **`--overflow-mode ring`** 后，每个 warp 的记录区变成一个**设备端无分支环形缓冲区**（绝不写穿相邻 warp 的 slab）：

1. **每条 `RECORD` / `SYNC` 末尾追加 3 条零分支回绕指令**（`build_ring_wrap_words`，[probes.py:22](../../aiket/instrumentation/probes.py#L22)）：
   ```text
   1. UIADD3            ur_ring_tmp, ur_cursor_lo, -ur_base_lo, URZ   # offset = cursor - base
   2. UISETP.GE.U32.AND up_ring_tmp, UPT, ur_ring_tmp, ring_limit, UPT # offset >= 32 + 8*C ?
   3. @up_ring_tmp UIADD3.64 ur_cursor, ur_base, 32, URZ              # 若满，游标无分支复位回 +0x20！
   ```
2. **关于 1-slot 护栏与 `ring` + `SYNC` 混用边界**：当 `overflow_mode == 'ring'` 且存在 `SYNC` 站点时，[`allocate_warp_slab()`](../../aiket/instrumentation/scratch.py#L63) 会把 `slab_bytes = ring_limit_bytes + WARP_RECORD_BYTES`（多留 1 个 8 字节护栏槽），防止从末槽 `capacity - 1` 起写的 16 字节 `SYNC` 越过 slab 尾部。**但请注意当前格式的一条重要边界**：由于 1 槽 `RECORD` 与 2 槽 `SYNC` 长度不等，若在同一环形缓冲中混用两者且发生回绕覆盖，新的 1 槽 `RECORD` 可能只覆写掉旧 `SYNC` 的前半槽而留下孤立的后半槽，导致解码器把该残留字误当成普通 tag（引发伪事件或 `Unknown site_id`）。因此，**`ring` 模式推荐仅用于全 1-slot `RECORD` 追踪；若需内联 `SYNC` 锚点，请配合足够 `--capacity` 的 `stop` 模式**！
3. **`EXIT` 写出 `ring_head_offset`**：退出锚点多发 3 条指令（`UIADD3` 算偏移 → `MOV` 进 `r_clk` → `STG.E.32` 写入 header `+0x1C`），宿主机解码器读到 `+0x1C` 即可从最旧槽位起按两段顺序把纯 1-slot 环状数组展开回时间序（详见 [第 20 章](20-compact-binary-pftrace-and-merge.zh.md)）。

---

## 14.6 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

直接调用 `aiket/instrumentation/probes.py` 的探针构造函数，在 5 种典型配置下打印生成的机器码指令条数、首尾 `Control.wait_mask` 以及完整 `INIT` / `EXIT` 长度对照：

```python
from aiket.isa import Control
from aiket.instrumentation.probes import (
    build_exit_anchor_words,
    build_init_words,
    build_record_words,
    build_sync_anchor_words,
)

def summarize(name: str, words: list[int]) -> None:
    ops = [f"0x{w & 0xFFF:03x}" for w in words]
    waits = [f"0x{Control.from_word(w).wait_mask:02x}" for w in words]
    rbs = [Control.from_word(w).read_barrier for w in words]
    print(f"{name:24s} | n={len(words):2d} | ops={ops}")
    print(f"{'':24s} |       wait_masks={waits} | read_barriers={rbs}")

summarize("RECORD elide_zero",   build_record_words(1, 4, 5, 255, 2, 0, elide_zero_payload=True))
summarize("RECORD coalesced",    build_record_words(2, 4, 6, 7,   2, 0, coalesced=True))
summarize("RECORD pred_borrow",  build_record_words(3, 4, 5, 255, 2, 0, elide_zero_payload=True, r_save_pred=8))
summarize("RECORD ring_wrap",    build_record_words(4, 4, 5, 255, 2, 0, elide_zero_payload=False, ring_wrap=(6, 10, 3, 544)))
summarize("SYNC 16-byte",        build_sync_anchor_words(5, 4, 8, 10, 11, 2, 1))

init_3d = build_init_words(0x160, 544, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=False)
init_1d = build_init_words(0x160, 544, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=True)
exit_stop = build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=None)
exit_ring = build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=(4, 10))
print(f"INIT 3D={len(init_3d)} insns, INIT 1D={len(init_1d)} insns (saved {len(init_3d) - len(init_1d)})")
print(f"EXIT stop={len(exit_stop)} insns, EXIT ring={len(exit_ring)} insns")
```

预期输出：

```text
RECORD elide_zero        | n= 5 | ops=['0x82f', '0x805', '0x811', '0x986', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x01'] | read_barriers=[7, 7, 7, 0, 7]
RECORD coalesced         | n= 5 | ops=['0x82f', '0x805', '0x811', '0x986', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x01'] | read_barriers=[7, 7, 7, 0, 7]
RECORD pred_borrow       | n= 7 | ops=['0x807', '0x82f', '0x805', '0x811', '0x986', '0x897', '0x20c']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00'] | read_barriers=[7, 7, 7, 7, 0, 7, 7]
RECORD ring_wrap         | n= 9 | ops=['0x82f', '0x805', '0x811', '0x986', '0x986', '0x897', '0x290', '0x88c', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00', '0x00', '0x00'] | read_barriers=[7, 7, 7, 0, 0, 7, 7, 7, 7]
SYNC 16-byte             | n= 9 | ops=['0x82f', '0x805', '0x805', '0x811', '0x986', '0x986', '0x986', '0x986', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x02'] | read_barriers=[7, 7, 7, 7, 1, 1, 1, 1, 7]
INIT 3D=28 insns, INIT 1D=22 insns (saved 6)
EXIT stop=5 insns, EXIT ring=8 insns
```

一眼看清所有关键数字：
- `elide_zero` 和 `coalesced` 都只要短短 **5 条指令**，且 `STG`（`0x986`）挂上 `rb=0` 后立刻被最后一条 `UIADD3.64`（`0x897`）用 `wm=0x01` 自包含回收；
- `pred_borrow` 前后各包 1 条 `SEL`（`0x807`）和 `ISETP`（`0x20c`），变成 7 条指令；
- `ring_wrap` 在末尾顺手接上 `UIADD3`（`0x290`）→ `UISETP`（`0x88c`）→ `@UP UIADD3.64`（`0x897`），全程零分支；
- `INIT 1D` 比 `INIT 3D` 实实在在省下 6 条指令，且因 `r_acc=2, r_tmp=3` 是连续偶对，自动合并成了 64-bit 头部写（总长仅 22 条指令）！

---

## 小结与下一章

本章把 Standalone 模式从 slab 内存布局到 4 类探针、再到无分支 `ring` 回绕和冷 `EXIT` 去重完整拆解了一遍。

但把这些探针插进 `.text` 之后，原内核几乎所有指令的 PC 都向后挪了！原本跳往 `0x120` 的 `BRA`、`BSSY`、相对函数调用 `CALL.REL`/`RET.REL`、乃至查 `.nv.constant2` 跳转表的间接跳转 `BRX` 都会全部指歪。下一章 [15 二进制重定位全解析：`pc_map` / `branch_entry_map`、`BRA` / `BSSY`、`CALL.REL` 与 `BRX` 跳转表](15-binary-relocation-bra-call-brx.zh.md) 将彻底讲清 AIKET 如何把每一条控制流边和 ELF 元数据毫厘不差地重新焊牢。
