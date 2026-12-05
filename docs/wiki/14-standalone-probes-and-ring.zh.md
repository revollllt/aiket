# 14 Standalone 零原子无外部运行时探针：`INIT`、`RECORD`、`SYNC`、冷 `EXIT` 与环形缓冲

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：完整掌握 AIKET Standalone 模式的 per-warp slab 二进制缓冲布局、`UR` 全局游标分配策略，逐指令拆解 `INIT`、`RECORD`（普通 / 64-bit 合并 / 零 payload 省略 / 借谓词）、内联 16 字节 `SYNC`、无条件与冷桩 `EXIT` 去重，以及无分支 3 指令 `ring` 环形缓冲防溢出机制。
>
> **对应源码**：[aiket/trace_format.py](../../aiket/trace_format.py)、[aiket/standalone.py](../../aiket/standalone.py)

---

## 14.1 零原子、零持久 GPR、最低 5 条指令的秘密

传统的 GPU 内核追踪器（包括早期的共享缓冲方案）往往把所有 warp 的事件写进同一块全局数组，因此每打一次点都要发一条 `ATOMG.ADD` 抢全局下标——成千上万个 warp 同时砸向同一条缓存行，动辄制造数千周期的序列化排队，把原本想测的微秒级内核彻底测歪。

AIKET Standalone 的设计极简却彻底根治了这个问题：
1. **Per-Warp 独占 Slab**：给每个全局 warp 分配一块互不重叠的定长连续内存，**彻底消灭全局原子操作**；
2. **双统一寄存器偶对驻留（`0` 个持久 GPR）**：用原内核**完全未触碰**的两对偶数统一寄存器 **`ur_cursor_pair`** 和 **`ur_base_pair`** 分别保存当前 warp 的「写入游标」与「slab 基址」——因为同一 warp 的 32 个线程共享同一套 UR，全内核生命周期不占用任何 1 个 GPR；
3. **热路径单写者直写**：每个事件站点只需 `ELECT` 选出 1 个活线程，读 32-bit `SR_CLOCKLO`，用 1 条 `LEA` 把 `site_id` 塞进低 6 位，`@P STG.E [RZ.U32 + URcursor]` 直写内存，最后 `UIADD3.64` 把游标 `+8`，**最短仅 5 条指令**！

---

## 14.2 Per-Warp Slab 内存布局与 `tag` 打包格式

打开 [aiket/trace_format.py](../../aiket/trace_format.py)，每个 warp 的 slab 由 **32 字节固定头部** + **`capacity` 个 8 字节事件槽位**组成：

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
- **时间精度完全无损吗？** `sm_clock32 << 6` 相当于保留了 `SR_CLOCKLO` 的低 **26 位**（`2^26 = 67,108,864` 周期，在 1.5 GHz 下约 **44.7 ms** 才回绕一次）；解码器利用头部 32-bit `entry_sm_clock` 锚点并追踪 26-bit 单调回绕，能把每条记录无损还原成完整时间线（详见第 19 章）；
- **那内联 `SYNC` 锚点（16 字节 = 2 槽）怎么装？** `SYNC` 用来在长内核中途刷新 `(globaltimer64, sm_clock32)` 锚点，占连续 16 字节（见 [standalone.py:446-453](../../aiket/standalone.py#L446-L453)）：
  - `+0x00`：`(sm_clock32 << 6) | site_id`（非零 tag，标识这是 sync 站点）
  - `+0x04`：`globaltimer_lo`（低 32 位）
  - `+0x08`：`sm_clock32`（完整的 32-bit SM 周期数）
  - `+0x0C`：`globaltimer_hi`（高 32 位）

---

## 14.3 全局统一寄存器选型（`_select_unused_ur_pairs` & `_select_ring_temps`）

因为 `ur_base_pair` 和 `ur_cursor_pair` 必须在整个内核运行期间保持不被业务指令覆盖，[aiket/standalone.py](../../aiket/standalone.py#L106-L158) 制定了严格的 UR 挑选优先级：

1. **两个持久偶数对**：在 `0, 2, 4, ..., max_scratch_ur - 2`（上限 `62`）里找两个原内核**完全未出现过**（`not in used_registers`）的偶对——低号给 `ur_cursor_pair`，次低号给 `ur_base_pair`（少于 2 对则 fail-closed 报错）；
2. **一次性 `INIT` 临时 `ur_init_tmp`**：只在 `INIT` 阶段用完就扔，因此从高号往下找：优先挑全局未使用的 UR，找不到则退而求其次挑任何**在内核入口 `PC 0x0` 不活**的 UR；
3. **`ring` 模式专属临时寄存器**：`_select_ring_temps()` 额外需要 1 个全局未使用的 **`ur_ring_tmp`** 与 1 个全局未使用的统一谓词 **`up_ring_tmp`（`UP0..UP6`）**；若内核把 `UP0..UP6` 全用完了，直接提示改用 `--overflow-mode stop`。

---

## 14.4 四大探针逐指令拆解

### 1. `INIT` 入口探针（`_build_init_words`，[standalone.py:255-325](../../aiket/standalone.py#L255-L325)）

`INIT` 插在原内核 `PC 0x0` 之前，整个内核启动时仅执行一次，做三件事：
1. **用 Horner 展开算 3D `global_tid`**（`((((ctaid.z * gridDim.y + ctaid.y) * gridDim.x + ctaid.x) * blockDim.z + tid.z) * blockDim.y + tid.y) * blockDim.x + tid.x`），再 `SHF.R.U32.HI >> 5` 得到 `global_warp_id`；
   - **1D CTA 快捷优化（`init_1d_cta`）**：如果 cubin 的 `.nv.info` 声明了 `EIATTR_REQNTID` 且 `blockDim.y == 1`、`blockDim.z == 1`，直接跳过 `tid.z` 和 `tid.y` 两轮乘加，**立省 6 条指令**！
2. **算 `ur_base_pair` 与 `ur_cursor_pair`**：`R2UR` 把 `warp_id` 搬进 `ur_tmp`，`ULDC.64`/`LDCU.64` 读入追加参数 `trace_buf`，`UIMAD.WIDE.U32` 一步算出 64-bit `ur_base = trace_buf + warp_id * slab_bytes`，`UIADD3.64` 加 `32` 得到 `ur_cursor`；
3. **写 16 字节入口锚点并退休**：`ELECT` → `CS2R`（`globaltimer64`）→ `CS2R.32`（`sm_clock`）→ `S2R`（`SR_VIRTUALSMID`）→ 写出 `+0x00`（64-bit）与 `+0x08..+0x0C`（若 `r_acc, r_tmp` 恰好是连续偶对，合并成单条 `STG.E.64` 省 1 条指令！）→ 最后 1 条 `NOP` 带 `wait_mask = 1 << sb_stg` 确保所有 `STG` 源操作数捕获完毕，才把控制权交回原内核！

### 2. `RECORD` 热路径事件探针（`_build_record_words`，[standalone.py:361-429](../../aiket/standalone.py#L361-L429)）

这是影响观测开销的核心路径，根据 payload 类型有 **4 种精简形态**：

```text
[最简形态：elide_zero_payload=True（stop 模式、无 sync、所有站点均无 payload）—— 仅 5 条指令！]
  1. ELECT p_guard
  2. CS2R.32 r_clk, SR_CLOCKLO
  3. LEA r_clk, r_clk, site_id, 6
  4. @p_guard STG.E [RZ.U32 + URcursor + 0], r_clk       (read_barrier = sb_slot, stall = 4)
  5. UIADD3.64 URcursor, URcursor, 8, URZ                (wait_mask = 1 << sb_slot)
```

> 为什么 `elide_zero_payload` 可以省掉写 `+4` 的第二条 `STG.E`？因为整块 `trace_buf` 启动前已清零，且在 `stop` 模式无回绕覆盖、无 16-byte `SYNC` 错位覆盖的前提下，每个槽位的高 32 位天然永远是 `0`！

其余 3 种形态的精巧设计同样值得一提：
- **偶数对合并写（`coalesced = True`）**：当站点采集的是奇数编号 GPR payload（如 `R15`）且紧挨着它的偶数搭档 `R14` 恰好空闲时（或者采集 `UR` payload 且有空闲偶对 `r_clk:r_clk+1`），把 `r_clk` 放在偶号 `R14` 上，直接一条 **`STG.E.64 [URcursor + 0], R14`** 把 `(tag, payload)` 8 字节一次性写出，比两条 32-bit `STG.E` 省掉一半写事务！
- **`UR` payload 零额外 GPR 复用**：非合并路径下，先发 `STG.E.32` 写出 `r_clk`（`tag`），紧接着在 `MOV r_clk, URpayload` 上挂 `wait_mask = 1 << sb_slot`（等前一条 `STG` 抓完 `r_clk` 后原地覆写 `r_clk`！），再发 `STG.E.32 [URcursor + 4], r_clk`——全程依然只需 **1 个免费 GPR**！
- **7 谓词全活借用（`r_save_pred`）**：入口插 `SEL r_save_pred, RZ, 0x1, !p_guard`，末尾插 `ISETP.NE.AND p_guard, PT, r_save_pred, RZ, PT`（见第 12 章）。
- **自包含退休**：注意 `wait_mask = 1 << sb_slot` 始终打在探针自己的 `UIADD3.64` 上，**完全不修改原内核的任何一条后续指令**！

### 3. `SYNC` 周期校准锚点探针（`_build_sync_anchor_words`，[standalone.py:432-483](../../aiket/standalone.py#L432-L483)）

当单个长内核运行超过数十毫秒、SM 频率可能动态漂移（DVFS）时，除了头尾锚点，还可以在循环中插入 `phase='sync'` 的内联锚点：连读 `globaltimer64`（偶对 `r_gt_pair`）与 `sm_clock32`（`r_clk`），发 4 条 `STG.E.32` 写入 16 字节，最后 `UIADD3.64` 推进 `ur_cursor += 16`。

### 4. `EXIT` 退出锚点与冷桩去重（[standalone.py:1105-1199](../../aiket/standalone.py#L1105-L1199)）

一个真实 GPU 内核里往往不只有末尾 1 条无条件 `EXIT`，还会散落着许多**条件早退指令**（如边界检查 `@!P0 EXIT`）。如果在每条 `@!P0 EXIT` 之前直接塞进 5–8 条退出锚点指令，那些**根本不退出**的活跃 warp 每次路过都要白白跑一遍 `CS2R` + `STG`！

AIKET 的解法漂亮得像编译器后端教科书：
- **无条件 `EXIT`**：直接在 `EXIT` 前内联 `_build_exit_anchor_words()`，并在原 `EXIT` 指令的 OPEX `wait_mask` 上打入 `1 << sb_slot`；
- **条件 `@[!]P EXIT`**：**原地改写成 `@[!]P BRA cold_stub`**（且保留原 `EXIT` 的控制字 `stall`/`wait_mask`！），把退出锚点 + 真正的无条件 `EXIT` 全部搬到 `.text` 末尾的冷代码区！于是活跃的 fall-through warp 走过时**零额外退出锚点开销**！
- **贪心兼容分组去重**：多个条件 `EXIT` 如果共享一组在它们并集 `unavailable` 下都空闲的 `(gt_pair, clk, pred, sb_slot)` 且 `reclaimed` 标志一致，就**合并共用同一个 `cold_stub`**，极大压缩代码体积膨胀（结果记在 `report['deduplicated_cold_exit_stubs']`）。

---

## 14.5 `ring` 环形缓冲防溢出模式（无分支 3 指令回绕）

在长循环内核里，如果 `capacity` 设小了，默认的 `stop` 模式会在解码时把越界槽位判为溢出（如果真卡写穿还会踩到下一个 warp 的 slab，所以 `stop` 要求预估足够大的 `--capacity`）。而启用 **`--overflow-mode ring`** 后，每个 warp 的记录区变成一个真正的**无分支环形缓冲区**（永远保留最近的 `capacity` 条记录，绝不写穿相邻 warp 的 slab！）：

1. **每条 `RECORD` / `SYNC` 末尾追加 3 条零分支回绕指令**（`_build_ring_wrap_words`，[standalone.py:161-182](../../aiket/standalone.py#L161-L182)）：
   ```text
   1. UIADD3            ur_ring_tmp, ur_cursor_lo, -ur_base_lo, URZ   # offset = cursor - base
   2. UISETP.GE.U32.AND up_ring_tmp, UPT, ur_ring_tmp, ring_limit, UPT # offset >= 32 + 8*C ?
   3. @up_ring_tmp UIADD3.64 ur_cursor, ur_base, 32, URZ              # 若满，游标无分支复位回 +0x20！
   ```
2. **2-slot `SYNC` 的 1 槽护栏**：当 `overflow_mode == 'ring'` 且存在 `SYNC` 站点时，万一 `SYNC` 恰好从最后一个槽位 `capacity - 1` 开始写 16 字节，高 8 字节会落到 `ring_limit_bytes` 上！因此 [standalone.py:910-912](../../aiket/standalone.py#L910-L912) 自动把 `slab_bytes = ring_limit_bytes + WARP_RECORD_BYTES`（多留 1 个 8 字节护栏槽），确保哪怕最后一条是 16 字节 `SYNC` 也绝不越界！
3. **`EXIT` 写出 `ring_head_offset`**：退出锚点多发 3 条指令（`UIADD3` 算偏移 → `MOV` 进 `r_clk` → `STG.E.32` 写入 header `+0x1C`），宿主机解码器读到 `+0x1C` 就能精准找到最旧记录的起点，把环状数组无损展开回严格时间序（见第 20 章）。

---

## 14.6 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

直接调用 `aiket/standalone.py` 的探针构造函数，在 5 种典型配置下打印生成的机器码指令条数、首尾 `Control.wait_mask` 以及完整 `INIT` / `EXIT` 长度对照：

```python
from aiket.isa import Control
from aiket.standalone import (
    _build_exit_anchor_words,
    _build_init_words,
    _build_record_words,
    _build_sync_anchor_words,
)

def summarize(name: str, words: list[int]) -> None:
    ops = [f"0x{w & 0xFFF:03x}" for w in words]
    waits = [f"0x{Control.from_word(w).wait_mask:02x}" for w in words]
    rbs = [Control.from_word(w).read_barrier for w in words]
    print(f"{name:24s} | n={len(words):2d} | ops={ops}")
    print(f"{'':24s} |       wait_masks={waits} | read_barriers={rbs}")

summarize("RECORD elide_zero",   _build_record_words(1, 4, 5, 255, 2, 0, elide_zero_payload=True))
summarize("RECORD coalesced",    _build_record_words(2, 4, 6, 7,   2, 0, coalesced=True))
summarize("RECORD pred_borrow",  _build_record_words(3, 4, 5, 255, 2, 0, elide_zero_payload=True, r_save_pred=8))
summarize("RECORD ring_wrap",    _build_record_words(4, 4, 5, 255, 2, 0, elide_zero_payload=False, ring_wrap=(6, 10, 3, 544)))
summarize("SYNC 16-byte",        _build_sync_anchor_words(5, 4, 8, 10, 11, 2, 1))

init_3d = _build_init_words(0x160, 544, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=False)
init_1d = _build_init_words(0x160, 544, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=True)
exit_stop = _build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=None)
exit_ring = _build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=(4, 10))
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
