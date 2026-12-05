# 12 Hopper `USETMAXREG` Warp 角色配额、末尾保留 GPR 与全谓词借用

> 语言：**中文** | [English](12-usetmaxreg-roles-and-predicate-borrow.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 Hopper（SM90）动态寄存器重分配（`USETMAXREG`）如何让同一内核里的不同 warpgroup 拥有截然不同的可用 GPR 上限，精读 `register_budgets()` 路径敏感有限状态机，搞懂 SM90/SM120 末尾 2 个硬件保留寄存器（`guaranteed_cap - 2`）的实证约束，并掌握 AIKET 在极端饱和点位依然保持 `+0 GPR` 的三大逃生阀——记分牌回收、7 谓词全活时的 `SEL`/`ISETP` 借用，以及不改变观测语义的 ±3 指令局部窗口微移。
>
> **对应源码**：[aiket/roles.py](../../aiket/roles.py)、[aiket/standalone.py](../../aiket/standalone.py)

---

## 12.1 当一个内核里「有的 warp 只有 24 个寄存器，有的却有 232 个」

在旧架构的静态内核里，整份内核只有一个统一的寄存器配额——就是第 04 章在全局 `.nv.info` 里读到的 `EIATTR_REGCOUNT (0x2F)`。

但从 Hopper（SM90）开始，像 FlashAttention-3 和 FlashMLA 这样的 Warp-Specialized 生产内核普遍使用 PTX `setmaxnreg`（编译为 SASS `USETMAXREG`）在运行期动态瓜分 SM 的 64K 寄存器池：
- 启动时 `EIATTR_REGCOUNT` 可能是 `168`（所有 12 个 warp 各分 168 个 GPR）；
- 进门之后，**生产者班组（`WG0`）** 执行 `USETMAXREG.DEALLOC.CTAPOOL 24`，把多余的 144 个寄存器退回 CTA 池子，自己只留 **`R0..R23`**；
- **消费者班组（`WG1` / `WG2`）** 执行 `USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232`（配合重试循环），从池子里抢走这些寄存器，把自己的上限扩到 **`232`**！

想一想如果忽略动态配额会发生什么：
- 如果探针在 `WG0` 执行完 `DEALLOC 24` 之后，看到 `R30` 既不在 `live` 里也不在 `holds` 里，顺手借了 `R30` —— **直接越界崩溃**（`WG0` 此时根本不拥有 `R30`！）；
- 反之，如果不知道 `WG1` 已经成功 `TRY_ALLOC 232`，探针在 `WG1` 内部误以为上限仍是启动时的 `168`，就会错失 `R168..R229` 这片宝贵的可用空间！

---

## 12.2 路径敏感配额状态机：`register_budgets()` 如何跟紧 `TRY_ALLOC` 重试环？

看一段 Hopper 内核里 `setmaxnreg.inc` 编译出的真实 SASS 协议（见 [aiket/roles.py](../../aiket/roles.py#L121-L236) 注释）：

```text
  ┌──► 0x10: USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232    # 尝试扩容到 232；成功则 UP0=True，失败则 UP0=False
  │    0x20: PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0   # 把统一谓词 UP0 复制到线程谓词 P0（0x80 = AND(PT,PT,UP0)）
  └─── 0x30: @!P0 BRA 0x10                            # 失败则跳回 0x10 重试！
       0x40: ... 消费者主计算 ...                       # 只有 P0==True（即 UP0==True）才能走到这里！
```

如果只做普通「不带条件事实」的数据流合并，分析器走到 `0x30` 时会认为「失败路径（`cap = 168`）也有可能掉到 `0x40`」，于是算出 `guaranteed_caps[0x40] = min(168, 232) = 168`——完全丢失了扩容事实！

`register_budgets()`（[aiket/roles.py](../../aiket/roles.py#L172-L236)）的解法非常漂亮：**在有限状态 `(cap, original_cap, facts)` 中同时携带当前配额与存活的布尔谓词事实 `facts`**：

1. **在 `USETMAXREG.TRY_ALLOC.CTAPOOL UPk, requested` 处分裂成两个关联状态**：
   - 失败分支：`(cap, original_cap, retained | {UPk: False})`（配额维持原值 `cap`，且记住 `UPk == False`）；
   - 成功分支：`(requested, original_requested, retained | {UPk: True})`（配额升为 `requested`，且记住 `UPk == True`）；
   - 同时做健全性校验：`requested` 必须在 `24..256` 之间且是 `8` 的倍数，并且不能低于当前可达 `cap`（`DEALLOC` 则不能高于当前可达 `cap`）。
2. **跟踪 `PLOP3.LUT` 谓词复制**：精确识别 `PLOP3.LUT Pd, PT, PT, PT, [!]UPk, 0x80, 0`（`0x80` 对应三输入真值表 `A & B & C`，因为 `A=B=PT`，实质就是 `Pd = [!]UPk`），把 `UPk` 的真假值传播给 `P0`！
3. **在条件分支 `BRA` / `BRA.U` 处按已知事实精确剪枝**：
   - 当状态 `(168, ..., {P0: False})` 走到 `0x30: @!P0 BRA 0x10` 时，`guard_value = not False = True`，**只能走跳转边回 `0x10`**，绝不会漏进 `0x40`；
   - 当状态 `(232, ..., {P0: True})` 走到 `0x30: @!P0 BRA 0x10` 时，`guard_value = not True = False`，**只能走顺序边进 `0x40`**！
4. **任何改写谓词的指令都会清掉对应旧事实**（`retained = {p: v for p, v in facts if p not in instruction.writes}`），未知定义只损失精度、绝不伪造成功分配；最后对每个可达 PC 取 `guaranteed_caps[pc] = min(possible_caps[pc])`。注意整个配额模型建立在一个前提之上：**原内核自身的 launch 配置与 warpgroup `setmaxnreg` 协议是合法的**（分析器验证配额边界与单调性，但不替用户验证 CTA 级总寄存器池是否死锁），在此前提下 `guaranteed_caps[pc]` 给出任意到达路径都满足的下界。

---

## 12.3 末尾 2 个硬件保留寄存器（`guaranteed_cap - 2`）

拿到了 `guaranteed_caps[cand_pc]`，是不是就能借用 `0 .. guaranteed_cap - 1` 的全部 GPR？

**不行！** 在已观测的 SM90 / SM120 实卡生产内核镜像（如 H20 静态 `240`、H100 动态 `160` 配额，以及 SM120 RTX 6000D 的 `238` 和 `255` 内核）上，AIKET 采用了一条基于实证的保守后端规则：**保留名义配额上限的末尾 2 个寄存器编号不作借用**（例如 `guaranteed_cap = 240` 时可用前缀为 `R0..R237`，`255` 时为 `R0..R252`），避免触及后端或硬件保留尾槽引发异常。

因此 [aiket/standalone.py](../../aiket/standalone.py#L76) 与 `_usable_gpr_cap()` 和 [aiket/roles.py](../../aiket/roles.py#L115-L118) 严格执行保守上限：

```python
SM90_RESERVED_TAIL_GPRS = 2
cap = max(0, min(guaranteed_cap - SM90_RESERVED_TAIL_GPRS, 255))
# 允许分配的 scratch GPR 严格落在 range(0, cap) 内（例如 guaranteed_cap=168 -> R0..R165）
```

> 顺带提一下 `roles.py` 里的另外两个辅助接口（主要服务于第 16 章的官方 IKET 后端与原生生命表模式）：
> - `warp_lifetime_accesses(rows, role_facts)`：由调用方显式提供经源码证明的 `RoleFacts`（`block_threads` + 每个 warp 在已知角色分派分支上的目标选择），绝不自动瞎猜角色，只在此前提下计算每个 PC 上可能到达的 warp 集合及其生命周期访问集；
> - `apply_quota_edits(rows, edits)`：在明确用户请求时直接修改 8-bit `USETMAXREG` 立即数字段（opcode `0x9c8`，bits `32..39`，范围 `24..248` 且为 8 的倍数），仅做确定性改写而不做配额搜索。

---

## 12.4 极端饱和点的「三大零 GPR 逃生阀」

在 240 / 255 寄存器吃满的生产内核里，哪怕精确算出了配额与六路禁用集合，某些热点 PC 依然可能撞上三种极端资源枯竭：**6 块记分牌全占满**、**7 个谓词全活**、或者**当前 PC 恰好连 1 个空闲 GPR 都没有**。

`splice_standalone_sm_clock()`（[aiket/standalone.py](../../aiket/standalone.py#L951-L1080)）准备了三道逐级触发的零 GPR 逃生阀，在不涨 1 个 GPR 的前提下尽量安全落地；如果三道逃生阀全部用尽后仍无法找到满足约束的寄存器或谓词，拼接器会**拒绝猜测并直接抛出 `ValueError`（fail-closed）**：

### 逃生阀 1：记分牌槽位回收（`_pick_free_scoreboard`）

Standalone 探针的 `STG.E` 需要占用 1 块记分牌（`read_barrier = sb_slot`）保护源寄存器，直到紧接着的 `UIADD3.64` 用 `wait_mask` 回收它。如果当前 PC 上 `SB0..SB5` 已经**6 块全被原内核占着**怎么办？

AIKET 不会直接报错退出，而是挑出 1 块槽位 `sb_slot` 并标记 `reclaimed = True`，在探针的**第一条指令**上打上 `wait_mask = 1 << sb_slot`：先把该槽位原本挂着的旧操作安全等完退役，再放心把它借给探针自己的 `STG.E` 使用（探针结束前同样会把该槽位等空，不留后患）！

### 逃生阀 2：7 个谓词全活时的临时借用（`SEL` 保存 + `ISETP.NE.AND` 还原）

每个探针都需要 1 个空闲谓词 `p_guard`（`P0..P6`）来承接 `ELECT p_guard`（选出 warp 里唯一一个写者线程）。如果 `P0..P6` 全部在 `unavailable` 里怎么办（这在复杂 softmax/mask 循环里非常常见）？

看 [aiket/standalone.py](../../aiket/standalone.py#L996-L1018) 与 `_build_record_words()`（[L384-L428](../../aiket/standalone.py#L384-L428)）：
1. 在 `P0..P6` 中筛选出**没有正在飞行的 scoreboard 读/写 hold**（即既不在 `holds.reads` 也不在 `holds.writes` 中）的候选谓词；如果调用方显式指定了 `preserve_predicate` 且该谓词正处于 hold 中，即使另有其他候选也会拒绝该候选 PC；如果全部 7 个谓词都在异步 hold 中，同样诚实报错；
2. 多借 1 个空闲 GPR `r_save_pred`（普通事件从需要 1 个免费 GPR 变成需要 2 个）；
3. 探针入口先发一条 **`SEL r_save_pred, RZ, 0x1, !p_guard`**（把 1-bit 布尔值 `p_guard` 无损存成整数 `0` 或 `1` 放进 `r_save_pred`）；
4. 随后照常执行 `ELECT p_guard` + `CS2R` + `LEA` + `@p_guard STG.E` + `UIADD3.64`；
5. 探针末尾发一条 **`ISETP.NE.AND p_guard, PT, r_save_pred, RZ, PT`**，把 `0/1` 原封不动还原回 `p_guard`！

### 逃生阀 3：保持观测语义的 ±3 指令局部窗口微移（`_observation_safe_window_pcs`）

万一目标 `requested_pc` 正好卡在寄存器尖峰上（连 1 个或 2 个免费 GPR 都挤不出来），AIKET 在报错前还会沿原 PC 尝试 `0, +1, -1, +2, -2, +3, -3`（默认 `window_shift = 3`，交错向外扩散）寻找相邻的安全落点（[aiket/standalone.py](../../aiket/standalone.py#L738-L788)）。

但微移**绝不是随便乱挪**，只要碰到下面 4 道红线立刻停止该方向的探索：
1. **绝不跨越任何分支目标或非 `fallthrough` 控制流**（保证进入和离开该点的执行次数绝对不变）；
2. **绝不跨越 `OBSERVATION_CUT_FAMILIES` 里的任何关键观测边界**（`BAR`, `BSYNC`, `BSSY`, `WARPSYNC`, `WARPGROUP`, `SYNCS`, `MEMBAR`, `FENCE`, `USETMAXREG`, `UTMALDG`/`UTMASTG`, `HGMMA`/`QGMMA`, `CALL`, `RET`, `BRA`, `BRX`, `EXIT` 等——保证微移绝不会把一次 TMA/WGMMA/屏障挪进或挪出计时区间！）；
3. **绝不撞上其他观测站点**（`other_site_pcs`）；
4. **绝不跨越改写本站 `payload` 寄存器的指令**（防止微移后读到不同步的 payload 值！）。

一旦触发微移，拼接报告 `site_reports` 会透明记录 `requested_pc`、`original_pc` 和 `window_shift_insns`，绝不暗箱操作。

---

## 12.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用真实 SM90 编码构造一段同时包含 **Producer `DEALLOC 24` 分支**与 **Consumer `TRY_ALLOC 232 + PLOP3 + @!P0 BRA` 重试循环**的 Hopper 内核，跑一遍 `register_budgets()`，亲眼验证路径敏感状态机如何精确算出每个 PC 的 `possible_caps`、`guaranteed_caps` 以及减去末尾 2 个保留寄存器后的真实可用 GPR 上限：

```python
from aiket.isa.emit import Control, encode_bra
from aiket.operands import decode_register_instruction
from aiket.roles import register_budgets

# 0x00: @P2 BRA 0x50       (Producer 分支去 0x50；Consumer 顺序走 0x10)
# 0x10: USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232
# 0x20: PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0
# 0x30: @!P0 BRA 0x10      (分配失败跳回 0x10 重试；成功则顺序落入 0x40)
# 0x40: EXIT               (Consumer 领到 232 配额后执行)
# 0x50: USETMAXREG.DEALLOC.CTAPOOL 24
# 0x60: EXIT               (Producer 退回后仅剩 24 配额)
bra_prod = encode_bra(2, False, 0x00, 0x50, Control())
bra_retry = encode_bra(0, True, 0x30, 0x10, Control())

rows = [
    decode_register_instruction(0x00, bra_prod, "@P2 BRA 0x50"),
    decode_register_instruction(0x10, 0, "USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232"),
    decode_register_instruction(0x20, 0, "PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0"),
    decode_register_instruction(0x30, bra_retry, "@!P0 BRA 0x10"),
    decode_register_instruction(0x40, 0, "EXIT"),
    decode_register_instruction(0x50, 0, "USETMAXREG.DEALLOC.CTAPOOL 24"),
    decode_register_instruction(0x60, 0, "EXIT"),
]

budgets = register_budgets(rows, entry_cap=168)
for r in rows:
    pc = r.pc
    gcap = budgets.guaranteed_caps[pc]
    usable = max(0, min(gcap - 2, 255))
    print(f"{pc:#04x} ({r.text:38s}) | possible={sorted(budgets.possible_caps[pc])} | guaranteed={gcap:3d} | usable=R0..R{usable - 1}")
```

预期输出：

```text
0x00 (@P2 BRA 0x50                          ) | possible=[168] | guaranteed=168 | usable=R0..R165
0x10 (USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232 ) | possible=[168] | guaranteed=168 | usable=R0..R165
0x20 (PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0) | possible=[168, 232] | guaranteed=168 | usable=R0..R165
0x30 (@!P0 BRA 0x10                         ) | possible=[168, 232] | guaranteed=168 | usable=R0..R165
0x40 (EXIT                                  ) | possible=[232] | guaranteed=232 | usable=R0..R229
0x50 (USETMAXREG.DEALLOC.CTAPOOL 24         ) | possible=[168] | guaranteed=168 | usable=R0..R165
0x60 (EXIT                                  ) | possible=[24] | guaranteed= 24 | usable=R0..R21
```

看 `0x20`、`0x40` 和 `0x60` 三行：
- 在 `0x20` 和 `0x30`（刚试完分配还没走出重试分支），`possible = [168, 232]`，保守取最小 `guaranteed = 168`（`R0..R165`）；
- 一旦跨过 `0x30: @!P0 BRA 0x10` 来到 `0x40`，`P0 == False` 的失败状态被精确过滤回 `0x10`，`possible` 收敛为 `[232]`，可用范围安全扩展到 **`R0..R229`**；
- 在 Producer 侧经过 `0x50: DEALLOC 24` 来到 `0x60`，可用范围自动收紧为 **`R0..R21`**，绝不越界！

---

## 小结与 Part 4 预告

至此，**Part 3（SASS 静态分析，第 `08`–`12` 章）**全部完结！我们已经建立起一整套完整的物理安全证明体系：从指令宽操作数解码、CFG 与 `BSSY`/`BSYNC` 可达收敛栈、带谓词的反向活性不动点、OPEX / Scoreboard / WGMMA / 无屏障异步冒险，一直到 Hopper 动态配额、`guaranteed_cap - 2` 与三大零 GPR 逃生阀。

现在对每一个通过分析校验的站点 `pc`，我们手里都已经握着完全合法的 `r_clk`、`p_guard`、`sb_slot`、`ur_base_pair` 和 `ur_cursor_pair`（而任何无法满足物理与配额约束的站点均已 fail-closed 报错，绝不静默冒险）。下一步就是真正动手铸造机器码并把它们安全焊进 `.cubin`！

下一部分 **Part 4（二进制拼接与重定位，[第 13](13-encoding-128bit-sass.zh.md)–[16](16-official-iket-backend.zh.md) 章）**将逐位拆解 128-bit SASS 编码、Standalone `INIT`/`RECORD`/`SYNC`/`EXIT`/`ring` 全套汇编探针、`BRA`/`CALL.REL`/`BRX` 重定位算例，以及官方 IKET 优化后端。下一章直接从 [13 手搓 128-bit SM90 / SM120 SASS 机器码：`aiket/isa/emit.py` 编码器全解](13-encoding-128bit-sass.zh.md) 开干！
