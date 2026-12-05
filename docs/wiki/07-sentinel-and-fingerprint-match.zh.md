# 07 双编译 `pmevent.mask` 哨兵与 `U <-> M` 上下文指纹匹配

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：理解单编译 `-lineinfo` 推断何时到达边界，看懂 AIKET 极其轻量的 `pmevent.mask` + 魔数比较哨兵如何「逼迫编译器把复杂 C++ 表达式具现化到寄存器而不碰任何显存」，深入拆解 `match.py` 的四阶段确定性匹配算法（操作数归一化 → `difflib` 粗对齐 → 三项加权上下文打分 → 邻域寄存器重命名投票），并掌握 `needs_review` 安全拦截机制。
>
> **对应源码**：[aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket/match.py](../../aiket/match.py)

---

## 7.1 单编译推断的边界：当 Payload 不再是简单循环计数器

第 06 章的循环变量自动推断对 `kv = 0..7` 这类经典循环计数器非常优雅，但真实生产内核里经常出现两种更棘手的情况：

1. **复杂业务表达式 Payload**：比如你想记录 `AIKET_RANGE_START_PAYLOAD(1, req_id * 1024 + split_idx)`，或者记录从共享内存表里查出来的动态页号 `page_table[idx]`。这个值不是 `for` 循环的自增变量，`-lineinfo` 里没有任何关于它在哪条指令、哪个寄存器的信息；
2. **存量 `iket-cuda` 编出的 `M.cubin`**：你手头已经有一份带 `iket-cuda` 标记的 `M.cubin` 和一份干净的 `U.cubin`，想自动把 `M` 里的全部观测点和载荷寄存器迁移回干净的 `U` 上，而不是人工一条条去对反汇编。

这时候就该请出 AIKET 的 **双编译哨兵 + 确定性指纹匹配**（`aiket trace --cubin U.cubin --marked M.cubin` 或独立命令 `aiket match`）。

打个比方：你有一张原始干净的精密电路板 `U`（用来真正装机上卡跑），但你想知道某个复杂中间电压信号究竟藏在哪个引脚上。于是你额外印了一张「测试参考板 `M`」，只在目标节点焊上一颗极轻的**无源发光指示灯（哨兵）**——测试板 `M` 绝不拿去真机跑性能，它只负责帮你拍一张 X 光片，告诉你「这个信号就在芯片左下角第 3 排电阻后面、且对应 `U` 上的哪一根线」，然后你回到干净的 `U` 上做零扰动拼接！

---

## 7.2 为什么 `pmevent.mask` 哨兵如此巧妙？

打开 [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L22-L59)，看看开启 `-DAIKET_ENABLE=1` 编译 `M.cubin` 时，一个带 payload 的站点究竟会往 PTX 里发射什么：

```cpp
// 1. 在 .nv.constant / ELF 中嵌入一行零运行时成本的元数据字符串：
//    "AIKET_SITE:1:start:qk_gemm\0"
#define AIKET_DECLARE_SITE(id, phase_str, name_str) \
    __device__ __constant__ __attribute__((used)) const char \
        AIKET_CAT_(__aiket_site_meta_, id)[] = "AIKET_SITE:" #id ":" phase_str ":" name_str

// 2. 在目标位置只发射 2 条绝不碰任何内存的 PTX 指令：
#define AIKET_MARK_PAYLOAD(id, payload_u32) do { \
    unsigned int _aiket_payload_val = (unsigned int)(payload_u32); \
    asm volatile( \
        "{\n\t" \
        ".reg .pred %%aiket_p;\n\t" \
        "setp.eq.u32 %%aiket_p, %0, %1;\n\t" \
        "@%%aiket_p pmevent.mask %2;\n\t" \
        "}\n\t" \
        : : "r"(_aiket_payload_val), \
            "n"(0x5a1e7000u | (unsigned int)(id)), \
            "n"(0x100u | (unsigned int)(id))); \
} while (0)
```

把这 2 条 PTX 编成 SASS 后，反汇编里长这样：

```text
/*02a0*/  ISETP.EQ.U32.AND P0, PT, R7, 0x5a1e7001, PT ;   ◄── 逼迫编译器把 payload 放进 R7！
/*02b0*/  @P0 PMTRIG 0x101 ;                              ◄── 唯一站点号 marker_id = 0x101 - 0x100 = 1
```

细品这 2 条指令的三个绝妙之处：
1. **逼迫具现化（Materialization）而不访存**：`setp.eq.u32` 用 `"r"` 约束吃进了 `_aiket_payload_val`，编译器就**绝不能把复杂表达式优化死**，必须老老实实把它算好放进某个真实 GPR（比如 `R7`）；同时整个过程**0 次 Global/Shared Memory 读写、0 字节共享内存、0 运行时库依赖**，对 `M.cubin` 代码形态的扰动比传统插桩小一个数量级！
2. **双魔数防误伤**：`0x5a1e7000 | id`（谐音 `SA1E7` / site）用来把 `ISETP` 与 `PMTRIG (0x100 | id)` 严格绑定在一起，不会和用户代码里正常的 `ISETP` 或性能计数事件搞混。
3. **元数据随二进制自描述**：`extract_aiket_site_metadata()`（[aiket/match.py](../../aiket/match.py#L157-L170)）直接用正则从 `M.cubin` 字节流里扫出 `AIKET_SITE:<id>[_END]:<phase>:<name>\0`，无需额外配置文件就知道每个 `marker_id` 的名字和起止相位！

### 仿射偏移回溯（`_trace_affine_payload`）

经常还有一种情况：用户在宏里写了 `AIKET_RANGE_START_PAYLOAD(1, tile_idx + 1)`。编译器为了喂给 `ISETP`，在紧邻前一条指令临时插了一句 `IADD3 R9, R7, 0x1, RZ`，而在干净的 `U.cubin` 里根本没有 `R9`，只有 `R7`！

`_trace_affine_payload()`（[aiket/match.py](../../aiket/match.py#L173-L213)）会从 `ISETP` 所在位置在当前基本块内最多往回看 16 条指令（遇到 `BRA`/`RET`/`EXIT`/`BSSY`/`BSYNC`/`CALL` 立刻停下）：
- 只要发现定义 `R9` 的是 `VIADD R9, R7, imm`、`IADD3 R9, R7, imm, RZ` 或 `MOV R9, R7`，立刻拆出 **`(payload_base_reg_m = R7, payload_addend = imm)`**；
- 再用 `_reg_read_after()` 确认 `R9` 在 `ISETP` 之后没被后续业务代码读过（说明 `IADD3 R9, R7, 1, RZ` 纯粹是为哨兵生成的临时指令），顺手把这条临时指令也归入 `span_indices` 剥离掉，避免它污染后面的指纹比对！

> 顺便一提，`detect_markers_in_m()` 如果在 Pass 1 没发现 `PMTRIG 0x101..0x13f`，还会自动进入 Pass 2（[aiket/match.py](../../aiket/match.py#L314-L391)），识别传统 `iket-cuda` 编出的 `CS2R.32 SR_GLOBALTIMERLO + STS [UR*] + PMTRIG` 窗口，直接兼容老版 `M.cubin`。

---

## 7.3 四阶段确定性指纹匹配：如何把 `M` 中的站点搬回 `U`？

即便 `M.cubin` 的扰动已经很小，它和 `U.cubin` 依然不是逐字节相同的——多出几条 `ISETP` / `PMTRIG` 后，编译器可能会：
- 把寄存器重新编号（`M` 里的 `R7` 在 `U` 里可能叫 `R14`）；
- 把基本块标签重命名（`.L_x_19` 变成 `.L_x_17`）；
- 在前后 ±2 条指令内做轻微的指令微调调度；
- 把整个代码段拉长，所有 PC 偏移整体错位。

`match_sites_between_cubins()`（[aiket/match.py](../../aiket/match.py#L551-L731)）用一套**完全确定、可量化置信度**的四阶段算法穿过所有这些扰动：

```text
  M.cubin 反汇编行 (m_rows)                    U.cubin 反汇编行 (u_rows)
        │                                             │
        ▼ 1. detect_markers_in_m()                    │
  剥离全部哨兵指令 ──► m_clean                         │
        │                                             │
        ▼ 2. _build_coarse_anchor_map()               │
  用 difflib.SequenceMatcher 对齐 (opcode, top_line)   │
  插值得到每个 M 站点在 U 中的大致预期索引 expected_u     │
        │                                             │
        ▼ 3. 对 U 的每个候选位置 u_idx 计算 3 项加权总分 ◄┘
  total = sass_score (0.55) + line_score (0.35) + prox_score (0.10)
        │
        ▼ 4. _infer_u_payload_register()
  在 best_u_idx 周围 ±40/±50 窗口内对同结构指令做寄存器槽位加权投票
  把 M 的 payload_base_reg_m 翻译成 U 的真实寄存器号！
```

下面逐段拆解最关键的三套公式：

### 阶段 1：操作数归一化（为什么寄存器号不能直接比？）

`_normalize_operands()`（[aiket/match.py](../../aiket/match.py#L108-L115)）把每条指令压成一个与寄存器具体编号无关的**结构签名 `structural_sig`**：

```text
原始 SASS（M 中）：LDG.E.64 R12, desc[UR6][R4.64.reuse]  ──►  LDG.E.64|R, desc[UR][R.64]
原始 SASS（U 中）：LDG.E.64 R28, desc[UR4][R8.64]        ──►  LDG.E.64|R, desc[UR][R.64]
```

去掉 `.reuse`、把所有 `R<n>→R`、`UR<n>→UR`、`P<n>→P`、`B<n>→B`、`.L_x_<n>→LBL`，但**刻意保留立即数和常量 bank 偏移 `c[0x0][0x160]`**！因为寄存器号会漂，但「加载第几个内核参数」和「指令操作码 + 寻址模式」高度稳定。

### 阶段 2 & 3：总分为 `1.00` 的三项上下文打分模型

对于 `M` 中每个剥离哨兵后的锚点 `clean_after`，AIKET 取出它紧邻的**后 8 条指令（`after_window`）**与**前 8 条指令（`before_window`）**，扫描 `U` 的所有位置 `u_idx` 打分（[aiket/match.py](../../aiket/match.py#L599-L630)）：

1. **`sass_score`（权重上限 `0.55`）**：`= 0.32 * after_sim + 0.23 * before_sim`
   - 为什么 `after` 权重（`0.32`）略高于 `before`（`0.23`）？因为探针插在 `original_pc` 之前，紧随其后的首条指令是锚点语义的核心；
   - 窗口内每条指令容忍局部重排松弛度 `slack ∈ (0, 1, -1, 2, -2, 3)`，每偏移 1 步扣 `12%`（`penalty = 1.0 - 0.12 * |slack|`）；
   - 指令相似度分三级：完整 `structural_sig` 相等 = `1.0`，仅 `opcode` 相等 = `0.78`，仅指令族 `family` 相等 = `0.45`；
   - **高信息量指令加权（`HIGH_SIGNAL_FAMILIES`）**：像 `HGMMA`、`UTMALDG`、`BAR`、`LDG`、`STG`、`MUFU`、`SHFL` 这类标志性骨架指令权重为 **`2.0`**（普通 ALU 指令为 `1.0`），带常量偏移 `c[0x0][...]` 再加 `0.5`，紧挨着锚点的第 0 条指令再乘 **`1.5×`**！
2. **`line_score`（权重上限 `0.35`）**：`= min(0.35, 0.20 * stack_after_sim + 0.12 * stack_before_sim + boundary_bonus)`
   - 对比 `user_stack`（已自动剔除 `iket.cuh` / `aiket_markers.cuh` 自身帧）：完全相等得 `1.0`，外层帧相同按公共后缀比例给分，同文件相近行按 `0.72 * exp(-dist / 4.0)` 指数衰减；
   - **跨行边界加分（`boundary_bonus = 0.08`）**：如果 `U` 在 `u_idx - 1` 的源码行 `<= marker_line <= u_idx` 的源码行，说明 `u_idx` 恰好卡在源码宏所处的两行边界上，额外奖 `0.08`！
3. **`prox_score`（权重上限 `0.10`）**：`= 0.10 * exp(-|u_idx - expected_u| / radius)`
   - 利用 `difflib.SequenceMatcher` 在全局单调对齐出的 `expected_u` 作为微弱的全局位置先验（`radius = max(32, 0.05 * len(u_rows))`）。即使循环体被展开成了完全相同的两份副本，这 `0.10` 的位置先验也能帮 AIKET 精准区分「第 1 份副本」还是「第 2 份副本」！

### 阶段 4：寄存器重命名投票（`_infer_u_payload_register`）

找到 `U` 的精确位置 `best_u_idx` 后，还要解决最后一个难题：在 `M` 里 payload 在 `R7`，但在 `U` 里它叫什么？

`_infer_u_payload_register()`（[aiket/match.py](../../aiket/match.py#L502-L548)）采用的是**局部上下文指令槽位投票法**：
- 扫描 `M` 锚点前后 ±40 条指令中所有读写过 `R7` 的指令（比如 `IMAD R10, R7, 0x40, R2` 里 `R7` 位于第 1 个 GPR 槽位）；
- 在 `U` 锚点前后 ±50 条指令里找到 opcode 相同、GPR 个数相同、综合结构/行号/相对距离相似度 `>= 0.65` 的对应指令（比如 `IMAD R22, R14, 0x40, R6`）；
- 读取对应槽位 `pos = 1` 的寄存器号 `14`，给 `votes[14]` 投上 `round(sim * 10)` 票！
- 所有邻近指令投完后，得票最高的寄存器（`R14`）胜出；如果 0 票，返回 `None` 并立刻把站点标记为 `needs_review = True`！

---

## 7.4 `needs_review` 安全门禁：宁可停下让人类核对，绝不静默测错

在 `match_sites_between_cubins()`（[aiket/match.py](../../aiket/match.py#L632-L664)）中，只要满足下面三条中的**任意一条**，该站点就会被标上 `needs_review = True`：

| 触发条件 | 默认阈值 | 代表什么风险 |
| :--- | :---: | :--- |
| **`confidence < 0.72`** | `confidence_threshold = 0.72` | `U` 与 `M` 在此处的指令流或行号差异过大，没有找到足够像的落点 |
| **`margin < 0.05`** | `margin_threshold = 0.05` | 第一名候选和第二名候选得分太接近（例如高度对称的展开副本），存在选错副本风险 |
| **Payload 寄存器未解析** | `payload_base_reg_m is not None and u_payload_reg is None` | `M` 里有载荷寄存器，但在 `U` 邻域内没投出对应的寄存器号 |

当你运行 `aiket trace --cubin U.cubin --marked M.cubin` 时，只要哪怕有 1 个站点 `needs_review = True`：
1. AIKET 会把完整候选计划（包含每个站点得分最高的 `top_candidates` 前 3 名 PC 与调用栈）写进 `sites.json`；
2. 在终端打印具体被拦截的站点与原因，并**在拼接前直接退出**；
3. 你检查或手工微调 `sites.json` 后，用 `--sites sites.json` 继续；或者在确认无误时显式加上 `--allow-review` 放行。

---

## 7.5 动手小实验（纯 CPU 即可运行）

运行下面这段纯 Python 脚本，亲手复现完整的「**复杂哨兵 + 仿射 `+1` 偏移回溯 + 寄存器重命名（`M` 的 `R7` → `U` 的 `R14`）+ `needs_review` 歧义拦截**」全流程：

```python
from aiket.match import match_sites_between_cubins

# 1. 干净的 U.cubin 反汇编：业务变量放在 R14（与 M 的 R7 不同！）
u_listing = """
        .section .text.attn_kernel,"ax",@progbits
attn_kernel:
        //## File "/work/attn.cu", line 10
        /*0000*/ LDC.64 R4, c[0x0][0x160] ;
        //## File "/work/attn.cu", line 11
        /*0010*/ IMAD R18, R14, 0x40, R4 ;
        //## File "/work/attn.cu", line 12
        /*0020*/ LDG.E.64 R20, [R18.64] ;
        //## File "/work/attn.cu", line 15
        /*0030*/ HMMA.16816.F32 R32, R20, R20, R32 ;
        //## File "/work/attn.cu", line 16
        /*0040*/ IADD3 R14, R14, 0x1, RZ ;
        //## File "/work/attn.cu", line 17
        /*0050*/ STG.E.64 [R18.64], R20 ;
        //## File "/work/attn.cu", line 18
        /*0060*/ EXIT ;
"""

# 2. 带哨兵的 M.cubin 反汇编：业务变量改名成了 R7，宏传的是 (tile + 1)，
#    编译器在第 14 行生成了 IADD3 R9, R7, 0x1, RZ + ISETP 0x5a1e7001 + @P0 PMTRIG 0x101
m_listing = """
        .section .text.attn_kernel,"ax",@progbits
attn_kernel:
        //## File "/work/attn.cu", line 10
        /*0000*/ LDC.64 R2, c[0x0][0x160] ;
        //## File "/work/attn.cu", line 11
        /*0010*/ IMAD R8, R7, 0x40, R2 ;
        //## File "/work/attn.cu", line 12
        /*0020*/ LDG.E.64 R10, [R8.64] ;
        //## File "/work/attn.cu", line 14
        /*0030*/ IADD3 R9, R7, 0x1, RZ ;
        //## File "/work/aiket_markers.cuh", line 52 inlined at "/work/attn.cu", line 14
        /*0040*/ ISETP.EQ.U32.AND P0, PT, R9, 0x5a1e7001, PT ;
        //## File "/work/aiket_markers.cuh", line 53 inlined at "/work/attn.cu", line 14
        /*0050*/ @P0 PMTRIG 0x101 ;
        //## File "/work/attn.cu", line 15
        /*0060*/ HMMA.16816.F32 R32, R10, R10, R32 ;
        //## File "/work/attn.cu", line 16
        /*0070*/ IADD3 R7, R7, 0x1, RZ ;
        //## File "/work/attn.cu", line 17
        /*0080*/ STG.E.64 [R8.64], R10 ;
        //## File "/work/attn.cu", line 18
        /*0090*/ EXIT ;
"""

# 嵌入在 M.cubin 里的元数据字符串
m_cubin_bytes = b"\x00AIKET_SITE:1:start:qk_wgmma\x00"

plan = match_sites_between_cubins(u_listing, m_listing, m_cubin_bytes, "attn_kernel")
s = plan["sites"][0]
print("Summary :", plan["matching_summary"])
print(f"Matched : name={s['name']} phase={s['phase']} U_PC={s['original_pc']:#06x} (from M_PC={s['matching']['marker_pc_m']:#06x})")
print(f"Payload : R{s['payload_register']} {s['payload_addend']:+d}  (translated from M's R7 + 1!)")
print(f"Quality : confidence={s['matching']['confidence']} margin={s['matching']['margin']} needs_review={s['matching']['needs_review']} ({s['matching']['reason']})")
```

预期输出：

```text
Summary : {'total_sites': 1, 'auto_resolved': 1, 'needs_review': 0, 'u_instructions': 7, 'm_instructions': 10, 'm_clean_instructions': 7}
Matched : name=qk_wgmma phase=start U_PC=0x0030 (from M_PC=0x0030)
Payload : R14 +1  (translated from M's R7 + 1!)
Quality : confidence=1.0 margin=0.2661 needs_review=False (deterministic unique match)
```

看最后四行结果，每一个细节都严丝合缝：
- `m_instructions = 10` 剥离掉 3 条哨兵相关指令（含为哨兵生成的临时 `IADD3 R9, R7, 0x1, RZ`！）后恰好剩下 `m_clean_instructions = 7`；
- 准确命中 `U` 中的 `0x0030`（`HMMA` 指令之前），`confidence = 1.0`，`margin = 0.2661`；
- 尽管 `M` 里传给哨兵的是 `R9 = R7 + 1`，而 `U` 里寄存器重命名成了 `R14`，AIKET 依然全自动还原出了 **`R14 +1`**！

---

## 7.6 自检思考题

1. 在上面的实验里，如果把 `M` 中的 `IADD3 R9, R7, 0x1, RZ` 后面的业务代码也读了一次 `R9`（例如 `0x0080` 改成 `STG.E.64 [R8.64], R9 ;`），`_reg_read_after()` 会返回什么？为什么此时不应该把 `0x0030` 从 `m_clean` 中剥离掉？
2. 为什么 `_normalize_operands()` 刻意不抹掉 `c[0x0][0x160]` 这样的常量 bank 偏移，却抹掉了 `R12` 和 `UR6`？
3. 在什么场景下会出现 `confidence >= 0.72`（看起来很像），但依然被 `margin < 0.05` 拦下？

---

## 小结与 Part 3 预告

至此，**Part 2（前端定位，第 04–07 章）**全部完结！无论你给 AIKET 的是纯行号、零侵入宏，还是双编译哨兵 `M.cubin`，前端现在都已经产出了同一份干净、可核验的站点计划 `sites.json`，精确指明了每一个观测点在 `U.cubin` 里的 `original_pc` 和 `payload` 寄存器。

但真正最硬核的挑战才刚刚开始：**往一条满载 168 或 240 个寄存器的生产内核机器码正中间塞进探针指令，怎样才能绝对不增加 1 个 GPR、绝不踩坏任何活变量、绝不撞上正在后台飞行的 `LDG`/`WGMMA` 硬件冒险？**

下一部分 **Part 3（SASS 静态分析，第 08–12 章）**将一步步带你从零读懂 NVIDIA SASS 机器汇编、构建控制流与收敛栈、手推多轮活性分析不动点，并拆解硬件记分牌与 `USETMAXREG` 动态配额。先从 [08 读懂 NVIDIA SASS：128-bit 指令字、操作数与宽寄存器解码](08-reading-sass-and-operands.zh.md) 开始！
