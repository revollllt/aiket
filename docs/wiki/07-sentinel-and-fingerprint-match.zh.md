# 07 双编译 `pmevent.mask` 哨兵与 `U <-> M` 上下文指纹匹配

> 本章涉及的旧版兼容接口已归档至 `archive/official-iket-compat`。当前用法见[入门指南](../../GETTING_STARTED.md)。

> 语言：**中文** | [English](07-sentinel-and-fingerprint-match.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解单编译 `-lineinfo` 推断何时到达边界，掌握最小双编译配方（`U.cubin` + `M.cubin`）与 `pmevent.mask` 哨兵的工作机制（包括它能恢复和不能恢复的 payload 边界），逐项手算 `match.py` 的四阶段确定性匹配公式，通过两轮 CPU 实验亲眼看到「寄存器重命名投票」「魔数错配静默丢 payload」以及「重复副本触发 `needs_review=True`」，并认识前端交给 Part 3 拼接器的标准 `sites.json` 契约。
>
> **对应源码**：[aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh)、[aiket/placement/match.py](../../aiket/placement/match.py)

---

## 7.1 零额外 GPU 开销的双编译哨兵：定位与能力边界

第 06 章的循环变量推断只识别常量步长 `for` 计数器。当你能够控制自研 CUDA / CUTLASS 内核的构建，并遇到以下场景时，双编译哨兵模式（`aiket trace --cubin U.cubin --marked M.cubin` 或独立命令 `aiket match U.cubin M.cubin -o sites.json`）就是高精度确定性的首选前端：

1. **可控构建的高精度确定性选点**：用 `pmevent.mask` 哨兵直接锚定源码意图点，比纯行号区间更抗多行重排，且对歧义副本提供 `needs_review` 强拦截；
2. **非循环变量的 GPR 载荷**：例如记录内核本身已经算好的任务号 `req_id`（或它的单层仿射偏移 `tile_idx + 1`），它不是 `for` 计数器，单靠 `-lineinfo` 无法识别；
3. **已有的 `iket-cuda` `M.cubin`**：手头已有老版 `iket-cuda` 编出的 `M.cubin`，想自动提取记录形状作为 standalone 前端的候选落点。

> **核心定位：Standalone 双编译模式下 `M.cubin` 绝不上 GPU 执行，GPU 运行时零额外开销**
> 很多读者看到「双编译」会担心 `M.cubin` 里的哨兵拖慢 GPU 或改变寄存器占用。实际上，在 Standalone 双编译路径（`aiket trace --cubin U.cubin --marked M.cubin` / `aiket match`）中，**`M.cubin` 仅在主机端离线参与 `U <-> M` 上下文指纹匹配并产出 `sites.json`，绝不会被加载到 GPU 执行**；真正被拼接探针并上卡运行的仍是干净的 `U.cubin`（注：仅在官方 IKET `U + M -> A` 对比基线时，才会由 `run-iket` 运行 `M.cubin`）。因此在同等探针布局与载荷下，Standalone 双编译只多了一次离线主机编译，**GPU 运行时开销与单编译（`--source`）或 `--range` 模式完全一致**。

同时也要立清一条极其重要的**载荷恢复边界**——双编译并不是魔法，它**只能在 `U.cubin` 里找回「`U` 本身就已经算过、存在某个 GPR 里（或相差一次 `MOV`/`VIADD`/`IADD3` 常量加减）的值」**：

| 情况 | 源码示例 | 能否通过 `U <-> M` 投票恢复？ | 原因 |
| :--- | :--- | :---: | :--- |
| **`U` 已有同值（或仿射）寄存器** | `req_id` 或 `tile_idx + 1`（`tile_idx` 本身参与地址/计算） | **可以** | `M` 中向哨兵传入该寄存器（或回溯一层 `IADD3` 找到基寄存器），邻域同结构指令在 `U` 中把对应 GPR 投出来 |
| **仅为哨兵现算的独有表达式** | `page_table[idx]`（`U` 根本没查过这个表）或 `req_id * 1024 + split_idx`（`U` 从未算过该组合值） | **不能！** | `"r"` 约束只在 **`M`** 中强迫算出该值（且表达式求值本身仍可能访存）；干净的 `U` 里压根不存在存放该结果的寄存器，邻域投票必然无解或误投 |

---

## 7.2 最小双编译配方与 `pmevent.mask` 哨兵原理

注意第 06 章的命名宏（`AIKET_START/END`）永远展开为 `do {} while (0)`，**不能**靠打开 `-DAIKET_ENABLE=1` 变成哨兵。要走双编译哨兵路径，源码必须使用带显式站点 ID（`1..63`）的 `AIKET_DECLARE_*` + `AIKET_RANGE_*`/`AIKET_MARK*`（见 [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L20-L59)）或 `iket-cuda` 兼容宏（[aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh#L45-L99)，其中 ID `63` 默认保留给 `IKET_RANGE_POP()` 的 LIFO 栈）：

```cpp
#include "aiket_markers.cuh"
AIKET_DECLARE_RANGE(1, 2, "qk_wgmma");  // 1 -> start, 2 -> end

__global__ void attn_kernel(/* ... */) {
    // ...
    AIKET_RANGE_START_PAYLOAD(1, tile_idx + 1);
    // ...
    AIKET_RANGE_END(2);
}
```

用**同一份源码、相同架构与优化参数**编译两份 cubin（务必都带 `-lineinfo`）：

```bash
nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=0 -I aiket/include -cubin attn.cu -o U.cubin
nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=1 -I aiket/include -cubin attn.cu -o M.cubin

# 独立生成候选 sites.json，或直接交给 aiket trace --cubin U.cubin --marked M.cubin
aiket match U.cubin M.cubin -o sites.json
```

打开 [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L22-L59)，看 `-DAIKET_ENABLE=1` 究竟在 `M.cubin` 里放了什么：

```cpp
// 1. 往 ELF 常量区嵌入元数据字符串（注意：IKET_DECLARE_START_END 还会为 id+1 写 "_END:end:"）：
//    格式由正则 AIKET_SITE:(\d+)(_END)?:([a-zA-Z_]+):([^\x00]{1,128})\x00 匹配
__device__ __constant__ __attribute__((used)) const char
    __aiket_site_meta_1[] = "AIKET_SITE:1:start:qk_wgmma";

// 2. 哨兵指令本身不碰任何显存/共享内存（用户 payload 表达式自身的求值除外）：
unsigned int _aiket_payload_val = (unsigned int)(payload_u32);
asm volatile(
    "{\n\t"
    ".reg .pred %%aiket_p;\n\t"
    "setp.eq.u32 %%aiket_p, %0, %1;\n\t"
    "@%%aiket_p pmevent.mask %2;\n\t"
    "}\n\t"
    : : "r"(_aiket_payload_val),
        "n"(0x5a1e7000u | (unsigned int)(id)),
        "n"(0x100u | (unsigned int)(id)));
```

编译成 SASS 后，这两条哨兵指令长这样：

```text
/*0040*/  ISETP.EQ.U32.AND P0, PT, R9, 0x5a1e7001, PT ;   ◄── "r" 约束迫使 M 把载荷放进 GPR R9
/*0050*/  @P0 PMTRIG 0x101 ;                              ◄── marker_id = 0x101 - 0x100 = 1
```

关于元数据提取（[aiket/placement/match.py](../../aiket/placement/match.py#L139)）的几个细节：
- `AIKET_SITE:<id>_END:<phase>:<name>\0` 会自动把站点 ID 映射为 `id + 1`；
- 同一个 ID 重复出现时后者覆盖前者；找不到对应元数据时，默认回退为 `('point', f'site_{marker_id}')`（ID `63` 默认回退 `('pop', 'iket_pop')`）。

### 两段有限窗口：如何回溯一层仿射偏移并剥离临时指令？

当用户传了 `tile_idx + 1` 时，编译器常在 `ISETP` 前插一条 `IADD3 R9, R7, 0x1, RZ`。`detect_markers_in_m()`（[aiket/placement/match.py](../../aiket/placement/match.py#L150)）用三段有限窗口处理它（不做完整基本块或全函数数据流分析）：

```text
  [前向最多 16 条：_trace_affine_payload]     [前向最多 15 条：配对 ISETP]    [后向最多 24 条：_reg_read_after]
  遇到 BRA/RET/EXIT/BSSY/BSYNC/JMP/CALL 停     仅当 PMTRIG 带谓词时才搜索     遇到无谓词覆写 R9 提前停
  只认单层 VIADD / IADD3(...,RZ) / MOV         检查谓词名 + 魔数 0x5a1e7000|id  若后面没再读 R9，才把 R9 定义
  ──► 拆出 (base=R7, addend=+1, def_idx)       ──► 得到 payload_reg_m = R9     加入 span_indices 从 m_clean 剥离
```

> **一个值得记住的源码细节**：`_reg_read_after()`（[aiket/placement/match.py](../../aiket/placement/match.py#L189)）当前通过 `reg_token in tok` 做子串检查（例如搜 `R9` 时如果后续操作数出现 `R90`，也会被保守判为「后续被读过」，从而保留原定义不剥离，不影响提取 `(base=R7, addend=+1)`）。

### Pass 2 兜底：Legacy `iket-cuda` 窗口的能力边界

只有当 Pass 1 **一个** `PMTRIG 0x101..0x13f` 轻量哨兵都没找到时，`detect_markers_in_m()` 才会进入 Pass 2（绝不混合两种模式，见 [aiket/placement/match.py](../../aiket/placement/match.py#L204)）：
- 扫描 `CS2R` 族且含 `SR_GLOBALTIMERLO` 的指令，向后最多 11 条内寻找 `STS [UR...]` 或 `STS [R...]` 与 `PMTRIG`（若前一条恰好是 IKET 帧的 `ELECT` 也一并纳入跨度）；
- 只有含 `+0x4]` 的 `STS` 源寄存器才会用于提取 payload；
- **边界**：它只识别记录窗口形状，不会还原原 `iket-cuda` 的事件名和配对相位，统一输出合成名 `iket_site_*` / `iket_evt_*` 与 `phase='point'`。若你要完整保留官方 IKET 协议与采集格式，应使用第 16 章的官方 `U + M -> A` 后端，而不是 standalone 的 `--marked` 前端。

---

## 7.3 四阶段确定性指纹匹配（含 `U@0x30` 完整手算）

在 `M` 里加了哨兵之后，编译器往往会把寄存器重新编号（`M` 的 `R7` 在 `U` 里变成 `R14`）、重命名标签、并做局部微调。`match_sites_between_cubins()`（[aiket/placement/match.py](../../aiket/placement/match.py#L404)）用四步穿过这些扰动：

### 阶段 1：操作数归一化（`_normalize_operands`）

把每条指令压成 `structural_sig = f'{opcode}|{_normalize_operands(operands)}'`（注意：**指令前缀谓词不进入签名**）：
- 去掉 `.reuse`；把 `R<n>→R`、`UR<n>→UR`、`P0..P6→P`、`B<n>→B`、带括号的 `(.L_x_N)→LBL`；
- **保留立即数与任意常量 bank 偏移**（`CONST_RE = c\[0x...\]\[0x...\]` 命中即在权重中额外 `+0.5`）。

### 阶段 2：剥离哨兵后的 `difflib` 粗对齐（`_build_coarse_anchor_map`）

从 `m_rows` 剥掉 `marker_indices` 得到 `m_clean`（注：若全部指令都被剥光导致 `m_clean=[]` 会抛 `IndexError`；尾部哨兵无后继清洁指令时会回退到 `m_clean` 末位）。

随后把 `m_clean` 和 `u_rows` 都投影成 `(opcode, 第一用户帧的 (basename, line_no))` 序列，跑 `difflib.SequenceMatcher(None, m_tokens, u_tokens, autojunk=False)`，取所有长度 `>= 2` 的公共匹配块端点做分段线性插值（若无匹配块则按长度比例估计），为每个站点得到大致预期位置 `expected_u`。

### 阶段 3：三项加权打分公式（手算 `U@0x30` 为何正好得 `1.00`）

对 `M` 锚点 `clean_after` 取出**最多 8 条**后向指令 `after_window` 和**最多 8 条**前向逆序指令 `before_window`，遍历 `U` 的每个候选 `u_idx` 计算：

```text
total(u_idx) = sass_score (上限 0.55) + line_score (上限 0.35) + prox_score (上限 0.10)
```

1. **`sass_score = 0.32 * after_sim + 0.23 * before_sim`**：
   - 窗口内每步权重 `w = (2.0 若属于 HIGH_SIGNAL_FAMILIES 否则 1.0) + (0.5 若命中 CONST_RE 否则 0.0)`，紧邻锚点的第 0 步再乘 `1.5×`；
   - 贪心在 `slack ∈ (0, 1, -1, 2, -2, 3)` 中找最佳匹配且**不复用已匹配的 `U` 行**，偏移惩罚 `1.0 - 0.12 * |slack|`；相似度三级：`structural_sig` 相同 `1.0`、仅 `opcode` 相同 `0.78`、仅 `family` 相同 `0.45`。
2. **`line_score = min(0.35, 0.20 * stack_after_sim + 0.12 * stack_before_sim + boundary_bonus)`**：
   - `_call_stack_similarity(a, b)`：完全相等 `1.0`；最外层帧 `a[-1] == b[-1]` 时按公共后缀得 `0.45 + 0.50 * (common / max(len(a), len(b)))`；首帧同文件时按行距得 `0.72 * exp(-dist / 4.0)`；
   - 当 `u_before` 首帧、`u_after` 首帧与 `marker_user_stack` 首帧同文件且满足 `u_before_line <= marker_line <= u_after_line` 时，`boundary_bonus = 0.08`。
3. **`prox_score = 0.10 * exp(-|u_idx - expected_u| / radius)`**（`radius = max(32.0, 0.05 * len(u_rows))`）：提供有限的全局位置偏好。

在下文 7.5 节实验的 `U@0x30`（下标 `3`）处手算一次：
- 前后窗口全部 `slack=0` 精确命中 → `sass_score = 0.32 * 1.0 + 0.23 * 1.0 = 0.55`；
- 前后用户栈完全相等且第 12 行 `<= 14 <=` 第 15 行 → `line_score = min(0.35, 0.20 + 0.12 + 0.08) = 0.35`；
- `expected_u = 3.0 == u_idx` → `prox_score = 0.10 * exp(0) = 0.10`；
- **总分 `= 0.55 + 0.35 + 0.10 = 1.00`**！

### 阶段 4：邻域寄存器槽位投票（`_infer_u_payload_register`）

找到 `best_u_idx` 后，扫描 `m_clean[anchor-40 : anchor+40]`（右开区间）中每一条含 `payload_base_reg_m` 的指令，在 `u_rows[u_anchor-50 : u_anchor+50]` 中寻找 opcode 与 GPR 数量相同、且综合得分最高的一条 `U` 指令：

```text
sim = (0.55 若 structural_sig 相等 否则 0.35) + 0.30 * stack_sim + 0.15 * exp(-|(u_idx - u_anchor) - rel| / 10.0)
```

只要 `best_sim >= 0.65`，就按 `weight = max(1, round(best_sim * 10))` 给 `best_u` 对应零基 GPR 槽位上的寄存器编号投票！例如下文实验里，`M` 的 `IMAD R8, R7, 0x40, R2` 中 `R7` 位于零基槽 `1`，命中 `U` 的 `IMAD R18, R14, 0x40, R4`（`sim = 1.0`），直接给 `R14` 投出 `10` 票。注意：只要有票就取最高票（**平票不会额外告警**）；0 票才返回 `None` 并触发 `needs_review`。

---

## 7.4 哪些风险会触发复核（以及哪些静默边界仍需人工核对）

`match_sites_between_cubins()`（[aiket/placement/match.py](../../aiket/placement/match.py#L404)）会在满足以下任一条件时把站点标为 `needs_review = True`：

| 触发条件 | 默认阈值 | 含义 |
| :--- | :---: | :--- |
| **`confidence < 0.72`** | `confidence_threshold = 0.72` | `U` 与 `M` 上下文差异过大 |
| **`margin < 0.05`** | `margin_threshold = 0.05` | 第一、二名候选得分过近（例如高度对称的展开副本，有限位置先验不足以拉开差距） |
| **已有 `payload_base_reg_m` 但投票无解** | `u_payload_reg is None` | `M` 提取出了载荷寄存器，但在 `U` 邻域内没投出对应 GPR |

**注意 Python API 与 CLI 的分工**：`match_sites_between_cubins()` 和独立命令 `aiket match` 只会生成并写出带 `needs_review` 标记和 `top_candidates`（前 3 候选）的 `sites.json`；真正执行「打印告警并在拼接前退出」门禁的是 **`aiket trace --marked`**（见 [aiket/__main__.py](../../aiket/__main__.py#L233)）。加上 `--dry-run` 时，还会同步对匹配出的配对区间运行第 05 章的 `audit_site_ranges()` 静态 SASS 指令核对并打印预览（见 [aiket/placement/match.py](../../aiket/placement/match.py#L576)）。人工或 Agent 核对/修正 `sites.json` 后，通过 `--sites sites.json` 直接使用，或加 `--allow-review` 放行。

> **务必知晓的一条静默边界（魔数错配丢 payload）**：
> `detect_markers_in_m()` 只要看到范围内的 `PMTRIG 0x101..0x13f` 就会接受该站点；**只有当 `PMTRIG` 带谓词且向前 15 条内匹配到对应魔数 `0x5a1e7000 | id` 的 `ISETP` 时，才会填出 `payload_base_reg_m`**。如果因为编译器改写或手工错误导致 `ISETP` 的魔数不匹配（例如把 `0x5a1e7001` 误写成 `0x5a1e7002`），`payload_base_reg_m` 会保持为 `None`，此时虽然站点能高分匹配上 PC、`needs_review` 仍为 `False`，但 **`payload_register` 会静默变成 `None`**！因此复核 `sites.json` 时，务必同时核对「预期站点数、相位以及每个应带载荷站点的 `payload_register` 是否非空」。

---

## 7.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。实验中 `R14`（`U`）与 `R7`（`M`）分别假定为入口已准备好的业务寄存器，且直接使用了带小写 `x` 的真实 Hopper 指令 `HGMMA.64x64x16.F32.BF16`（依赖 `aiket/isa/lineinfo.py` 的 `INSN_RE` 支持）。

三轮实测一次看清所有核心机制与边界：
- **Round 1**：正常匹配 + 仿射 `+1` 回溯 + `R7 → R14` 重命名投票（`confidence=1.0`）；
- **Round 2**：把 `U` 的 7 条指令整体复制一份接到 `+0x70` 处（模拟循环展开两份对称副本），亲眼触发 `confidence=1.0, margin=0.0196, needs_review=True`；
- **Round 3**：把 `M` 中的魔数 `0x5a1e7001` 故意改成 `0x5a1e7002`，亲眼复现「`needs_review=False` 但 `payload_register=None`」的静默边界！

```python
from aiket.match import match_sites_between_cubins

u_body = """
        //## File "/work/attn.cu", line 10
        /*0000*/ LDC.64 R4, c[0x0][0x160] ;
        //## File "/work/attn.cu", line 11
        /*0010*/ IMAD R18, R14, 0x40, R4 ;
        //## File "/work/attn.cu", line 12
        /*0020*/ LDG.E.64 R20, [R18.64] ;
        //## File "/work/attn.cu", line 15
        /*0030*/ HGMMA.64x64x16.F32.BF16 R32, desc[UR4], desc[UR6] ;
        //## File "/work/attn.cu", line 16
        /*0040*/ IADD3 R14, R14, 0x1, RZ ;
        //## File "/work/attn.cu", line 17
        /*0050*/ STG.E.64 [R18.64], R20 ;
        //## File "/work/attn.cu", line 18
        /*0060*/ EXIT ;
"""

u_listing = '.section .text.attn_kernel,"ax",@progbits\nattn_kernel:\n' + u_body

def make_m_listing(magic_hex: str = "0x5a1e7001") -> str:
    return f"""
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
        /*0040*/ ISETP.EQ.U32.AND P0, PT, R9, {magic_hex}, PT ;
        //## File "/work/aiket_markers.cuh", line 53 inlined at "/work/attn.cu", line 14
        /*0050*/ @P0 PMTRIG 0x101 ;
        //## File "/work/attn.cu", line 15
        /*0060*/ HGMMA.64x64x16.F32.BF16 R32, desc[UR4], desc[UR6] ;
        //## File "/work/attn.cu", line 16
        /*0070*/ IADD3 R7, R7, 0x1, RZ ;
        //## File "/work/attn.cu", line 17
        /*0080*/ STG.E.64 [R8.64], R10 ;
        //## File "/work/attn.cu", line 18
        /*0090*/ EXIT ;
"""

m_meta = b"\x00AIKET_SITE:1:start:qk_wgmma\x00"

# Round 1: 唯一匹配 + 仿射回溯 + R7 -> R14 投票
p1 = match_sites_between_cubins(u_listing, make_m_listing(), m_meta, "attn_kernel")
s1 = p1["sites"][0]
print("Round 1:", p1["matching_summary"])
print(f"  PC={s1['original_pc']:#06x} payload=R{s1['payload_register']}{s1['payload_addend']:+d} conf={s1['matching']['confidence']} margin={s1['matching']['margin']} review={s1['matching']['needs_review']}")

# Round 2: 复制 U 为对称两份 (+0x70)，触发 narrow margin 拦截
import re
u_copy2 = re.sub(r"/\*([0-9a-fA-F]+)\*/", lambda m: f"/*{int(m.group(1), 16) + 0x70:04x}*/", u_body)
p2 = match_sites_between_cubins(u_listing + u_copy2, make_m_listing(), m_meta, "attn_kernel")
s2 = p2["sites"][0]
cands = [(hex(c["original_pc"]), c["score"]) for c in s2["matching"]["top_candidates"][:2]]
print(f"Round 2 (duplicated U): review={s2['matching']['needs_review']} margin={s2['matching']['margin']} reason={s2['matching']['reason']!r} top2={cands}")

# Round 3: 错配魔数 0x5a1e7002，观察静默丢失 payload
p3 = match_sites_between_cubins(u_listing, make_m_listing("0x5a1e7002"), m_meta, "attn_kernel")
s3 = p3["sites"][0]
print(f"Round 3 (wrong magic) : PC={s3['original_pc']:#06x} payload={s3['payload_register']} conf={s3['matching']['confidence']} margin={s3['matching']['margin']} review={s3['matching']['needs_review']}")
```

预期输出：

```text
Round 1: {'total_sites': 1, 'auto_resolved': 1, 'needs_review': 0, 'u_instructions': 7, 'm_instructions': 10, 'm_clean_instructions': 7}
  PC=0x0030 payload=R14+1 conf=1.0 margin=0.2661 review=False
Round 2 (duplicated U): review=True margin=0.0196 reason='narrow margin (0.020 < 0.05)' top2=[('0x30', 1.0), ('0xa0', 0.9804)]
Round 3 (wrong magic) : PC=0x0030 payload=None conf=0.8648 margin=0.1517 review=False
```

---

## 7.6 统一中间契约 `sites.json`：所有前端与 Agent 精调的汇聚点

`sites.json` 是 AIKET 整个前端层的**统一中间契约**——无论来自第 05 章的 `--range`、第 06 章的零侵入宏 `--source`、本章的双编译 `--marked` / `aiket match`，还是人工 / Coding Agent 审阅 `nvdisasm` 后精调的站点计划，最终都收敛成同一份包含顶层 `kernel` 与 `sites` 列表的 `sites.json` 拼接输入（各前端仅附带各自的可选诊断字段如 `source_resolution` 或 `matching`；见 [aiket/placement/lines.py](../../aiket/placement/lines.py#L388)、[aiket/placement/match.py](../../aiket/placement/match.py#L404) 与 [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)）：

```json
{
  "site_id": 1,
  "original_pc": 48,
  "meaning": "qk_wgmma start",
  "name": "qk_wgmma",
  "phase": "start",
  "payload_register": 14,
  "payload_ur": null,
  "payload_addend": 1,
  "matching": { "confidence": 1.0, "margin": 0.2661, "needs_review": false }
}
```

这套契约清晰划定了确定性工具与 Agent 的分工：
- **常规内核一键确定性生成**：日常 CUDA / CUTLASS / Triton 内核直接用 `--source`、`--marked` 或 `--range` 生成 `sites.json`，无需手工读汇编；
- **极端大核按需精调**：只有当极端模板展开、激进跨行调度或多分支汇聚的第三方大核在 `--dry-run` 中触发 `reordered` / `loop_mismatch` / `needs_review` / 异步无等待告警，或采集后出现 `Unmatched > 0` / 低于硬件理论周期下界时，才由工程师或 Coding Agent 阅读 `nvdisasm` 精调 `sites.json`；
- **下游引擎完全统一**：修改后的 `sites.json`（需保留顶层精确 `kernel` 字段与每个站点的 `original_pc`/`meaning`）传入 `aiket trace --cubin U.cubin --sites sites.json --dry-run` 同样会执行 `audit_site_ranges()` 静态指令核对（见 [aiket/__main__.py](../../aiket/__main__.py#L244)），随后进入完全相同的 SASS 拼接、CUPTI 注入与采集解码引擎。

补充两点字段语义：第一，若某个站点没有绑定载荷寄存器，`payload_register` 和 `payload_ur` 均为 `null`（纯字面量则只填 `payload_addend`）；第二，交到后续 `standalone.py` 拼接时，如果 `original_pc` 寄存器完全饱和并触发了局部 ±3 指令窗口微移，拼接报告会分别记录用户请求的 `requested_pc` 和实际落点的 `original_pc`（见 [`RecordProbe.to_report()`](../../aiket/instrumentation/schedule.py#L34)）。

---

## 小结与 Part 3 预告

至此，**Part 2（前端定位，第 04–07 章）**全部完结！我们从 `.cubin` ELF64 容器出发，走通了 `-lineinfo` 行表、零侵入宏扫描与循环归纳变量推导、以及双编译哨兵与指纹匹配，最终全部收敛到同一份 `sites.json` 契约。

接下来进入 **Part 3（SASS 静态分析，[第 08](08-reading-sass-and-operands.zh.md)–[12](12-usetmaxreg-roles-and-predicate-borrow.zh.md) 章）**——彻底拆解 NVIDIA 128-bit SASS 指令解码、CFG 与 `BSSY`/`BSYNC`/`BREAK` 收敛栈、多轮活性分析不动点、OPEX 控制字与 Scoreboard / 异步 WGMMA 硬件冒险，以及 Hopper `USETMAXREG` 动态配额与全谓词借用。下一章先从 [08 读懂 SASS 指令与宽操作数语义：`operands.py` 如何精确提取读写集](08-reading-sass-and-operands.zh.md) 开始！
