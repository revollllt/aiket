# 16 官方 IKET 兼容后端：`restore_original_compute()` 如何把 `U` 的计算流装回 `M` 的躯壳

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：理解官方 IKET 兼容后端与 Standalone 后端的本质分工，掌握 `restore_original_compute()` 如何把未插桩生产内核 `U` 的原生计算流装回普通 IKET 产物 `M` 的 ELF 躯壳，精读占位地址复用（`UR` 缓存 vs `R` 簇地址搬运）、观测态 `ELECT` 13 周期守卫间隔、`store_retirement_frontier()` 延迟退休前沿，以及 `iket.Context` 元数据守恒验收。
>
> **对应源码**：[aiket/restore.py](../../aiket/restore.py)、[aiket/native.py](../../aiket/native.py)、[aiket/flow.py](../../aiket/flow.py)、[aiket/pipeline.py](../../aiket/pipeline.py)

---

## 16.1 两种后端的本质分工：自给自足 vs 借壳还原

学完第 13–15 章的 Standalone 后端后，你可能会问：既然 Standalone 已经能自己写探针、自己建环形缓冲、不需要任何外部 profiler 库，为什么 AIKET 仓库里还有一套 `aiket/restore.py` + `aiket/native.py` + `aiket/pipeline.py:optimize()`？

原因就在 **上游生态兼容性**：如果你的生产管线已经深度接入了官方 IKET（`iket-cuda`）收集器、自定义二进制事件表、以及下游解析平台，你希望**原封不动保留官方 IKET 的事件定义、collector、记录格式与解码输出**，只解决「在源码里插了 IKET 宏之后，`ptxas` 把主计算循环调度改坏、寄存器暴涨」这个编译扰动问题！

对比两种后端的核心思路：

| 维度 | Standalone 后端（`standalone.py`） | Official IKET 后端（`restore.py` + `pipeline.py:optimize`） |
| :--- | :--- | :--- |
| **输入** | 1 份未插桩 cubin **`U`** + 站点计划 | **成对** SM90 cubin：**未插桩 `U`** + **官方 IKET 标记 `M`** + `sites.json` |
| **探针来源** | 用 `emit.py` 从零编码自研 `STG.E` + `UR` 游标 | 从 `M` 中**原样克隆**官方 `SR_CLOCKLO`/`SR_GLOBALTIMER` + `LOP3.LUT` + `STS` + `PMTRIG` 占位模板 |
| **最终写入谁负责** | AIKET 自己的 `INIT`/`STG.E` 运行期直写 | 官方 IKET collector 加载 `A.cubin` 时，按 `PMTRIG` 锚点自动把占位 `STS` 打补丁成官方游标全局写！ |
| **ELF 躯壳来源** | 直接在 `U` 上追加参数并替换 `.text` | **借用 `M` 的 ELF 躯壳**（保留官方 IKET 元数据段），把 `.text` 替换成「`U` 的原生计算 + 克隆的占位探针」 |
| **寄存器退休策略** | 探针自包含（`UIADD3.64` 末尾立刻 `wait_mask`） | **延迟退休前沿**（`store_retirement_frontier`）：把 `wait_mask` 推迟到下游真正可能覆写 scratch 的原指令上，最大限度隐藏 `STS` 延迟！ |

---

## 16.2 严格 ABI 校验与「借壳还原」四步流程

打开 [aiket/restore.py](../../aiket/restore.py#L78-L168)，`restore_original_compute()` 的第一步不是急着拼指令，而是对 `U` 和 `M` 做严格的 ABI 匹配校验：
- 两者必须都是 **`arch == 90`**（官方 IKET 后端当前仅限定并校验 SM90 观测形态）；
- 内核符号名、`parameter_base`、`parameter_size`、`shared_size` 以及整个 `.nv.constant0.<kernel>` 常量段必须**逐字节完全一致**；
- `U` 中不能含未核准的间接跳转 `BRX` 或 `c[0x4]` 访问；
- `U` 中不能占用官方 IKET 辅助游标保留的 **`UR0`、`UR1`**（`{'UR0', 'UR1'} & used` 直接拒绝）。

随后把 `U` 的计算流和 `M` 的探针模板按 4 步组装进 `M` 的躯壳（见 [restore.py:929-995](../../aiket/restore.py#L929-L995)）：
1. **克隆并重映射每个站点的原生模板**：把 `M` 里 `[template_start..template_end]` 的 `CS2R` / `LOP3.LUT` / `STS` / `PMTRIG` 寄存器槽位重映射到 `U` 上经物理可用性分析挑出的全局未触碰 GPR（`unused_gprs`）、谓词和记分牌槽位；
2. **还原 `U` 的资源属性**：在 `M` 的 `.nv.info.<kernel>` 里保留 `M` 的 `0x0A` 参数段索引前缀、其余恢复为 `U` 的属性；在全局 `.nv.info` 里把本内核的全部资源项恢复为 `U` 的值（并将 `EIATTR_REGCOUNT 0x2F` 设为 `U.register_count + extra_registers`）；
3. **重定位 `U` 的分支并替换 `M` 的 `.text`**：用 `container.replace_text(..., pc_map, entry_map=entry_map)` 写入最终 `.text`；
4. **`metadata_snapshot()` 零破坏守恒验收**（[pipeline.py:94-156](../../aiket/pipeline.py#L94-L156)）：调用官方 `iket.Context` 分别解析改造前的 `M` 和改造后的 `A`，断言 `ranges`、`events`、以及每个内核的 `(event_id, payload_type)` 计数分布**完全一致**，再过一遍 `nvdisasm --print-line-info-inline` 才落盘 `A.cubin` + `A.json`！

---

## 16.3 官方占位地址的两种复用形态：`UR` 缓存 vs `R` 簇地址搬运

官方 IKET 模板在把时间戳写进共享内存占位地址 `STS [addr], Rts` 时，编译器可能生成两种地址寄存器库（`address_bank`）：

1. **`UR` 占位地址（主流）**：
   在 `M` 的首个模板里找到 `ULEA URx, URr, off, 0x18` 及其前置的 `S2UR URr, SR_CgaCtaId`。AIKET 在全内核未使用的 `UR2..UR61` 里挑 1 个空闲 `address_register`，在内核入口（`initialization`）只发 **2 条初始化指令**把占位地址算好缓存起来，所有后续站点直接复用这个 `UR`，把每个站点里的 `ULEA` 彻底省掉！
   - 注意 [restore.py:918-921](../../aiket/restore.py#L918-L921) 的实证硬件细节：`S2UR` 到 `ULEA` 之间必须保留 **8 周期 stall**（`Control(stall=8, yield_flag=False, write_barrier=0)`）加 `wait_mask=1`——单靠 scoreboard 等待在集群原生校验中曾失败过。
2. **`R`（GPR）簇地址配对搬运（如 `PUSH`/`POP` 配对，需 `native_effects=True`）**：
   当 `M` 用的是 `LEA Raddr, Rrank, 0x20, 0x18` + `STS [Raddr]` 形态时，AIKET 要求调用方在 `sites.json` 里提供 `address_source_pc`（配对的 `PUSH` 站点）以及 `SR_CgaCtaId` 的原始定义/消费见证（`address_rank_definition_pc` / `address_rank_consumer_pc`），并由 [aiket/native.py](../../aiket/native.py#L50-L93) 的 **`carried_address_lifetime()`** 严格证明：
   - 不存在绕过 `PUSH` 直接到达 `POP` 的路径；
   - `PUSH` 到 `POP` 之间**绝不跨越 `USETMAXREG` 配额变更**、绝不撞上其他站点、绝不被任何原指令读写 `Raddr`，且沿途每一条 PC 都满足 `Raddr < guaranteed_cap - 2`！

---

## 16.4 三大核心安全机制：13 周期选主间隔、延迟退休前沿与时钟策略

### 1. 观测态 `ELECT` 形式与 13 周期首守卫间隔（[aiket/native.py](../../aiket/native.py#L96-L141)）

- `native_election_form()` 只认 `M` 中实测观测到的无守卫 SM90 `PT` 输入形式 `ELECT Pd, URZ, PT`（屏蔽控制字与目的谓词位后恒等于 `0x380000000000000003f782f`），遇到其他未知编码直接拒绝；
- `preserve_guard_readiness()` 计算 `ELECT` 到探针内第一条使用 `@Pd` 的存储指令之间的累计 `stall` 周期 `elapsed`，如果不足 **`minimum_age = 13`**，就把差额补进 `ELECT` 自身的 `stall` 字段（且 `> 11` 时同步打开 `yield_flag=True`；若补完超过 15 则 fail-closed 报错）。这是面向该特定 SM90 原生形态的保守实证规则，无需在线跑校准内核。

### 2. 延迟退休前沿：`store_retirement_frontier()`（[aiket/flow.py](../../aiket/flow.py#L262-L320) & [restore.py:576-603](../../aiket/restore.py#L576-L603)）

相比 Standalone 每次都在探针末尾当场等 `STS`/`STG` 退休，官方 IKET 后端更进一步：**把 `STS` 的 `read_barrier = slot` 放飞出去，沿原内核 CFG 向下游推进，直到真正碰上「非等不可」的前沿（frontier）才插等待！**

`store_retirement_frontier()` 会从探针落点 `site_pc` 沿所有控制流路径向后搜索，一旦遇到以下 4 种事件之一就停步并把该 PC 纳入 `frontier`：
1. 原指令**改写**了本次存储正在读的任意寄存器（`held & row.writes`，防 WAR 冲突）；
2. 原指令**复用**了同一块记分牌槽位（`read_barrier == slot` 或 `write_barrier == slot`）；
3. 到达 **`EXIT`**；
4. 到达**下一个插桩站点**（纳入 `probe_frontier`，合并进下一个探针首指令的 `retire_before_probe`）。

同时，在所有候选 `(scratch, predicate, slot)` 组合里，`restore.py:588` 专门挑 **`gap`（前沿距离当前站点指令数）最大的组合**，让 `STS` 延迟最大限度地和原内核计算重叠！而落地等待时也严格区分谓词：
- 无谓词原指令：直接把 `1 << slot` OR 进该指令原有的 `Control.wait_mask`（**零额外指令**！）；
- 带谓词原指令（如 `@P1 FADD`）：**绝不把 `wait_mask` 塞进带谓词指令里**（因为 `P1 == False` 时可能不等待），而是通过 `prefix_waits` 在它前面插 1 条无条件 `NOP (wait_mask = 1 << slot)`！

### 3. 时钟策略与三类时钟域（[aiket/restore.py](../../aiket/restore.py#L22-L29) & [L317-L368](../../aiket/restore.py#L317-L368)）

`restore_original_compute()` 自动识别模板属于哪一种时钟域：
- **`sm`**：仅 `SR_CLOCKLO`（周期级低开销）；
- **`sync`**：`SR_CLOCKLO` + 64-bit `SR_GLOBALTIMER`（合并 `CS2R` 或拆分 `LO`/`HI`，通过 `STS.64 [...+0x8]` 写出）；
- **`global`**：直接读 `SR_GLOBALTIMERLO`。

并通过 `clock_policy` 实施策略把关：
- **`sm_first`（默认）**：允许 `sm` 站点，但**一旦存在 `sm` 站点就强制要求至少包含 1 个 `sync` 锚点**（确保离线能精确换算纳秒，否则直接报错！）；
- **`sm_uncalibrated`**：允许纯 `sm` 周期追踪而不要求 `sync` 锚点；
- **`global_only`**：只接受 `global` 模板，拒绝一切 `sm` / `sync` 模板。

---

## 16.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用真实 SM90 机器字实测官方 IKET 后端的两个标志性核心算法：
1. **`preserve_guard_readiness()`**：把一条 `stall=2` 的 `ELECT P2` 与间隔 4 周期后的 `@P2 STS` 喂进去，观察它如何自动把 `ELECT` 的 `stall` 补齐到满足 `minimum_guard_age_cycles = 13`（并同步拉高 `yield_flag=True`）；
2. **`store_retirement_frontier()`**：在一条分支汇合的微内核里，看它如何把 `STS` 的退休前沿精确推迟到下游真正覆写 `R10` 的 `0x30`（分支 A）与 `EXIT`（分支 B），而不是原地干等！

```python
from aiket.flow import control_flow, store_retirement_frontier
from aiket.isa import Control
from aiket.isa.emit import encode_bra, encode_cs2r_clock32, encode_stg_ur
from aiket.native import preserve_guard_readiness
from aiket.operands import decode_register_instruction

# 1. 测试 preserve_guard_readiness（observed SM90 PT-input ELECT 形式 + CS2R + @P2 STG）
observed_elect_pt = 0x380000000000000003f782f
p_dst = 2
words = [
    Control(stall=2, yield_flag=False).apply(observed_elect_pt | (p_dst << 81)),
    encode_cs2r_clock32(10, Control(stall=4, yield_flag=False)),
    encode_stg_ur(10, 4, 0, p_dst, 32, Control(stall=1, yield_flag=False, read_barrier=1)),
]
info = preserve_guard_readiness(words, election_index=0)
new_ctrl = Control.from_word(words[0])
print(
    f"guard_readiness: old_age={info['old_guard_age_cycles']} -> final_age={info['final_guard_age_cycles']} "
    f"| elect stall {info['election_stall_before']}->{info['election_stall_after']} (yield={new_ctrl.yield_flag})"
)

# 2. 测试 store_retirement_frontier（假设探针插在 0x00，占用 R10 + P2 + SB1）
bra = encode_bra(0, False, 0x10, 0x40, Control(stall=1, yield_flag=False))
rows = [
    decode_register_instruction(0x00, Control(stall=1, yield_flag=False).apply(0), "FADD R2, R2, R3"),
    decode_register_instruction(0x10, bra, "@P0 BRA 0x40"),
    decode_register_instruction(0x20, Control(stall=1, yield_flag=False).apply(0), "FMUL R4, R4, R5"),
    decode_register_instruction(0x30, Control(stall=1, yield_flag=False).apply(0), "IADD3 R10, R2, R4, RZ"),  # 覆写 R10！
    decode_register_instruction(0x40, Control(stall=1, yield_flag=False).apply(0), "EXIT"),                   # 分支 B 退出！
]
by_pc = {r.pc: r for r in rows}
succ = control_flow(rows)
frontier, probe_frontier = store_retirement_frontier(by_pc, succ, 0x00, held={"R10", "P2"}, slot=1, site_pcs={0x00})
print(f"retirement_frontier={[hex(p) for p in sorted(frontier)]} | probe_frontier={[hex(p) for p in sorted(probe_frontier)]}")
```

预期输出：

```text
guard_readiness: old_age=6 -> final_age=13 | elect stall 2->9 (yield=False)
retirement_frontier=['0x30', '0x40'] | probe_frontier=[]
```

看结果有多干净：
- `ELECT` 原本到 `@P2` 只有 `2 + 4 = 6` 周期，`preserve_guard_readiness()` 自动把 `ELECT` 的 `stall` 从 `2` 提到 `9`（`9 + 4 = 13`，因为 `9 <= 11` 仍保持 `yield=False` 无需切换 warp！）；
- `store_retirement_frontier()` 轻松跳过完全不碰 `R10`/`P2`/`SB1` 的 `0x00`、`0x10`、`0x20`，把 `SB1` 的等待精准推迟到分支 A 覆写 `R10` 的 `0x30` 以及分支 B 退出的 `0x40`！

---

## 小结与 Part 5 预告

至此，**Part 4（二进制拼接与重定位，第 `13`–`16` 章）**全部完结！我们不仅能把探针铸造成 128-bit SM90/SM120 机器码、编排成零原子热路径与环形缓冲、精准重定位 `BRA`/`BSSY`/`CALL.REL`/`BRX`，还彻底看懂了官方 IKET 后端「借壳还原」与延迟退休前沿的全部机理。

现在 `.cubin` 已经改好放在磁盘上了——**但真正跑 PyTorch / Triton / CUTLASS / CUDA Graph 时，AIKET 怎么在完全不改用户一行业务代码的前提下，把这份 `.cubin` 拦截替换进 GPU、自动把多出 1 个参数填进内核参数数组、还能跨 SM 精准校准时钟并生成 Perfetto `.pftrace` 呢？**

下一部分 **Part 5（运行期拦截、校准与可视化，第 17–20 章）** 将带你深入 C++ CUPTI 注入器、JIT / CUDA Graph / CuTe 适配、SM 时钟线性校准与紧凑二进制 `.pftrace` 渲染引擎！
