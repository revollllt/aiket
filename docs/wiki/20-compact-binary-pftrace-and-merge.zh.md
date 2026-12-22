# 20 紧凑二进制存储、零依赖 Protobuf `.pftrace` 渲染与多卡合并

> 语言：**中文** | [English](20-compact-binary-pftrace-and-merge.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 AIKET 为何以紧凑二进制 `trace.bin` + 轻量 `summary.json` 取代庞大的全量事件 JSON，精读 `StandaloneScan` 的 `mmap` 两遍扫描与 `ring` 环绕展开算法，掌握仅靠 Python 标准库 18 行代码手搓 Perfetto Protobuf `.pftrace` 编码器与交叉区间 LIFO 自动分道算法，以及 `aiket.load_trace()` / `aiket show` / `aiket merge` 的协作架构。
>
> **对应源码**：[aiket/analysis/decode.py](../../aiket/analysis/decode.py)、[aiket/views/pftrace.py](../../aiket/views/pftrace.py)、[aiket/views/show.py](../../aiket/views/show.py)

---

## 20.1 为什么告别上百 MB 的全量 JSON，转向 `trace.bin` + `summary.json` + `.pftrace`？

一次真实的大模型 FlashAttention / MoE 推理 kernel 可能启动数千个 warp、每个 warp 打出上百条事件——总数轻松突破数十万条。如果像早期工具那样把每一条事件都序列化成冗长的文本 JSON（每条约 150–200 字节），一次抓取就会在磁盘上膨胀出 **100+ MB** 的 JSON 文件，光 `json.load()` 就要卡上好几秒、吃掉几个 GB 内存！

AIKET 的紧凑二进制架构（[aiket/analysis/decode.py](../../aiket/analysis/decode.py) + [aiket/views/pftrace.py](../../aiket/views/pftrace.py)）彻底扭转了这个局面：
- **落盘即原样 `trace.bin`**：直接保存 GPU 拷回的紧凑 per-warp slab（普通事件仅 **8 字节**，内联 `SYNC` 占 **16 字节**；要求每 CTA 线程数为 `32` 的正整数倍，且 `stop` 模式需提前按每事件 1 槽、`SYNC` 2 槽预足 `--capacity`）。未压缩的 `trace.bin` 通过只读 `mmap(ACCESS_READ)` 映射（`.bin.gz` 则会整块解压到内存）；
- **终端与脚本默认只读 `summary.json`**：体积通常仅几 KB，保存各阶段 `min/p50/p95/max`、`top_slowest`、CTA 耗时分布和溢出统计；
- **按需展开事件或导出 `.pftrace`**：Python 脚本调用 `aiket.load_trace(dir, cta=(0,0,0))` 时仅对筛选后的 warp 构造详细列表；需要看时间线时，用 **`aiket export`** / **`aiket merge`** 直接从 `trace.bin` 流式吐出 Perfetto 原生二进制 `.pftrace`（支持 `.pftrace.gz` 压缩）。

---

## 20.2 `StandaloneScan`：两遍扫描、环形展开与双模式区间配对

打开 [aiket/timeline/scan.py](../../aiket/timeline/scan.py#L48)，`StandaloneScan` 的核心流程分为两遍：

### 第一遍：全设备校准扫描（`__init__`，`L118-L153`）
用预编译的 `HEADER = struct.Struct('<QIIQII')`（32 字节）解出**全设备所有 warp** 的 `(entry, clock, sm, exit_ns, exit_clock, head)`，把所有非零 `entry` / `exit_ns` 汇入 `anchors[sm]`；如果配置中存在 `sync` 站点，还会扫描所有有 `entry` 的 warp 记录以收集内联 16 字节 `SYNC` 锚点（因此其他 CTA 在同一 SM 上的锚点也会参与构建该 SM 的 `AnchorCalibrator`，从而影响选中 CTA 的时间戳校准）。

### 第二遍：按需过滤遍历选中 warp（`warps()`，`L191-L260`）
在第二遍里才按 `cta_filter`、`sm_filter`、`warp_filter` 过滤；指定 `cta_filter = (x, y, z)` 时按 `start = ((z * gy + y) * gx + x) * warps_per_cta` 精准切片，跳过其他 CTA 的记录区。对每个活跃 warp 执行三件事：
1. **`ring` 模式的环绕展开（`slot_spans()`，`L155-L164`）**：
   读取头部 `+0x1C` 里的 `head` 字节偏移，换算成 `head_slot = (head - 32) // 8`（`head_slot == 0` 也是合法位置）。关键判断是检查 **`Record[head_slot]` 的首字（tag）是否非零**：
   - 如果非零，说明游标至少写满了一整圈（恰好填满一圈也会计作 `wrapped = True`），最旧的存活记录在 `head_slot`，按两段 **`(range(head_slot, capacity), range(0, head_slot))`** 拼接遍历；
   - 如果为零，说明还没写满一圈（`wrapped = False`），只需扫 `range(0, head_slot)`。
   > 如 [第 14 章](14-standalone-probes-and-ring.zh.md) 所述：`ring` 环绕覆盖目前面向全 1-slot `RECORD` 追踪；若混用 2-slot `SYNC` 并发生半槽覆写，孤立的后半槽可能被误解码成普通 tag。
2. **内联 16-byte `SYNC` 记录布局与跳槽（`records()`，`L166-L189`）**：
   `SYNC` 占用连续两个 8 字节槽位 **`(tag, global_lo, sm_clock32, global_hi)`**。扫到 `word & 0x3F in sync_ids` 时，解出紧邻后半槽 `(clock, high)` 拼出 64-bit `global_ns`，并置 `skip_next = (slot != capacity - 1)`（当 `SYNC` 位于末槽 `capacity - 1` 时，后半槽落在末尾 1 槽护栏区，不吞 `Record[0]`）；
3. **双配对状态机（`L245-L257`）**：
   - **`start` / `end`**：按 `range_name` 维护 FIFO 队列 **`named[name]`（`deque`）**，支持多个不同名称的交叉重叠区间；
   - **`push` / `pop`**：维护全局 LIFO 栈 **`stack`**，支持同名或嵌套调用栈；
   - 任何孤立的 `end`/`pop` 或退出时仍留在队列/栈里的未闭合事件，全部如实计入 **`unmatched`**，绝不静默丢弃！

---

## 20.3 零第三方依赖的 Perfetto Protobuf 编码器（[aiket/views/pftrace.py](../../aiket/views/pftrace.py)）

很多开发者一想到生成 `.pftrace`（Perfetto 原生 Protobuf 格式）就头疼——要装 `protoc`、编 `.proto`、拉一堆 `protobuf` 依赖包，版本还老冲突。

AIKET 证明了其实根本不需要！翻开 [aiket/views/pftrace.py](../../aiket/views/pftrace.py#L21)，**仅仅 3 个函数（18 行纯 Python）**就实现了 Perfetto `Trace.packet (field 1)` 所需的全部 Protobuf wire encoding：

```python
def varint(value: int) -> bytes: ...                      # Base-128 无符号变长整数
def uint(field: int, value: int) -> bytes:                # wire_type = 0 (varint)
    return varint(field << 3) + varint(value)
def message(field: int, contents: bytes) -> bytes:        # wire_type = 2 (length-delimited)
    return varint(field << 3 | 2) + varint(len(contents)) + contents
```

对照 Perfetto `TracePacket` / `TrackEvent` schema，[pftrace.py:63](../../aiket/views/pftrace.py#L63) 的 `TrackWriter` 写入的精确字段编号如下：外层为 `Trace.packet(1)`，包内 `timestamp(8)`（写入 `ts + offset`，未发显式 `ClockSnapshot`）、`trusted_packet_sequence_id(10)`、`track_event(11)`、`interned_data(12)`、`sequence_flags(13)`、`track_descriptor(60)`。在此之上，两招同时压缩体积并保证轨道合法性：

1. **序列级 Interned String Table（`begin_rank()`）**：
   每个 rank 分配独立序列号，开场先发 `sequence_flags = 1`（`SEQ_INCREMENTAL_STATE_CLEARED`）加 `InternedData`，把 `'aiket'`、`payload`、`cycles`、`warp_lifetime` 以及全部阶段/站点名映射成极短的整型 `iid`；后续事件包使用 `sequence_flags = 2`（`SEQ_NEEDS_INCREMENTAL_STATE`）只引用 `iid`；且 `SLICE_END (2)` 省略名称与类别，零值 `payload` 省略注解；
2. **轨道层级与交叉区间 LIFO 自动分道算法（`warp()`，`L93-L140`）**：
   - 顶层 Process 轨：`SM <id>`（多卡合并时为 `Rank <r> SM <id>`）；
   - 二级 Thread 轨：`CTA (x,y,z) W<local>`；
   - **按需三级子泳道**：Perfetto 要求同一轨道上的 `SLICE_BEGIN (1)` / `SLICE_END (2)` 满足 LIFO 嵌套（真实异步流水线里 TMA 与 WGMMA 经常交叉重叠！）。`TrackWriter.warp()` 按 `(start, -end)` 排序 `warp_lifetime`、`ranges` 和瞬时 `marks`（`TYPE_INSTANT = 3`），维护 `lanes = [(tid, ends_stack), ...]`：先弹出 `ends[-1] <= start` 的已结束区间，只要存在泳道满足 `not ends or end <= ends[-1]`（允许 `end == ends[-1]`）就复用；**仅当所有现有泳道都发生真正交叉（`end > ends[-1]`）时**，才按需新建子泳道 `CTA (x,y,z) W<local> ranges <k>`！

---

## 20.4 Python API 与 CLI 全家桶的无缝协作

所有这些底层组件最终汇聚为四个极简用户接口：
- **`aiket.load_trace(trace_dir, cta=..., sm=..., warps=..., include_events=...)`**（[decode.py:177](../../aiket/analysis/decode.py#L177)）：从首个 capture 按需加载校准后明细，其中 `warps` 是 **CTA 内局部 warp 编号**；
- **`aiket show <trace_dir | file>`**（[show.py:218](../../aiket/views/show.py#L218)）：传入目录时优先读 `summary.json`，其次扫 `ranks/`，最后回退到 `trace.bin`（也支持显式传入原始 `.bin` / `.bin.gz` 配合元数据解码），输出终端分位数表、`Top K Slowest Instances` 与 2 的幂推荐 `--capacity`；
- **`aiket export <trace_dir> -o out.pftrace[.gz]`**（[__main__.py:91](../../aiket/__main__.py#L91)）：按需导出完整或按 `--cta` / `--sm` / `--warps` 过滤后的 Perfetto 时间线；
- **`aiket merge <dir0> <dir1> ... -o merged.pftrace [--summary FILE]`**（[pftrace.py:346](../../aiket/views/pftrace.py#L346) & [__main__.py:81](../../aiket/__main__.py#L81)）：汇总多卡目录，调用 `align_trace_clocks()` 输出单份联合时间线并在终端打印跨卡 `straggler_ratio` 报表（加 `--summary FILE` 才把合并 JSON 落盘）。

---

## 20.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 `struct.pack` 手工构造一块 **`ring` 模式且发生回绕**的 1-warp 二进制 `trace.bin`，并在里面塞入**两个互相交叉的异步阶段**（`tma: [1000, 1400]` 与 `mma: [1200, 1600]`，时间先后交叉！）。然后依次调用 `StandaloneScan`、`collect_trace()`、`format_trace_summary()` 和 `write_pftrace_from_buffer()`，亲眼验证：
1. `ring` 回绕被准确展开（`ring_wrapped_warps = 1`、`unmatched = 0`）；
2. `TrackWriter` 自动检测到 `tma` 与 `mma` 交叉，为该 warp 开辟出第 2 条子泳道（`tracks = 3`：1 个 Process `SM 5` + 1 个主 Thread 轨 + 1 个自动分道子轨）！

```python
import struct
import tempfile
from pathlib import Path

from aiket.decode import collect_trace
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan
from aiket.pftrace import write_pftrace_from_buffer
from aiket.show import format_trace_summary

# 1 warp, capacity=4, ring mode, 1.0 ns/cycle (1000 MHz -> 1 cycle = 1 ns)
# 故意把 head 放在 slot 2（即前 2 条最新记录绕回到 slot 0..1，最旧 2 条在 slot 2..3）
# 时间顺序: slot2=tma_start(1000), slot3=mma_start(1200), slot0=tma_end(1400), slot1=mma_end(1600)
def tag(clk: int, site_id: int) -> int:
    return ((clk << 6) & 0xFFFFFFFF) | site_id

buf = bytearray(HEADER.size + 4 * RECORD.size)
# Header: entry_ns=900, entry_clk=900, sm=5, exit_ns=1700, exit_clk=1700, ring_head=32+2*8=48
HEADER.pack_into(buf, 0, 900, 900, 5, 1700, 1700, 32 + 2 * 8)
slots = [
    (tag(1400, 2), 0),  # slot 0: tma end   @1400
    (tag(1600, 4), 0),  # slot 1: mma end   @1600
    (tag(1000, 1), 7),  # slot 2: tma start @1000 (head_slot -> 最旧!)
    (tag(1200, 3), 9),  # slot 3: mma start @1200
]
for i, (w, p) in enumerate(slots):
    RECORD.pack_into(buf, HEADER.size + i * RECORD.size, w, p)

report = {
    "kernel": "async_overlap_demo",
    "warp_header_bytes": 32,
    "warp_record_bytes": 8,
    "capacity_per_warp": 4,
    "warp_slab_bytes": 64,
    "overflow_mode": "ring",
    "sites": [
        {"site_id": 1, "name": "tma", "phase": "start", "payload_register": 4},
        {"site_id": 2, "name": "tma", "phase": "end"},
        {"site_id": 3, "name": "mma", "phase": "start", "payload_register": 5},
        {"site_id": 4, "name": "mma", "phase": "end"},
    ],
}

scan = StandaloneScan(bytes(buf), report, grid=(1, 1, 1), block=(32, 1, 1))
summary = collect_trace(scan)
with tempfile.TemporaryDirectory() as tmp:
    pf = Path(tmp) / "overlap.pftrace"
    counts = write_pftrace_from_buffer(bytes(buf), report, pf, grid=(1, 1, 1), block=(32, 1, 1))
    print(f"wrapped={summary['ring_wrapped_warps']} unmatched={summary['unmatched_events']} ranges={summary['total_ranges']} mhz={summary['effective_sm_clock_mhz']}")
    print(f"pftrace: bytes={pf.stat().st_size} tracks={counts['tracks']} track_events={counts['track_events']} packets={counts['packets']}")
print(format_trace_summary(summary, top_slowest=2))
```

预期输出：

```text
wrapped=1 unmatched=0 ranges=2 mhz=1000.0
pftrace: bytes=319 tracks=3 track_events=6 packets=10
AIKET Standalone Trace Summary
==============================================================================
Kernel         : async_overlap_demo
Active warps   : 1   Anchored SMs : 1   Effective SM clock : 1000.00 MHz
Events / Ranges: 4 / 2   Unmatched : 0   Overflow warps : 0
NOTE: ring buffer wrapped on 1 warp(s); showing latest 4 slots per warp.

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
mma                            1     400 ns     400 ns     400 ns     400 ns       400
tma                            1     400 ns     400 ns     400 ns     400 ns       400

Top 2 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
tma                        400 ns      400    5 0,0,0           0        7
mma                        400 ns      400    5 0,0,0           0        9

Payload summary: 2 unique values (min=7, max=9, total=2)
```

短短 **319 字节** 的 `.pftrace` 里，不仅把环绕的 4 个槽位丝毫不差地展开还原成了两条 400 ns 的重叠区间（`unmatched = 0`），`tracks = 3` 也精确印证了 `TrackWriter` 为交叉的 `mma` 自动开辟了独立子泳道！

---

## 小结与 Part 6 预告

至此，**Part 5（运行期拦截、校准与可视化，第 `17`–`20` 章）**全部完结！我们已经把 AIKET 从内核启动那一毫秒的 CUPTI 注入，一直讲到了最后打开 Perfetto 看到绚丽多卡波形图的全过程。

全书还剩最后一篇 **Part 6（架构扩展、实战读图与 Agent 闭环，第 `21`–`23` 章 + `99` 术语表）**：
- 第 21 章深入对比 SM90（Hopper）与 SM120（Blackwell）的实测指令集陷阱，并给出向新架构（如 SM100）扩展的完整验证清单；
- 第 22 章带着 6 张真实 H100 / RTX 6000D 生产算子截图（FlashAttention-3、FlashMLA、Triton KDA），手把手教你如何从波形图里揪出瓶颈；
- 第 23 章揭示 AIKET 最核心的「Code-as-Policy」Agent 调优闭环，说明什么时候该由 Agent 探索、什么时候该沉淀进确定性规则库。
