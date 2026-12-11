#!/usr/bin/env python3
"""Extract ~700K-token sequence-level dataset for 1-Layer EAGLE-3 on M5 Max (Zero Leakage!).

Dataset mix (~2,800 contiguous sequences, full causal context up to T=384):
  1. On-Policy Greedy Rollouts (~1,200 sequences, ~185K-210K assistant tokens):
       - ~120 Curated EN chat (explain / compare / guides / systems / science)
       - ~145 Curated ZH chat (Simplified Chinese science / nature / physics / OS / DB / tech / guides)
       - ~85  Curated Code (Python / C / C++ / JS / SQL / Bash)
       - ~75  Curated Reasoning & Math (EN + ZH step-by-step)
       - ~240 C4-grounded EN chat
       - ~260 Simplified-WikiZH-grounded ZH chat
       - ~90  CPython stdlib-grounded code chat
       - ~180 Two-turn follow-up dialogues across all categories
  2. Teacher-Forced Broad Corpus Sequences (1,650 contiguous 256-token chunks, ~422K tokens):
       - 650 C4 EN chunks (len=256)
       - 700 Simplified-Chinese WikiZH chunks (len=256)
       - 300 CPython stdlib chunks (len=256)

Stores flat contiguous H (fp16), X (int32), VALID (bool) + per-sequence boundaries (seq_starts, seq_lens).
Does NOT waste disk storing 30K logits: exact 30,720-vocab teacher distributions are computed
on-the-fly from H using frozen model.norm + lm_head[draft_vocab_ids].
"""

from __future__ import annotations

import gzip
import json
import random
import sys
import os
import sysconfig
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_minicpm5 import (
    EOS_IDS,
    FastMiniCPM5,
    MODEL_DIR,
    format_chat_prompt,
    format_two_turn_prefix,
)

CORPUS_DIR = Path(os.environ.get("PICO_CALIB_CORPUS_DIR", "work/calib_corpus"))
_WORK_DIR = Path(os.environ.get("PICO_EAGLE_WORK_DIR", "work/eagle"))
OUT_PATH = _WORK_DIR / "data" / "eagle_dataset.pt"

EXCLUDE_KEYWORDS = [
    "tcp congestion",
    "embedded linux",
    "symmetric and asymmetric",
    "encryption",
    "天空是蓝",
    "天空是藍",
    "日落",
    "关系型数据库",
    "非关系型数据库",
    "进程和线程",
    "多线程",
    "lru cache",
    "lru_cache",
    "doubly linked",
    "快速排序",
    "归并排序",
    "quicksort",
    "mergesort",
    "train leaves city",
    "进水管",
    "出水管",
    "transformer attention",
    "kv cach",
    "capital of france",
    "photosynthe",
    "光合作用",
    "神经网络",
    "神經網絡",
    "长城",
    "長城",
    "celsius",
    "fahrenheit",
    "palindrome",
    "zephyr",
    "orion",
    "cobalt",
    "ember",
    "quartz-8419",
    "def add(",
    "1, 2, 3, 4",
]

HELDOUT_PROMPTS = [
    ("en_chat_p3", "en_chat", "Explain in three clear paragraphs how a transformer attention mechanism works and why KV caching helps during autoregressive decoding."),
    ("en_tcp", "en_chat", "Explain how TCP congestion control works in simple terms."),
    ("en_linux", "en_chat", "Write a concise guide on how to optimize memory usage in embedded Linux systems."),
    ("en_crypto", "en_chat", "What are the main differences between symmetric and asymmetric encryption? Give practical examples."),
    ("zh_sky", "zh_chat", "请详细解释为什么天空是蓝色的，以及日落时为什么会变成橙红色。"),
    ("zh_db", "zh_chat", "请对比关系型数据库和非关系型数据库的优缺点，并说明各自适合什么业务场景。"),
    ("zh_os", "zh_chat", "请用通俗易懂的语言介绍一下操作系统中进程和线程的区别，以及多线程需要注意哪些问题。"),
    ("code_lru", "code", "Write a clean Python implementation of an LRU cache using a doubly linked list and a hash map, with get and put methods in O(1) time."),
    ("code_sort_zh", "code", "用Python写一个快速排序和归并排序的对比实现，并分析它们的时间和空间复杂度。"),
    ("math_train_en", "reasoning", "A train leaves City A at 8:00 AM traveling at 90 km/h. Another train leaves City B (450 km away) at 9:00 AM traveling toward City A at 110 km/h. At what time do they meet? Show your step-by-step reasoning."),
    ("math_pool_zh", "reasoning", "如果一个水池有一个进水管和一个出水管，单开进水管6小时注满，单开出水管9小时排空。现在两管同时打开，多久能注满水池？请分步说明。"),
]

TRAD_CHARS = set("爲臺臺灣歷國際體機電網絡軟件數據庫進程線程架構內存磁盤文檔這說們與為發經動會時國學點對實過還進樣麼開問題長書寫號從無義讓給種關條線類變邊處圖觀響設達應標運計構檢調優該壓縮載轉")
SIMP_CHARS = set("为台台湾历国际体机电网络软件数据库进程线程架构内存磁盘文档这说们与发经动会时国学点对实过还进样么开问题长书写号从无义让给种关条线类变边处图观响设达应标运计构检调优该压缩载转")


def is_excluded(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in EXCLUDE_KEYWORDS)


def is_simplified_zh(text: str) -> bool:
    sample = text[:800]
    sc = sum(1 for c in sample if c in SIMP_CHARS)
    tc = sum(1 for c in sample if c in TRAD_CHARS)
    return sc >= 4 and sc >= 5 * tc


def build_curated_en_prompts() -> list[str]:
    topics_explain = [
        "how DNS resolution works from typing a URL to receiving an IP address",
        "how garbage collection works in modern managed languages like Java and Go",
        "how HTTP/2 multiplexing improves web page loading compared to HTTP/1.1",
        "how virtual memory and page tables isolate application address spaces",
        "how B-trees keep disk reads efficient in storage engines",
        "how content delivery networks reduce latency for global users",
        "how lithium-ion batteries store and release electrical energy",
        "how GPS satellites determine a receiver's exact location on Earth",
        "how CPU branch prediction speeds up pipelined execution",
        "how bloom filters test set membership with tiny memory footprints",
        "how consistent hashing minimizes key movement when cluster nodes join or leave",
        "how WebSockets enable full-duplex communication over a single connection",
        "how write-ahead logging ensures crash recovery in storage systems",
        "how acoustic noise cancellation headphones cancel ambient sound",
        "how mRNA vaccines instruct cells to build immunity",
        "how fiber-optic cables transmit data using total internal reflection",
        "how Docker containers isolate workloads using namespaces and cgroups",
        "how Git tracks commits, branches, and content-addressed blobs",
        "how CRISPR gene editing targets and modifies specific DNA sequences",
        "how jet engines generate thrust through compression and combustion",
        "how electric induction cooktops heat pans without heating the glass surface",
        "how OLED displays achieve deeper contrast than backlit LCD screens",
        "how RAID 0, RAID 1, and RAID 5 trade off performance, capacity, and redundancy",
        "how Raft consensus elects a leader and replicates logs safely",
        "how reverse proxies handle load balancing and health checks",
        "how SIMD vector instructions accelerate numerical loops on modern CPUs",
        "how memory-mapped files speed up large sequential and random file I/O",
        "how zero-copy networking reduces CPU overhead in high-throughput servers",
        "how solid-state drives manage wear leveling and garbage collection",
        "how compilers optimize code using dead-code elimination and loop unrolling",
        "how OAuth 2.0 delegates API authorization without sharing user passwords",
        "how neural audio codecs compress speech at very low bitrates",
        "how phase-change materials regulate temperature in thermal storage",
        "how tidal power plants convert ocean motion into electricity",
        "how sonar and lidar measure distance using wave reflections",
        "how magnetic levitation trains eliminate wheel-rail friction",
        "how LSM-trees optimize write-heavy key-value storage using memtables and SSTables",
        "how MVCC allows concurrent readers and writers without blocking each other",
        "how CPU L1, L2, and L3 caches maintain coherence across multiple cores",
        "how epoll and kqueue scale to hundreds of thousands of idle network sockets",
        "how dynamic linkers resolve shared library symbols via PLT and GOT",
        "how copy-on-write forks let processes share memory pages safely",
        "how Reed-Solomon error correction recovers lost bytes on storage media",
        "how heat pumps move thermal energy more efficiently than resistive heaters",
        "how rainbows form through refraction, internal reflection, and dispersion in water droplets",
        "how Earth's magnetosphere and solar wind create polar auroras",
        "how JPEG compression uses discrete cosine transforms and quantization",
        "how WebAssembly executes portable bytecode safely inside a sandbox",
    ]
    topics_compare = [
        ("REST APIs", "GraphQL APIs"),
        ("polling", "server-sent events"),
        ("monolithic architecture", "microservices architecture"),
        ("horizontal scaling", "vertical scaling"),
        ("compiled languages", "interpreted languages"),
        ("stack memory", "heap memory"),
        ("breadth-first search", "depth-first search"),
        ("dynamic programming", "greedy algorithms"),
        ("unit testing", "integration testing"),
        ("continuous integration", "continuous deployment"),
        ("synchronous I/O", "asynchronous event-driven I/O"),
        ("column-oriented storage", "row-oriented storage"),
        ("blue-green deployment", "canary deployment"),
        ("UDP", "QUIC"),
        ("static typing", "dynamic typing"),
        ("eager evaluation", "lazy evaluation"),
        ("optimistic concurrency control", "pessimistic locking"),
        ("lossless audio compression", "lossy audio compression"),
        ("AC power", "DC power"),
        ("fission reactors", "fusion reactors"),
        ("B-tree indexes", "hash indexes"),
        ("mutex locks", "read-write locks"),
        ("write-through caching", "write-back caching"),
        ("event sourcing", "traditional CRUD state updates"),
        ("gRPC", "JSON over HTTP"),
        ("message queues", "event streaming logs like Kafka"),
        ("virtual machines", "containers"),
        ("forward proxies", "reverse proxies"),
        ("depth-first crawling", "breadth-first crawling"),
        ("static linking", "dynamic linking"),
    ]
    topics_guides = [
        "designing resilient retry logic with exponential backoff and jitter",
        "profiling and reducing tail latency in a web backend service",
        "writing maintainable API documentation for external developers",
        "structuring a clean logging and observability strategy for distributed services",
        "preparing a database schema migration with zero downtime",
        "debugging memory leaks in long-running server applications",
        "choosing the right index strategy for high-write analytical tables",
        "conducting an effective and constructive code review",
        "setting up rate limiting using a token bucket algorithm",
        "improving startup time for command-line tools",
        "designing a fault-tolerant message queue consumer",
        "organizing a Python package with clean module boundaries and tests",
        "optimizing Docker image size and build cache hit rates",
        "diagnosing high CPU usage in a production service",
        "planning a reliable backup and disaster recovery drill",
        "designing accessible and responsive web forms",
        "managing configuration safely across development, staging, and production",
        "building a clean command-line interface with helpful error messages",
        "benchmarking storage I/O accurately without page-cache distortion",
        "preventing N+1 query bottlenecks in web applications",
        "tuning Linux kernel socket buffers for high-bandwidth network services",
        "reducing cold-start latency in serverless functions",
        "implementing idempotent webhook handlers for payment systems",
        "designing graceful shutdown and connection draining for HTTP servers",
        "migrating a legacy monolith incrementally using the strangler fig pattern",
        "securing software supply chains with SBOMs and reproducible builds",
        "optimizing PostgreSQL query plans using EXPLAIN ANALYZE",
        "reducing allocator fragmentation in long-running C++ services",
    ]
    prompts = []
    styles = [
        "Explain in three clear paragraphs {}.",
        "Explain {} in simple, intuitive terms with a concrete example.",
        "Provide a structured overview of {} using short bullet points.",
        "Walk through the key mechanics of {} and why it matters in practice.",
    ]
    for i, t in enumerate(topics_explain):
        prompts.append(styles[i % len(styles)].format(t))
    for i, (a, b) in enumerate(topics_compare):
        if i % 2 == 0:
            prompts.append(
                f"Compare {a} and {b}. Highlight their main trade-offs and give practical examples of when to choose each."
            )
        else:
            prompts.append(
                f"What are the key differences between {a} and {b}? Summarize the pros, cons, and best use cases."
            )
    for i, g in enumerate(topics_guides):
        if i % 2 == 0:
            prompts.append(f"Write a concise, practical guide on {g}.")
        else:
            prompts.append(f"List five best practices for {g}, explaining briefly why each one helps.")
    return [p for p in prompts if not is_excluded(p)]


def build_curated_zh_prompts() -> list[str]:
    topics_explain = [
        # Computing / Systems / Storage / Networking
        "DNS域名解析从输入网址到获得IP地址的完整过程",
        "现代浏览器是如何将HTML、CSS和JavaScript渲染成网页的",
        "操作系统的虚拟内存和页表是如何工作的",
        "CDN内容分发网络如何降低用户访问延迟",
        "Git的提交对象、分支和合并底层原理是什么",
        "Docker容器是如何借助Namespace和Cgroups实现资源隔离的",
        "固态硬盘SSD的磨损均衡和垃圾回收机制是如何运作的",
        "编译器中的词法分析、语法分析和代码优化分别做什么",
        "一致性哈希算法在分布式缓存扩容时有什么优势",
        "布隆过滤器为什么能用极小内存判断元素是否可能存在",
        "消息队列在分布式系统中如何实现削峰填谷和异步解耦",
        "预写日志WAL如何保证存储引擎在断电后不丢失数据",
        "HTTP/2的多路复用和头部压缩如何提升网页加载速度",
        "WebSocket协议相比传统轮询有什么特点和适用场景",
        "CPU分支预测和流水线技术如何提升指令执行效率",
        "零拷贝技术为什么能显著降低文件传输时的CPU开销",
        "反向代理和负载均衡器在大型网站架构中承担哪些职责",
        "蓝绿部署和金丝雀发布各自的工作流程和风险控制方式",
        "列式存储和行式存储在数据分析场景下的性能差异原因",
        "Raft分布式一致性算法是如何选举领导者并复制日志的",
        "数据库索引中B+树相比普通二叉树为什么更适合磁盘IO",
        "OAuth 2.0授权码模式的基本流程及其设计目的",
        "垃圾回收机制中的标记清除和分代回收分别是如何工作的",
        "LSM树存储引擎是如何通过内存表和SSTable优化高频写入的",
        "数据库中的MVCC多版本并发控制是如何让读写互不阻塞的",
        "操作系统中的epoll多路复用相比select和poll为什么能支撑高并发",
        "CPU多级缓存L1、L2、L3是如何协同工作并保持缓存一致性的",
        "操作系统的用户态和内核态切换为什么会产生性能开销",
        "操作系统中死锁产生的四个必要条件以及常见的预防和解除方法",
        "写时复制Copy-on-Write在进程创建和文件系统快照中的作用",
        "分布式缓存中缓存穿透、缓存击穿和缓存雪崩分别是什么以及如何应对",
        "Redis的RDB快照和AOF追加日志两种持久化机制各自的工作原理",
        "搜索引擎的倒排索引是如何支持毫秒级全文检索的",
        "事务的ACID特性分别代表什么，数据库底层如何实现隔离级别",
        "分库分表在海量数据场景下的拆分策略与跨分片查询挑战",
        "协程相比传统系统调度单位为什么能实现更轻量的并发",
        "Linux中的信号、管道和共享内存等常见通信机制的工作方式",
        "操作系统的缺页中断和页面置换算法是如何管理物理内存的",
        # Physics / Optics / Atmospheric / Nature / Everyday Science (rich ZH science prose!)
        "为什么飞机机翼能够产生升力，以及流体力学中的关键因素",
        "锂离子电池充放电的基本原理以及为什么冬天续航会下降",
        "GPS卫星定位系统是如何通过时间差计算出精确位置的",
        "光纤通信如何利用全反射原理实现高速远距离传输",
        "主动降噪耳机是如何抵消外界环境噪音的",
        "微波炉加热食物的物理原理是什么，为什么金属不能放进去",
        "声音在空气、水和固体中传播速度不同的物理原因",
        "疫苗是如何训练人体免疫系统记住病原体的",
        "潮汐现象是如何由月球和太阳引力共同引起的",
        "地震波分为纵波和横波，预警系统如何利用它们的时间差争取逃生时间",
        "为什么高山上的水不到100摄氏度就会沸腾",
        "为什么夏季空调除湿模式有时比制冷模式更让人感觉舒适",
        "量子点显示和OLED显示在发光原理与画质表现上有什么区别",
        "雨后彩虹是如何通过阳光在水滴中的折射、反射和色散形成的",
        "高纬度地区夜空中的极光是如何由太阳风和地球磁场共同产生的",
        "沙漠或柏油路上出现海市蜃楼的光学折射原理解析",
        "为什么云朵通常是白色的，而暴雨来临前的乌云看起来却是灰黑色的",
        "温室效应的物理机制是什么，二氧化碳等气体如何截留红外辐射",
        "闪电和雷声是如何产生的，为什么我们总是先看到闪电后听到雷声",
        "多普勒效应如何解释救护车驶近和远离时警笛音调的变化",
        "地球自转产生的科里奥利力如何影响台风旋转方向和洋流分布",
        "四季更替为什么主要是由地轴倾角而不是日地距离变化决定的",
        "为什么冰块能够浮在水面上，水的反常膨胀对水生生物有何意义",
        "保温杯的真空夹层和镀银内壁如何同时减少传导、对流和辐射散热",
        "臭氧层在平流层中是如何吸收紫外线并保护地球生态系统的",
        "超导现象的零电阻和完全抗磁性原理及其在磁悬浮中的应用",
        "激光相比普通光源为什么具有极高的方向性、单色性和相干性",
        "核磁共振成像MRI不使用电离辐射是如何清晰拍出人体软组织的",
        "水的表面张力和毛细现象是如何帮助植物把水分输送到高处的",
        "热泵空调为什么能够搬运比自身消耗电能更多的热量",
        "半导体PN结的单向导电原理以及发光二极管LED是如何发光的",
        "为什么高山雪线和赤道气候带会随着海拔与纬度发生明显变化",
    ]
    topics_compare = [
        ("单体架构", "微服务架构"),
        ("REST接口", "GraphQL接口"),
        ("同步阻塞IO", "异步非阻塞IO"),
        ("静态类型语言", "动态类型语言"),
        ("水平扩展", "垂直扩展"),
        ("深度优先搜索", "广度优先搜索"),
        ("动态规划", "贪心算法"),
        ("乐观锁", "悲观锁"),
        ("有损音频压缩", "无损音频压缩"),
        ("单元测试", "集成测试"),
        ("堆内存", "栈内存"),
        ("TCP协议", "UDP协议"),
        ("机械硬盘HDD", "固态硬盘SSD"),
        ("交流电", "直流电"),
        ("面向对象编程", "函数式编程"),
        ("本地缓存", "分布式缓存"),
        ("持续集成CI", "持续部署CD"),
        ("编译型语言", "解释型语言"),
        ("轮询机制", "事件驱动回调机制"),
        ("冷备份", "热备份"),
        ("B+树索引", "哈希索引"),
        ("互斥锁", "读写锁"),
        ("虚拟机", "容器技术"),
        ("正向代理", "反向代理"),
        ("消息队列", "流式日志平台Kafka"),
        ("写穿透缓存", "写回缓存"),
        ("gRPC协议", "HTTP JSON接口"),
        ("长连接", "短连接"),
        ("强一致性", "最终一致性"),
        ("内存数据库", "磁盘数据库"),
        ("静态链接", "动态链接"),
        ("时序数据库", "图数据库"),
    ]
    topics_guides = [
        "设计一个高可用的接口限流与熔断策略",
        "排查线上服务端内存泄漏问题的标准步骤",
        "编写清晰、易维护的REST API接口规范",
        "优化大型Web应用的首屏加载速度",
        "做好数据库表结构在线平滑迁移的注意事项",
        "搭建完善的日志采集、监控告警与链路追踪体系",
        "进行高质量代码评审时应重点检查哪些方面",
        "减少Docker镜像体积并加速构建的实用技巧",
        "提高团队技术文档可读性与维护性的最佳实践",
        "设计一个可靠的定时任务调度系统需要考虑哪些边界情况",
        "在资源受限的边缘设备上优化程序启动时间与内存占用",
        "制定有效的生产环境数据备份与容灾演练计划",
        "避免Web应用中常见N+1查询性能陷阱的方法",
        "编写健壮的命令行工具参数解析和错误提示",
        "评估和选择合适缓存淘汰策略的实用建议",
        "排查服务端CPU使用率突然飙升的常用定位手段",
        "使用EXPLAIN分析并优化慢SQL查询的实战方法",
        "设计支持幂等性和防重复提交的支付回调接口",
        "实现服务优雅停机与连接平滑排空的关键步骤",
        "构建低延迟、高吞吐的异步任务处理队列",
        "在Linux服务器上定位磁盘IO瓶颈和网络丢包的常用工具",
        "规划高并发秒杀系统的分层削峰与库存扣减方案",
        "编写可测试、低耦合的Python模块化工程架构",
        "优化C++服务端程序的缓存命中率与内存对齐",
    ]
    prompts = []
    styles = [
        "请用通俗易懂的语言详细解释{}。",
        "请分三段清晰地介绍{}，并举一个贴近实际的例子。",
        "请用要点列表的形式说明{}的核心机制和实际意义。",
        "请详细科普一下{}，语言清晰自然，层次分明。",
    ]
    for i, t in enumerate(topics_explain):
        prompts.append(styles[i % len(styles)].format(t))
    for i, (a, b) in enumerate(topics_compare):
        if i % 2 == 0:
            prompts.append(f"请对比{a}和{b}的优缺点，并说明各自适合什么业务场景。")
        else:
            prompts.append(f"{a}与{b}的主要区别是什么？请结合实际案例说明如何选择。")
    for i, g in enumerate(topics_guides):
        prompts.append(f"请写一份简明实用的指南，介绍如何{g}。")
    return [p for p in prompts if not is_excluded(p)]


def build_curated_code_prompts() -> list[str]:
    prompts = [
        # EN Code
        "Write a clean Python implementation of a Trie (prefix tree) supporting insert, search, and starts_with methods, with time complexity analysis.",
        "Write a Python class implementing a Disjoint Set Union (Union-Find) with path compression and union by rank.",
        "Implement Dijkstra's shortest path algorithm in Python using heapq for a weighted directed graph, and explain its complexity.",
        "Write a clean Python implementation of a fixed-capacity ring buffer (circular queue) with enqueue, dequeue, peek, and is_full methods.",
        "Implement a token bucket rate limiter in Python using time.monotonic() with configurable rate and burst capacity.",
        "Write a Python function to perform binary search (bisect_left and bisect_right) on a sorted list without using the bisect module.",
        "Write a Python implementation of a min-heap priority queue from scratch supporting push, pop, and peek in O(log n) time.",
        "Implement a simple expression evaluator in Python that parses integers and +, -, *, / with standard operator precedence and parentheses.",
        "Write a Python function to detect cycles in a directed graph using Kahn's topological sort algorithm.",
        "Write a Python context manager that measures and logs the elapsed wall-clock time of a code block.",
        "Write a Python generator that reads a huge log file line by line and yields parsed JSON entries matching a severity filter.",
        "Implement an iterative depth-first search and breadth-first search on an adjacency list graph in Python.",
        "Write a Python function to compute the Levenshtein edit distance between two strings using O(min(m, n)) space.",
        "Implement a Python decorator that retries a flaky function with exponential backoff and configurable exception types.",
        "Write a Python script using argparse to recursively count lines of code by file extension in a directory.",
        "Implement a Bloom filter in Python using bytearray and multiple deterministic hashes from hashlib.",
        "Write a Python function to merge overlapping intervals and analyze its time and space complexity.",
        "Write a clean Python implementation of a sliding window maximum algorithm using collections.deque in O(n) time.",
        "Implement a Python function to flatten an arbitrarily nested dictionary using dot-separated keys.",
        "Write a Python implementation of Knuth-Morris-Pratt (KMP) substring search and explain how the prefix table works.",
        "Write a Python class for a basic key-value store with transaction support (begin, commit, rollback) using a stack of dicts.",
        "Implement a Python function to find the longest increasing subsequence length in O(n log n) time.",
        "Write a Python implementation of a Fenwick Tree (Binary Indexed Tree) supporting point update and prefix sum in O(log n) time.",
        "Write a Python implementation of a Segment Tree for range minimum queries with point updates, plus complexity analysis.",
        "Implement an LFU (Least Frequently Used) cache in Python with O(1) get and put operations using frequency buckets.",
        "Implement Kruskal's Minimum Spanning Tree algorithm in Python and explain why Union-Find makes it fast.",
        "Write a Python implementation of A* pathfinding on a 2D grid with obstacles using Manhattan distance heuristic.",
        "Implement a Python asyncio worker pool that processes jobs with bounded concurrency and graceful cancellation.",
        "Write a clean Python implementation of a monotonic stack to solve the Next Greater Element problem in O(n) time.",
        "Write a Python class implementing a TTL (time-to-live) in-memory cache with lazy expiration and periodic cleanup.",
        "Write a clean C function to reverse an array of integers in place and check for NULL or empty inputs.",
        "Write a C implementation of a dynamic array (vector) supporting push_back, reserve, and free with growth factor 2.",
        "Write a C function that counts set bits (popcount) in a 32-bit unsigned integer using Brian Kernighan's algorithm.",
        "Write a C++ class implementing a simple RAII file handle wrapper with move semantics and deleted copy operations.",
        "Write a C++ template for a fixed-size circular buffer with push, pop, and size methods without dynamic allocation.",
        "Write a JavaScript function implementing debounce and throttle utilities with clear explanations of the difference.",
        "Write a JavaScript async function that executes an array of promise-returning tasks with a maximum concurrency limit.",
        "Write a JavaScript EventEmitter class supporting on, off, once, and emit methods with clean edge-case handling.",
        "Write a Bash script that monitors disk usage across mounted filesystems and prints a warning if any exceeds 85%.",
        "Write a SQL query to find the top 3 highest-paid employees in each department using window functions, and explain how it works.",
        "Write a SQL query using a CTE to deduplicate rows in an events table keeping only the latest record per user_id.",
        "Write a Python function to validate balanced brackets (), [], {} and return the index of the first mismatch if invalid.",
        # ZH Code
        "用Python实现一个前缀树（Trie），支持插入单词、精确查找和前缀匹配，并分析时间复杂度。",
        "用Python实现一个并查集（Union-Find），包含路径压缩和按秩合并，并给出连通分量统计示例。",
        "用Python和heapq实现Dijkstra单源最短路径算法，并说明为什么它不适用于负权边。",
        "用Python实现一个固定容量的环形缓冲区（Ring Buffer），支持入队、出队和覆盖写模式。",
        "用Python实现一个基于令牌桶算法的限流器类，并给出简单的测试示例。",
        "用Python编写二分查找的左边界和右边界函数，并分析边界条件如何避免死循环。",
        "用Python实现一个支持最小元素O(1)查询的最小栈（MinStack），并分析时间和空间复杂度。",
        "用Python用动态规划求解0-1背包问题，并给出空间优化到一维数组的实现。",
        "用Python实现拓扑排序（Kahn算法），检测有向图是否存在环，并返回合法的拓扑序。",
        "用Python编写一个计算两个字符串最长公共子序列（LCS）的函数，并还原出子序列本身。",
        "用Python实现一个合并重叠区间的函数，并说明排序后的贪心策略为什么正确。",
        "用Python编写一个带指数退避的重试装饰器，支持设置最大重试次数和基础等待时间。",
        "用Python实现滑动窗口最大值算法（使用单调队列deque），保证时间复杂度为O(n)。",
        "用Python编写一个支持嵌套字典展开与还原的工具函数，处理列表和字典混合结构。",
        "用C语言写一个安全的字符串拷贝函数，避免缓冲区溢出，并说明边界处理细节。",
        "用JavaScript实现防抖（debounce）和节流（throttle）函数，并举例说明各自的使用场景。",
        "写一段SQL，使用窗口函数统计每个类别销售额排名前三的商品，并解释执行逻辑。",
        "用Python实现一个简化版状态机，解析CSV行中带双引号和转义逗号的字段。",
        "用Python实现堆排序（Heap Sort）的原地版本，并分析其时间复杂度、空间复杂度和稳定性。",
        "用Python实现基数排序（Radix Sort）对非负整数数组进行排序，并分析适用场景。",
        "用Python实现树状数组（Fenwick Tree），支持单点修改和区间前缀和查询，并分析复杂度。",
        "用Python实现线段树（Segment Tree），支持区间求和与单点更新，并给出使用示例。",
        "用Python实现Kruskal最小生成树算法，并说明排序和并查集在其中的作用。",
        "用Python实现单调栈算法，求解数组中每个元素右侧第一个更大元素的索引，时间复杂度O(n)。",
        "用Python实现带过期时间TTL的内存缓存类，支持惰性过期清理和基本读写接口。",
        "用Python实现插入排序和希尔排序的对比版本，并分析它们的时间复杂度和适用场景。",
        "用Python实现计数排序和桶排序，并说明它们在什么数据分布下能达到接近线性的时间复杂度。",
        "用Python实现Floyd-Warshall多源最短路径算法，并分析其三维到二维的状态压缩。",
        "用Python实现布隆过滤器（Bloom Filter），说明哈希函数个数和位数组大小对误判率的影响。",
        "用C++写一个基于RAII的资源管理封装类，禁用拷贝构造并支持移动语义。",
        "用SQL编写一个连续登录天数统计查询（识别连续登录至少3天的用户），并解释关键思路。",
        "用Python编写一个异步并发爬虫调度器框架（基于asyncio.Semaphore控制最大并发数）。",
        "用Python实现KMP字符串匹配算法，详细注释next数组（前缀函数）的构建逻辑。",
        "用Python实现一个简单的表达式求值器，支持加减乘除和括号优先级解析。",
    ]
    return [p for p in prompts if not is_excluded(p)]


def build_curated_reasoning_prompts() -> list[str]:
    prompts = [
        # EN Reasoning
        "A store sells notebooks for $4 each and pens for $1.50 each. Maya buys 14 items in total and spends $38.50. How many notebooks and how many pens did she buy? Show your step-by-step reasoning.",
        "A rectangle has a perimeter of 54 cm. Its length is 3 cm more than twice its width. Find the area of the rectangle step by step.",
        "If an investment of $2,000 earns 6% annual interest compounded yearly, how much will it be worth after 3 years? Show each year's calculation.",
        "A cyclist rides uphill at 12 km/h for 18 km and then returns downhill along the same route at 36 km/h. What is the cyclist's average speed for the entire round trip? Explain carefully.",
        "In a class of 40 students, 24 play soccer, 18 play basketball, and 7 play neither sport. How many students play both soccer and basketball? Show step-by-step reasoning.",
        "Three friends split a restaurant bill of $132. Alice pays $12 more than Bob, and Carol pays twice as much as Bob. How much does each person pay?",
        "A machine produces 45 widgets in 18 minutes. At the same constant rate, how many widgets will 4 identical machines produce in 2 hours? Show every step.",
        "A bakery reduces the price of a cake by 20% for a weekend sale, and then applies an extra 10% loyalty discount to the sale price. What is the total percentage discount from the original price?",
        "Two fair six-sided dice are rolled. What is the probability that the sum of the two numbers is at least 9? List the favorable outcomes and simplify the fraction.",
        "How many distinct 4-digit even numbers can be formed using the digits 1, 2, 3, 4, 5 without repeating any digit? Explain your counting method step by step.",
        "A jar contains 5 red marbles, 4 blue marbles, and 3 green marbles. If you draw two marbles without replacement, what is the probability that both are red?",
        "What is the remainder when 7^100 is divided by 5? Show your modular arithmetic reasoning step by step.",
        "A ladder 10 meters long leans against a vertical wall with its base 6 meters from the wall. If the base slips 2 meters further out, how far down the wall does the top slide?",
        "Five books A, B, C, D, and E are arranged on a shelf. A must be to the left of B, C is at one of the ends, and D is immediately next to E. If C is at the far right and B is in the middle, find all valid arrangements or explain the constraints.",
        "A solution has 30% salt concentration by weight. How many grams of pure water must be added to 200 grams of this solution to dilute it to a 20% salt concentration?",
        "An arithmetic sequence has a 4th term of 17 and a 10th term of 41. Find the first term, the common difference, and the sum of the first 15 terms.",
        "A car uses 7.5 liters of fuel per 100 km on the highway and 10 liters per 100 km in the city. On a 320 km trip, 240 km are on the highway and the rest in the city. How much fuel is used in total?",
        "If 3 workers can paint a fence in 8 hours, how long will it take 5 workers working at the same rate, assuming a 30-minute break is added for everyone halfway through?",
        "Find the smallest positive integer that leaves a remainder of 2 when divided by 3, a remainder of 3 when divided by 5, and a remainder of 2 when divided by 7.",
        "A clock shows 3:20. What is the smaller angle in degrees between the hour hand and the minute hand? Show your calculation clearly.",
        "A farmer has chickens and rabbits in a yard. Counting heads gives 35, and counting legs gives 94. How many chickens and how many rabbits are there?",
        "A circular garden has a radius of 7 meters and is surrounded by a paved path 2 meters wide. What is the area of the path alone (use pi = 3.1416)?",
        "Suppose f(x) = 2x^2 - 8x + 11. Find the minimum value of f(x) and the value of x where it occurs by completing the square.",
        "A factory inspects batches of 200 sensors. Historically 95% pass the first test, and 40% of those that fail can be repaired to pass. Out of 200 sensors, how many end up passing?",
        "If today is Wednesday, what day of the week will it be 100 days from today? Explain using division with remainder.",
        "A project has tasks A (3 days), B (4 days, depends on A), C (5 days, depends on A), and D (2 days, depends on both B and C). What is the minimum total duration and critical path?",
        "Two buses depart from opposite stations 360 km apart. Bus X leaves at 7:00 AM at 60 km/h and Bus Y leaves at 8:00 AM at 90 km/h. When and how far from Bus X's start do they meet?",
        "A boat travels 24 km downstream in 2 hours and returns the same 24 km upstream in 3 hours. Find the boat's speed in still water and the speed of the river current step by step.",
        "A geometric sequence has first term 3 and common ratio 2. Which term equals 384, and what is the sum of the first 8 terms?",
        "In a tournament with 8 teams playing a single round-robin (every team plays every other team once), how many games are played in total? Explain two different ways to count.",
        "A box has dimensions 12 cm by 8 cm by 5 cm. What is its total surface area, volume, and space diagonal length?",
        "If log_2(x) + log_2(x - 6) = 4, solve for x and verify that your solution satisfies the domain restrictions.",
        "Three biased coins have heads probabilities 0.5, 0.4, and 0.2. If all three are flipped independently, what is the probability of getting at least one head?",
        "A coffee shop blends beans costing $12/kg with beans costing $18/kg to make 30 kg of a blend worth $14/kg. How many kilograms of each bean are needed?",
        "Two workers A and B can complete a report together in 4 hours. Working alone, A takes 6 hours. How long would B take working alone?",
        # ZH Reasoning
        "某商店笔记本每本8元，中性笔每支3元。小明一共买了15件文具，共花费75元。请问他买了多少本笔记本和多少支中性笔？请分步解答。",
        "一个长方形的周长是64厘米，长比宽的2倍多5厘米。请分步求出这个长方形的长、宽和面积。",
        "一笔10000元的存款按年利率4%复利计算，存满3年后本息合计是多少元？请列出每一年的计算过程。",
        "骑行者上坡骑行15公里，速度为10公里/小时；原路下坡返回，速度为30公里/小时。求全程的平均速度，并解释为什么不是20公里/小时。",
        "某班有45名学生，其中28人喜欢数学，23人喜欢物理，6人两科都不喜欢。请问两科都喜欢的学生有多少人？请写出推理步骤。",
        "甲、乙、丙三人分摊180元餐费，甲比乙多出15元，丙出的是乙的2倍。请问三人各出多少钱？",
        "一件商品原价500元，先打八折促销，再在折后价基础上立减10%。请问最终售价是多少？相当于原价的几折？",
        "同时掷两枚均匀的六面骰子，点数之和大于等于9的概率是多少？请列出所有满足条件的情况并化简分数。",
        "鸡兔同笼，共有头40个，脚112只。请问鸡和兔各有多少只？请用方程和假设法中的一种清晰解答。",
        "把200克浓度为25%的盐水稀释成浓度为10%的盐水，需要加入多少克纯水？请分步计算。",
        "一个等差数列的第3项是11，第8项是31。请分步求出首项、公差以及前12项的和。",
        "4名工人6天可以完成一项工程。如果工作效率相同，现在增加到6名工人，几天可以完成这项工程？",
        "求满足以下条件的最小正整数：除以3余2，除以5余3，除以7余2。请写出推理过程。",
        "下午4点20分时，时钟的时针与分针之间的较小夹角是多少度？请分步说明计算过程。",
        "一个圆形花坛半径为6米，周围修一条宽2米的小路。求小路的面积（取pi=3.14），写出每一步公式。",
        "某工厂生产一批零件，每天生产120个，原计划15天完成。实际每天比计划多生产30个，实际提前几天完成？",
        "袋子里有5个红球、4个白球和3个黑球。不放回地连续摸出两个球，两个都是红球的概率是多少？",
        "今天是星期四，请问100天之后是星期几？请用带余除法详细说明。",
        "一个三位数的百位数字比十位数字大2，个位数字是十位数字的2倍，且三个数字之和为14。求这个三位数。",
        "用数字1、2、3、4、5组成没有重复数字的四位偶数，一共有多少种不同的组法？请分步计数。",
        "甲单独完成一份文档校对需要4小时，乙单独完成需要6小时。如果两人合作1小时后，剩下的由乙单独完成，还需要多少小时？",
        "一个正方体的表面积是150平方厘米，如果把它的棱长扩大到原来的2倍，新的体积是多少立方厘米？",
        "汽车在高速公路上每百公里油耗7升，在市区每百公里油耗10升。某次行程共350公里，其中高速250公里、市区100公里，共耗油多少升？",
        "求解二次函数 f(x) = 3x^2 - 12x + 19 的最小值，以及取得最小值时 x 的取值，请用配方法分步写出。",
        "一艘小船顺水航行36公里用了3小时，逆水返回同样的36公里用了4.5小时。请分步求出小船在静水中的速度和水流速度。",
        "甲乙两地相距420公里，客车从甲地早上8点出发，速度80公里/小时；货车从乙地早上9点出发相向而行，速度60公里/小时。两车几点相遇？请分步说明。",
        "一个等比数列的首项为2，公比为3。请问第几项等于486？前6项的和是多少？",
        "某次循环赛有10支队伍，每两支队伍之间恰好比赛一场。请问总共要进行多少场比赛？请用两种思路说明。",
        "把单价为40元/千克的茶叶和单价为65元/千克的茶叶混合，配成50千克单价为50元/千克的混合茶，各需要多少千克？",
        "一个圆柱体的底面半径为4厘米，高为10厘米。请分步求出它的侧面积、表面积和体积（取pi=3.14）。",
        "甲、乙两人合作抄写一份稿件需要5小时完成。如果甲单独做需要8小时，那么乙单独完成这份稿件需要多少小时？请分步计算。",
        "一个直角三角形的两条直角边长分别为9厘米和12厘米，求斜边长、面积以及斜边上的高。",
        "从1到200这200个整数中，既不能被3整除也不能被5整除的数一共有多少个？请用容斥原理分步计算。",
        "连续抛掷一枚均匀硬币4次，恰好出现至少2次正面的概率是多少？请列出分步计算过程。",
        "某工程有A、B、C、D四项任务：A需2天，B需5天且依赖A，C需3天且依赖A，D需4天且同时依赖B和C。求最短总工期与关键路径。",
    ]
    return [p for p in prompts if not is_excluded(p)]


def load_corpora(rng: random.Random):
    en_docs = []
    with gzip.open(CORPUS_DIR / "c4-validation.00000-of-00008.json.gz", "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = obj.get("text", "").strip()
            if len(txt) >= 350 and not is_excluded(txt):
                en_docs.append(txt)
    rng.shuffle(en_docs)

    df = pl.read_parquet(
        CORPUS_DIR / "wikipedia-20231101.zh-train-00002-of-00006.parquet",
        columns=["title", "text"],
    )
    zh_docs = []
    for row in df.iter_rows(named=True):
        txt = (row["text"] or "").strip()
        title = (row["title"] or "").strip()
        full = f"{title}\n{txt}" if title else txt
        if len(full) >= 350 and not is_excluded(full) and is_simplified_zh(full):
            zh_docs.append(full)
    rng.shuffle(zh_docs)

    stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
    py_docs = []
    for p in sorted(stdlib_dir.rglob("*.py")):
        if "test" in p.parts or "__pycache__" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) >= 500 and not is_excluded(txt):
            py_docs.append((p.name, txt))
    rng.shuffle(py_docs)
    return en_docs, zh_docs, py_docs


def build_grounded_chat_prompts(en_docs, zh_docs, py_docs):
    prompts = []
    # 240 C4-grounded EN chat prompts
    en_templates = [
        "Summarize the key points of the following passage in three concise bullet points:\n\n{}",
        "Explain the main idea of this text in clear, simple language:\n\n{}",
        "List three practical takeaways from the following excerpt:\n\n{}",
        "Rewrite the following passage so it is clearer, tighter, and easier to read:\n\n{}",
        "Read the excerpt below and write a brief, structured two-paragraph overview:\n\n{}",
    ]
    for i, doc in enumerate(en_docs[:280]):
        snippet = doc[:420].rsplit(" ", 1)[0].strip()
        p = en_templates[i % len(en_templates)].format(snippet)
        if not is_excluded(p):
            prompts.append(("en_c4", p))

    # 300 Simplified-WikiZH-grounded ZH chat prompts
    zh_templates = [
        "请根据以下内容，用通俗易懂的语言总结核心要点：\n\n{}",
        "请阅读下面这段资料，提炼出三个最重要的信息并分点说明：\n\n{}",
        "请用简明清晰的两到三段话概括下面材料的主要内容：\n\n{}",
        "请基于以下文本写一段结构清晰的简介，突出背景与主要特点：\n\n{}",
    ]
    for i, doc in enumerate(zh_docs[:300]):
        snippet = doc[:280].strip()
        p = zh_templates[i % len(zh_templates)].format(snippet)
        if not is_excluded(p):
            prompts.append(("zh_wiki", p))

    # 100 CPython stdlib-grounded coding explanation/review prompts
    code_templates = [
        "Explain clearly what this Python code from `{}` does, line by line, and note any important edge cases:\n\n```python\n{}\n```",
        "Summarize the design and purpose of the following Python snippet from `{}` in bullet points:\n\n```python\n{}\n```",
        "请通俗易懂地解释下面这段来自 `{}` 的Python代码的功能、实现逻辑和值得注意的细节：\n\n```python\n{}\n```",
    ]
    for i, (fname, txt) in enumerate(py_docs[:100]):
        lines = [ln for ln in txt.splitlines() if ln.strip()][:22]
        snippet = "\n".join(lines)[:520]
        if len(snippet) < 120 or is_excluded(snippet):
            continue
        p = code_templates[i % len(code_templates)].format(fname, snippet)
        if not is_excluded(p):
            prompts.append(("code_stdlib", p))

    return prompts


FOLLOWUPS_EN = [
    "Can you give one concrete real-world example to illustrate that?",
    "What are the two most common mistakes people make here, and how can they be avoided?",
    "Could you summarize the key takeaway in three short bullet points?",
]
FOLLOWUPS_ZH = [
    "请结合一个具体的实际应用场景再举例说明一下。",
    "在实际工程或日常使用中，最容易踩的两个坑是什么？应该如何避免？",
    "请把上面的核心结论浓缩成三条简短的要点。",
]
FOLLOWUPS_CODE = [
    "How would you write two concise unit tests to verify the edge cases of this implementation?",
    "Analyze the time and space complexity, and suggest one practical optimization if the input grows very large.",
]
FOLLOWUPS_REASON = [
    "Please double-check the final answer by plugging it back into the original conditions.",
    "请把最终结果代回原题条件验算一遍，并用一句话总结答案。",
]


def verify_zero_leakage(fm: FastMiniCPM5, all_seq_ids: list[list[int]], ngram: int = 6) -> int:
    heldout_ngrams = set()
    for _, _, text in HELDOUT_PROMPTS:
        ids = fm.encode(text)
        for i in range(max(0, len(ids) - ngram + 1)):
            heldout_ngrams.add(tuple(ids[i : i + ngram]))
    hits = 0
    for seq in all_seq_ids:
        for i in range(max(0, len(seq) - ngram + 1)):
            if tuple(seq[i : i + ngram]) in heldout_ngrams:
                hits += 1
                break
    return hits


def extract_hidden_batched(
    fm: FastMiniCPM5,
    seq_records: list[dict],
    batch_size: int = 16,
    pad_id: int = 1,
):
    """Run right-padded causal forward_full in batches to extract pre-norm H (fp16) per sequence."""
    indexed = list(enumerate(seq_records))
    indexed.sort(key=lambda iv: len(iv[1]["ids"]))

    results = [None] * len(seq_records)
    total_tokens = 0
    onpol_match_hits = 0
    onpol_match_tot = 0
    t0 = time.time()

    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        max_len = max(len(rec["ids"]) for _, rec in chunk)
        B = len(chunk)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=fm.device)
        for bi, (_, rec) in enumerate(chunk):
            ids = rec["ids"]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=fm.device)

        with torch.inference_mode():
            h_all = fm.forward_full(inp)  # [B, max_len, H] BF16 (causal => right-pad safe!)
            for bi, (orig_idx, rec) in enumerate(chunk):
                L = len(rec["ids"])
                h_seq = h_all[bi, :L, :]  # [L, H]
                # Spot-check greedy alignment on every 10th on-policy sequence
                if rec["is_onpol"] and (orig_idx % 10 == 0):
                    logits = fm.hidden_to_logits(h_seq)
                    g = logits.argmax(dim=-1).cpu().tolist()
                    ids = rec["ids"]
                    val = rec["valid"]
                    for t in range(L - 1):
                        if val[t]:
                            onpol_match_tot += 1
                            if ids[t + 1] == g[t]:
                                onpol_match_hits += 1

                results[orig_idx] = {
                    "H": h_seq.to(torch.float16).cpu(),
                    "X": torch.tensor(rec["ids"], dtype=torch.int32),
                    "valid": torch.tensor(rec["valid"], dtype=torch.bool),
                    "is_onpol": rec["is_onpol"],
                    "source": rec["source"],
                }
                total_tokens += L

        if (start // batch_size + 1) % 30 == 0 or start + batch_size >= len(indexed):
            dt = time.time() - t0
            print(
                f"  [extract] {min(start + batch_size, len(indexed))}/{len(indexed)} seqs, "
                f"{total_tokens:,} tokens ({total_tokens / max(dt, 1e-6):,.0f} tok/s)",
                flush=True,
            )

    align_rate = onpol_match_hits / max(onpol_match_tot, 1)
    return results, align_rate


def main():
    t_start = time.time()
    rng = random.Random(20261212)
    np.random.seed(20261212)
    torch.manual_seed(20261212)

    print("Loading FastMiniCPM5 on MPS (BF16)...", flush=True)
    fm = FastMiniCPM5(MODEL_DIR, device="mps", dtype=torch.bfloat16)

    print("Loading & filtering corpora (C4 EN, Simplified WikiZH, CPython stdlib)...", flush=True)
    en_docs, zh_docs, py_docs = load_corpora(rng)
    print(
        f"  Clean docs: C4={len(en_docs)}, Simplified-WikiZH={len(zh_docs)}, Stdlib={len(py_docs)}",
        flush=True,
    )

    # 1. Build diverse on-policy chat prompts
    curated_en = [("en_curated", p) for p in build_curated_en_prompts()]
    curated_zh = [("zh_curated", p) for p in build_curated_zh_prompts()]
    curated_code = [("code_curated", p) for p in build_curated_code_prompts()]
    curated_reason = [("reason_curated", p) for p in build_curated_reasoning_prompts()]
    grounded = build_grounded_chat_prompts(en_docs, zh_docs, py_docs)

    single_turn_prompts = curated_en + curated_zh + curated_code + curated_reason + grounded
    print(
        f"On-policy single-turn prompts: total={len(single_turn_prompts)} "
        f"(en_cur={len(curated_en)}, zh_cur={len(curated_zh)}, code_cur={len(curated_code)}, "
        f"reason_cur={len(curated_reason)}, grounded={len(grounded)})",
        flush=True,
    )

    encoded_prompts = []
    for src, user_text in single_turn_prompts:
        pids = fm.encode(format_chat_prompt(user_text))
        if len(pids) <= 240:
            encoded_prompts.append((src, user_text, pids))
    encoded_prompts.sort(key=lambda x: len(x[2]))

    print(
        f"Generating {len(encoded_prompts)} single-turn on-policy greedy rollouts "
        f"(max_new=160, batch=48)...",
        flush=True,
    )
    t_gen = time.time()
    rollouts_1turn = []
    batch_gen = 48
    for i in range(0, len(encoded_prompts), batch_gen):
        chunk = encoded_prompts[i : i + batch_gen]
        full_lists = fm.generate_greedy_batch([c[2] for c in chunk], max_new_tokens=160)
        for (src, user_text, pids), full_ids in zip(chunk, full_lists):
            gen_ids = full_ids[len(pids) :]
            if len(gen_ids) >= 16:
                rollouts_1turn.append((src, user_text, pids, full_ids[:384]))
        if (i // batch_gen + 1) % 5 == 0 or i + batch_gen >= len(encoded_prompts):
            dt = time.time() - t_gen
            gen_toks = sum(len(r[3]) - len(r[2]) for r in rollouts_1turn)
            print(
                f"  [1-turn gen] {min(i + batch_gen, len(encoded_prompts))}/{len(encoded_prompts)} done, "
                f"assistant_toks={gen_toks:,}, dt={dt:.1f}s ({gen_toks/max(dt,1e-6):.0f} tok/s)",
                flush=True,
            )

    # 2. Generate ~180 two-turn follow-up dialogues across all categories
    rng_2t = random.Random(42)
    candidates_2t = [
        r for r in rollouts_1turn
        if r[0] in ("en_curated", "zh_curated", "code_curated", "reason_curated")
    ]
    rng_2t.shuffle(candidates_2t)
    selected_2t = candidates_2t[:190]
    turn2_items = []
    for idx, (src, user1, pids1, full1) in enumerate(selected_2t):
        gen1 = full1[len(pids1) :]
        if gen1 and gen1[-1] in EOS_IDS:
            gen1 = gen1[:-1]
        asst1_text = fm.decode(gen1, skip_special_tokens=True).strip()
        if not asst1_text:
            continue
        if src == "en_curated":
            u2 = FOLLOWUPS_EN[idx % len(FOLLOWUPS_EN)]
        elif src == "zh_curated":
            u2 = FOLLOWUPS_ZH[idx % len(FOLLOWUPS_ZH)]
        elif src == "code_curated":
            u2 = FOLLOWUPS_CODE[idx % len(FOLLOWUPS_CODE)]
        else:
            u2 = FOLLOWUPS_REASON[idx % len(FOLLOWUPS_REASON)]
        prefix2 = format_two_turn_prefix(user1, asst1_text, u2)
        pids2 = fm.encode(prefix2)
        if len(pids2) <= 270:
            turn2_items.append((src + "_2turn", pids2))

    turn2_items.sort(key=lambda x: len(x[1]))
    print(
        f"Generating {len(turn2_items)} two-turn follow-up greedy rollouts (max_new=112, batch=32)...",
        flush=True,
    )
    t_gen2 = time.time()
    rollouts_2turn = []
    for i in range(0, len(turn2_items), 32):
        chunk = turn2_items[i : i + 32]
        full_lists = fm.generate_greedy_batch([c[1] for c in chunk], max_new_tokens=112)
        for (src, pids2), full2 in zip(chunk, full_lists):
            full2 = full2[:384]
            if len(full2) - len(pids2) >= 16:
                rollouts_2turn.append((src, len(pids2), full2))
    print(
        f"  [2-turn gen] {len(rollouts_2turn)} done in {time.time() - t_gen2:.1f}s "
        f"(asst_toks={sum(len(r[2]) - r[1] for r in rollouts_2turn):,})",
        flush=True,
    )

    # Build seq_records for on-policy rollouts
    # For EAGLE-3 TTT with K=4 steps:
    # Step k=0 at pos i predicts x_{i+2} using (h_i, e_{i+1}) -> target is H_{i+1} / x_{i+2}.
    # Step k=3 at pos i predicts x_{i+5} using (h_hat^{(3)}_{i+3}, e_{i+4}) -> needs i+4 < L, i.e. i <= L-5.
    # For assistant generation: first generated token is X[p_len] (predicted from H[p_len-1]).
    # So at pos i = p_len - 1, EAGLE receives (H[p_len-1], emb(X[p_len])) and predicts X[p_len+1]!
    seq_records = []
    onpol_valid_count = 0
    for src, _, pids, full_ids in rollouts_1turn:
        L = len(full_ids)
        p_len = len(pids)
        if L - p_len < 10:
            continue
        valid = [False] * L
        for t in range(max(0, p_len - 1), L - 5):
            valid[t] = True
            onpol_valid_count += 1
        seq_records.append({"ids": full_ids, "valid": valid, "is_onpol": True, "source": src})

    for src, p2_len, full2 in rollouts_2turn:
        L = len(full2)
        if L - p2_len < 10:
            continue
        valid = [False] * L
        for t in range(max(0, p2_len - 1), L - 5):
            valid[t] = True
            onpol_valid_count += 1
        seq_records.append({"ids": full2, "valid": valid, "is_onpol": True, "source": src})

    # 3. Broad Teacher-Forced Corpus Sequences (1,650 x 256 = 422K tokens)
    tf_valid_count = 0
    TF_LEN = 256

    def add_tf_chunks(docs_iter, target_chunks: int, source_name: str, is_code: bool = False):
        nonlocal tf_valid_count
        added = 0
        for item in docs_iter:
            txt = item[1] if is_code else item
            ids = [0] + fm.encode(txt)
            if len(ids) < TF_LEN:
                continue
            max_slices = 3 if is_code else 1
            for sl in range(max_slices):
                st = sl * TF_LEN
                if st + TF_LEN > len(ids):
                    break
                chunk_ids = [0] + ids[st + 1 : st + TF_LEN] if sl > 0 else ids[:TF_LEN]
                valid = [False] * TF_LEN
                for t in range(4, TF_LEN - 5):
                    valid[t] = True
                    tf_valid_count += 1
                seq_records.append(
                    {"ids": chunk_ids, "valid": valid, "is_onpol": False, "source": source_name}
                )
                added += 1
                if added >= target_chunks:
                    return added
        return added

    n_c4 = add_tf_chunks(en_docs[300:], 650, "tf_c4")
    n_zh = add_tf_chunks(zh_docs[320:], 700, "tf_wikizh")
    n_py = add_tf_chunks(py_docs[110:], 300, "tf_stdlib", is_code=True)
    print(
        f"TF chunks added: C4={n_c4}, Simplified-WikiZH={n_zh}, Stdlib={n_py} "
        f"(tf_valid={tf_valid_count:,}, onpol_valid={onpol_valid_count:,})",
        flush=True,
    )

    # Strict 6-gram zero-leakage verification against ALL 11 HELDOUT_PROMPTS
    leak_hits = verify_zero_leakage(fm, [r["ids"] for r in seq_records], ngram=6)
    print(f"Strict 6-gram holdout leakage check: {leak_hits} overlaps (MUST BE 0)", flush=True)
    if leak_hits > 0:
        heldout_ngrams = set()
        for _, _, text in HELDOUT_PROMPTS:
            ids = fm.encode(text)
            for i in range(max(0, len(ids) - 5)):
                heldout_ngrams.add(tuple(ids[i : i + 6]))
        clean = []
        dropped = 0
        for rec in seq_records:
            seq = rec["ids"]
            if any(tuple(seq[i : i + 6]) in heldout_ngrams for i in range(max(0, len(seq) - 5))):
                dropped += 1
            else:
                clean.append(rec)
        seq_records = clean
        leak_hits = verify_zero_leakage(fm, [r["ids"] for r in seq_records], ngram=6)
        print(f"  Dropped {dropped} sequences -> re-verified overlaps = {leak_hits}", flush=True)
        assert leak_hits == 0, "Zero-leakage check failed!"

    # Extract full pre-final-norm hidden states H
    print(f"Extracting pre-norm H for {len(seq_records)} contiguous sequences...", flush=True)
    extracted, align_rate = extract_hidden_batched(fm, seq_records, batch_size=16)
    print(f"  Spot-checked on-policy greedy alignment: {align_rate*100:.2f}%", flush=True)
    assert align_rate > 0.97, f"Unexpectedly low on-policy greedy alignment: {align_rate}"

    # Sequence-level stratified 95% train / 5% val split (strictly disjoint!)
    onpol_seq_ids = [i for i, r in enumerate(extracted) if r["is_onpol"]]
    tf_seq_ids = [i for i, r in enumerate(extracted) if not r["is_onpol"]]
    rng.shuffle(onpol_seq_ids)
    rng.shuffle(tf_seq_ids)
    val_onpol = set(onpol_seq_ids[: max(1, int(round(len(onpol_seq_ids) * 0.05)))])
    val_tf = set(tf_seq_ids[: max(1, int(round(len(tf_seq_ids) * 0.05)))])
    val_seqs = val_onpol | val_tf

    # Pack into compact flat contiguous tensors with sequence boundaries
    H = torch.cat([r["H"] for r in extracted], dim=0)
    X = torch.cat([r["X"] for r in extracted], dim=0)
    VALID = torch.cat([r["valid"] for r in extracted], dim=0)

    seq_starts = []
    seq_lens = []
    seq_is_onpol = []
    seq_is_val = []
    seq_sources = []
    cursor = 0
    for sid, r in enumerate(extracted):
        L = int(r["X"].shape[0])
        seq_starts.append(cursor)
        seq_lens.append(L)
        seq_is_onpol.append(bool(r["is_onpol"]))
        seq_is_val.append(sid in val_seqs)
        seq_sources.append(r["source"])
        cursor += L

    seq_starts_t = torch.tensor(seq_starts, dtype=torch.int64)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
    seq_is_onpol_t = torch.tensor(seq_is_onpol, dtype=torch.bool)
    seq_is_val_t = torch.tensor(seq_is_val, dtype=torch.bool)

    train_onpol_valid = sum(int(extracted[i]["valid"].sum()) for i in onpol_seq_ids if i not in val_seqs)
    val_onpol_valid = sum(int(extracted[i]["valid"].sum()) for i in onpol_seq_ids if i in val_seqs)
    train_tf_valid = sum(int(extracted[i]["valid"].sum()) for i in tf_seq_ids if i not in val_seqs)
    val_tf_valid = sum(int(extracted[i]["valid"].sum()) for i in tf_seq_ids if i in val_seqs)

    stats = {
        "total_tokens": int(H.shape[0]),
        "num_sequences": len(extracted),
        "num_onpol_seqs": len(onpol_seq_ids),
        "num_tf_seqs": len(tf_seq_ids),
        "num_val_onpol_seqs": len(val_onpol),
        "num_val_tf_seqs": len(val_tf),
        "train_onpol_valid_tokens": train_onpol_valid,
        "val_onpol_valid_tokens": val_onpol_valid,
        "train_tf_valid_tokens": train_tf_valid,
        "val_tf_valid_tokens": val_tf_valid,
        "max_seq_len": int(seq_lens_t.max().item()),
        "mean_seq_len": round(float(seq_lens_t.float().mean().item()), 1),
        "onpol_greedy_alignment": round(float(align_rate), 5),
        "leakage_6gram_overlaps": int(leak_hits),
        "extract_wall_sec": round(time.time() - t_start, 2),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "H": H,
            "X": X,
            "VALID": VALID,
            "seq_starts": seq_starts_t,
            "seq_lens": seq_lens_t,
            "seq_is_onpol": seq_is_onpol_t,
            "seq_is_val": seq_is_val_t,
            "seq_sources": seq_sources,
            "stats": stats,
        },
        str(OUT_PATH),
    )

    print("\n=== EAGLE SEQUENCE DATASET EXTRACTION COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"Saved to {OUT_PATH} ({OUT_PATH.stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
