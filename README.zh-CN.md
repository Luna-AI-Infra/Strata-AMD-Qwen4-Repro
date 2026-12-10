# Strata AMD Qwen4 实验与复现材料

包含MI50、RX5802048SP/8GiB的正常吞吐、MI50五档上下文、RX580 MTP2 timeline、冻结源码、HIP算子与固定token输入。

**已在2026-12-10通过gfx906/gfx803完整干净构建及每卡四个动态库构建；AMD GPU重跑验收仍待完成。** 不把历史实验已成功写成当前打包已验证。详细安装命令见[英文README](README.md)，限制见[复现状态](REPRODUCIBILITY.md)。

- MI50 MTP3：507/4047输入分别78.41/83.21tok/s；RX580 MTP2为26.20/26.13。RX4K目标专家命中86.07%，草稿接受82.30%，两个指标不同。
- 正常成绩为每档三次128输出的中位数；命中率按计数合计，首轮适应不丢弃。不同显存容量/缓存槽数不能当纯芯片算力比。
- MI50 10K–1M均使用共同1M容量，实际5568专家槽，单次512输出；与旧6425槽短输入不同条件。1M回答存在11744条→7745条的错误，不声称质量通过。
- [完整报告](results/REPORT.zh-CN.md)、[交互timeline](results/timeline.html)、PNG/SVG/CSV均在results目录。
- 平台X9DAi、双E5-2620v2、DDR3 64GB×4；Ubuntu22.04.5、Linux5.15.0-204、ROCm6.2.4。RX另用6.1.2隔离BLAS/gfx803数据。已补充历史amdgpu模块srcversion/内核包版本；保留工具链的HIP/clang版本另在12-10回读，不用ROCm版本冒充驱动版本。
- 基础引擎固定ac85058，q4_lite几何、AVX1 CPU专家路径；没有使用Torch执行。源码、算子开关、转换精度和回退范围见[CHANGES](CHANGES.md)。
- 脚本默认仅打印计划，显式--execute才构建/执行。每次新case，不覆盖历史、不自动重试、不reset显卡、不改功率或服务。普通用户需具备kfd、sysfs、journal读取权限。
- 复现入口已移除原主机路径/设备UUID；权重自备并校验SHA。没有发布私有Git历史、个人邮箱、私人远端地址或第三方预编译库。MIT及第三方合法署名保留。

已提供MI50五档固定token文件与--input-length入口；英文README包含遇错停止的逐档命令。新增入口尚不能写成已重新跑过的AMD成绩。当前机器已连通，但显卡换回2080Ti，只能补HIP编译检查。历史amdgpu模块srcversion与部署staging源码v1的SHA已回读登记在environment.json和SOURCE.json。
