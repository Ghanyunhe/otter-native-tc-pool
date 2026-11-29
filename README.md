# OTTER：固定槽位池与完整任务加速

本目录独立保存实现、测试和实验记录，不依赖 Conductor。保留原始模型权重、BF16、四证券各16路径及完整30分钟预测任务。

当前候选为 **64槽位、原生算术、掩码 CUDA Graph**：槽位复用不搬移存活路径的 KV；非活跃行允许计算临时结果，但持久 KV、gap 和位置值保持不变。每条路径保留独立随机数流。完成/刷新会更新代际身份，最后一条路径使用原有 B1 路径。

三轮完整交错比较中，相对修复采样计时包装后的基线，总耗时分别减少 **14.2%、20.4%、15.2%**，合计减少 **16.9%**。每个配对的事件数相同。该结论仅适用于本次四证券、单日期、三个种子组。

- 数值与隔离：1536步真实模型对照、17项生命周期检查、独立 CUDA RNG 检查。
- CPU：82项测试通过，包含槽位复用、真实刷新、角色绑定和失败边界。
- Tensor Core 掩码组合未通过冻结的最大误差门，未纳入推荐候选；失败证据保留。
- 启动、图捕获、复制、尾段及显存范围分别记录，不能用事件吞吐代替任务总耗时。

```bash
# 默认只读取证据、运行CPU测试，不启动GPU
bash repro.sh

# 显式运行数值/隔离检查，KEY须唯一
bash repro.sh --pool-screen UNIQUE_KEY

# 完整64路径任务
bash repro.sh --baseline-full BASELINE_KEY 0
bash repro.sh --pool-full POOL_KEY 0
```

所有 GPU 命令仍使用原 canonical guardian、空闲卡检查、独立 observer、资源归属核验和每次1800秒保守预约。冻结的相邻基线目录保持只读。

独立审查记录见 [最终复核](reports/final-review.json)，完整复现检查见 [验证日志](reports/final-verification.log)。

详见 [最终报告](reports/final.md)、[原始指标与证据索引](reports/final.json)、[槽位池正确性报告](reports/pool.md)、[IC/RankIC与噪声对照](reports/ic-results.json)及[复现说明](reports/reproduce-direct.md)。完整验收通过前，默认检查会明确失败。

首组运行和计时包装对照早于扩充的二进制清单；其注意力/模拟器二进制已与独立冻结记录核对，但不能补造历史运行前后的哈希。后续测量及最新数值检查完整封存预编译制品，详情见 [历史核对说明](reports/artifact-reconciliation.json)。
