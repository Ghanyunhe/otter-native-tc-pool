# Direct execution continuation

The user explicitly ended the Conductor workflow and authorized direct completion:

> 剩下的你自己完成，不走工作流了。做出成果向我汇报

The remaining OTTER work proceeds by local implementation, tests, guarded experiments and independent code review. Historical workflow state, receipts and transport failures remain archival evidence; their pending statuses do not describe this direct continuation. No Conductor repair or migration is being performed.

Scientific constraints remain: original weights, BF16, full30-minute forecasts, independent path RNG, valid masks/indices, cache ownership and lifecycle correctness, source/input hashes, honest negative results, three interleaved complete comparisons, original IC/RankIC and reference seed noise. Frozen sibling baselines remain read-only. GPU commands still use the original canonical guardian, idle check, observer, resource attribution and1800-second conservative reservation.

Current evidence and remaining work are tracked in `direct-progress.json`. GPU runs are under unique `raw/` directories; failed runs are retained. `scripts/launch_direct.py` is the direct guarded entry, without any workflow dispatch. The default reproduction path remains CPU-only and fails closed when final evidence is incomplete.
