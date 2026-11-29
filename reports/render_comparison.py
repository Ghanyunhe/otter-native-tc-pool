"""Generate a self-contained chart from verified final measurements."""
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
report=json.loads((ROOT/'reports/final.json').read_text())
pairs=report['comparisons']
maximum=max(p[arm+'_metrics']['seconds'] for p in pairs for arm in ('baseline','candidate'))
rows=[]
for index,pair in enumerate(pairs,1):
    rows.append(f'<div class="group">第 {index} 轮 · 种子偏移 {pair["seed_offset"]}<span>耗时减少 {(1-pair["latency_ratio"])*100:.1f}%</span></div>')
    for arm,label in [('baseline','修复后基线'),('candidate','固定槽位池')]:
        seconds=pair[arm+'_metrics']['seconds']
        rows.append(f'<div class="row"><label>{label}</label><div class="track"><div class="bar {arm}" style="width:{seconds/maximum*100:.5f}%"></div></div><b>{seconds:.2f} 秒</b></div>')
page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;font-family:var(--font-sans);color:var(--foreground);font-size:13px} .group{display:flex;justify-content:space-between;margin:14px 0 7px;font-weight:600}.group span{color:var(--success)}.row{display:grid;grid-template-columns:84px minmax(20px,1fr) 78px;gap:8px;align-items:center;margin:5px 0;height:24px}.track{height:16px;background:var(--secondary);border-radius:4px;overflow:hidden}.bar{height:16px;border-radius:4px}.baseline{background:var(--chart-2)}.candidate{background:var(--chart-1)}b{text-align:right;font-variant-numeric:tabular-nums;font-size:12px}p{color:var(--muted-foreground);font-size:12px;line-height:1.5;margin:12px 0 0}
</style>
'''+''.join(rows)+'''<p>相同模型、BF16、四证券共 64 路、完整 30 分钟预测；柱长表示总耗时，越短越快。槽位池的动态建图、刷新与尾段处理均计时。三轮交错实测；有限样本不代表全市场等价。</p>'''
(ROOT/'reports/performance.html').write_text(page)
print(ROOT/'reports/performance.html')
