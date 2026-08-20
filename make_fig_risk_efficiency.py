from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

DATA = Path('fig_risk_efficiency_data.csv')
PDF_OUT = Path('fig_risk_efficiency.pdf')
PNG_OUT = Path('fig_risk_efficiency.png')

def aupc(points):
    pts = sorted(points)
    x = np.asarray([p[0] for p in pts], dtype=float)
    y = np.asarray([p[1] for p in pts], dtype=float)
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))

rows = list(csv.DictReader(DATA.open(newline='')))
curves = defaultdict(lambda: ([], [], []))
points = defaultdict(list)
for row in rows:
    eff = float(row['efficiency'])
    far = float(row['far'])
    far_sd = float(row.get('far_sd') or 0.0)
    x, y, sd = curves[row['method']]
    x.append(eff)
    y.append(far)
    sd.append(far_sd)
    points[row['method']].append((eff, far))

safe_aupc = aupc(points['EvAudit'])
best_baseline_aupc = min(aupc(v) for k, v in points.items() if k != 'EvAudit')
gain = (best_baseline_aupc - safe_aupc) / best_baseline_aupc

markers = {'EvAudit': 'o', 'Diffusion ensemble': 's', 'SelectiveNet': '^', 'CRC wrapper': 'D'}
linestyles = {'EvAudit': '-', 'Diffusion ensemble': '--', 'SelectiveNet': '-.', 'CRC wrapper': ':'}
plt.figure(figsize=(4.8, 4.0), dpi=220)
for method in ['EvAudit', 'Diffusion ensemble', 'SelectiveNet', 'CRC wrapper']:
    x, y, sd = curves[method]
    plt.plot(x, y, marker=markers[method], linestyle=linestyles[method], linewidth=2, label=method)
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    sa = np.asarray(sd, dtype=float)
    plt.fill_between(xa, ya - sa, ya + sa, alpha=0.10 if method == 'EvAudit' else 0.045, linewidth=0)
plt.scatter([0.52], [0.081], s=64, facecolors='white', edgecolors='black', linewidths=1.2, zorder=5)
plt.xlabel('Visible spatial coverage')
plt.ylabel('FAR')
plt.xlim(0.38, 0.66)
plt.ylim(0.055, 0.25)
plt.grid(True, alpha=0.28)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(PDF_OUT, metadata={'CreationDate': None, 'ModDate': None})
plt.savefig(PNG_OUT, dpi=300)
print(f'figure2_pareto_area_reduction={gain:.4f}')
