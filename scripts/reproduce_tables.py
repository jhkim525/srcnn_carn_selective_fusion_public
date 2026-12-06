"""Regenerate numerical tables and the lowest-decile illustration from archived errors."""
from collections import defaultdict
from csv import DictReader, writer
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata

from Analyze_Archived_SSE import analyze

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
FINAL = EVIDENCE / 'outputs' / 'final_stability_v1'
OUTPUT = ROOT / 'generated'
OUTPUT.mkdir(exist_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(name, fields, rows):
    with (OUTPUT / name).open('w', encoding='utf-8', newline='') as file:
        csv_writer = writer(file)
        csv_writer.writerow(fields)
        csv_writer.writerows(rows)


with ZipFile(EVIDENCE / 'final_evidence.zip') as archive:
    convex = {mask: analyze(archive, mask) for mask in ('006', '096')}
summary = read_json(FINAL / 'summary.json')
scores = {}
for mask in ('6', '96'):
    records = summary['masks'][mask]['images']
    assert [record['image_id'] for record in records] == summary['image_ids']
    scores[mask] = {name: np.array([record['psnr_db'][name] for record in records])
                    for name in records[0]['psnr_db']}
    oracle_rows = convex[mask.zfill(3)]['rows']
    assert [row['image'] for row in oracle_rows] == summary['image_ids']
    scores[mask]['convex32'] = scores[mask]['carn'] + [row['convex32'] for row in oracle_rows]

methods = [
    ('Bicubic', 'bicubic'), ('SRCNN', 'srcnn'), ('CARN', 'carn'),
    ('Equal blend', 'equal_blend'), ('Fixed blend (3:97)', 'fixed_blend'),
    ('Image Sobel', 'image_rule'), ('LR32 Sobel', 'patch_rule'),
    ('Image binary oracle', 'image_oracle'), ('LR32 binary oracle', 'patch_oracle'),
    ('LR32 convex oracle', 'convex32'),
]
table_two = [(label, scores['6'][key].mean(), (scores['6'][key] - scores['6']['carn']).mean(),
              scores['96'][key].mean()) for label, key in methods]
write_csv('table_ii.csv', ['Method', '6 px (dB)', '6 px gain (dB)', '96 px (dB)'],
          [(label, *[f'{v:.6f}' for v in values]) for label, *values in table_two])
archived = read_json(FINAL / 'paired_statistics.json')['masks']['6']['comparisons']
draws = np.random.default_rng(20261123).integers(0, 60, size=(10000, 60))
pairs = [('srcnn', 'bicubic'), ('fixed_blend', 'carn'), ('patch_rule', 'carn'),
         ('patch_rule', 'fixed_blend'), ('patch_rule', 'image_rule'), ('patch_oracle', 'carn')]
table_three = []
for left, right in pairs:
    values = scores['6'][left] - scores['6'][right]
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    ref = archived[f'{left}_minus_{right}']
    np.testing.assert_allclose([values.mean(), lo, hi],
                               [ref['mean_delta_db'], *ref['ci95_percentile_db']], atol=1e-12)
    table_three.append((left, right, f'{values.mean():.6f}', f'{lo:.6f}', f'{hi:.6f}'))
write_csv('table_iii.csv', ['Method', 'Baseline', 'Mean difference (dB)', '95% CI low', '95% CI high'],
          table_three)

with ZipFile(EVIDENCE / 'Sobel_Error_Association_Results.zip') as archive:
    rows = list(DictReader(archive.read('patches.csv').decode().splitlines()))
    sobel_summary = json.loads(archive.read('summary.json'))
groups = defaultdict(list)
sse = defaultdict(lambda: np.zeros(2))
cutoff = np.quantile([float(row['sobel']) for row in rows], .1)
count = 0
for row in rows:
    g, srcnn, carn = (float(row[key]) for key in ('sobel', 'srcnn_sse', 'carn_sse'))
    delta = srcnn - carn
    n = int(row['valid_pixels'])
    groups[row['image_id']].append((g, delta / n, delta / (srcnn + carn) if srcnn + carn else 0))
    sse[row['image_id']][0] += carn
    if g <= cutoff:
        sse[row['image_id']][1] += delta
        count += 1
assert list(groups) == summary['image_ids'] and len(rows) == 10736 and count == 1074
per_image = {image: -10 * np.log10(1 + delta / baseline)
             for image, (baseline, delta) in sse.items()}
lowest_decile_results = {
    'patches_selected': count,
    'net_pooled_sse_change': sum(delta for _, delta in sse.values()),
    'mean_image_ypsnr_change_db': float(np.mean(list(per_image.values()))),
}
(OUTPUT / 'lowest_decile.json').write_text(json.dumps(lowest_decile_results, indent=2) + '\n',
                                          encoding='utf-8')


def correlate(values):
    ranks = rankdata(values, axis=0)
    return np.array([np.corrcoef(values, rowvar=False)[0, 1:],
                     np.corrcoef(ranks, rowvar=False)[0, 1:]])


blocks = list(map(np.asarray, groups.values()))
point = correlate(np.concatenate(blocks))
rng = np.random.default_rng(20261201)
bootstrap = np.array([correlate(np.concatenate([blocks[i] for i in rng.integers(60, size=60)]))
                      for _ in range(2000)])
bounds = np.percentile(bootstrap, [2.5, 97.5], axis=0)
table_four = []
for j, metric in enumerate(('mse_difference', 'normalized_sse_difference')):
    for i, coefficient in enumerate(('pearson', 'spearman')):
        expected = sobel_summary['correlations'][metric]
        result = [point[i, j], *bounds[:, i, j]]
        np.testing.assert_allclose(result, [expected[coefficient], *expected[f'{coefficient}_95ci']],
                                   atol=1e-10)
        table_four.append((metric, coefficient, *[f'{v:.6f}' for v in result]))
write_csv('table_iv.csv', ['Error difference', 'Coefficient', 'Estimate', '95% CI low', '95% CI high'],
          table_four)
print('Reproduced Tables II–IV and the lowest-decile comparison.')
