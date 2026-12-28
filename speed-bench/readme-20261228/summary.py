# summary.py <out folder of measure.sh>: the mean of every row, and whether all the texts are the same
import glob, os, re, sys
from collections import defaultdict
O = sys.argv[1]; v = defaultdict(lambda: defaultdict(list)); txt = defaultdict(set)
for p in sorted(glob.glob(O + '/sweep_*.csv')):
    _, model, who, _ = os.path.basename(p)[:-4].split('_')
    for l in open(p).read().split('\n')[1:]:
        if l: c = l.split(','); v[f'sweep {model} {c[0]}'][who].append(float(c[2]))
for p in sorted(glob.glob(O + '/cli_*.err')):
    b = os.path.basename(p)[4:-4]; model, rest = b.split('_', 1); key, who, _ = re.match(r'(.*)_(ds4|sf|one|two)_(\d)$', rest).groups()
    s = open(p, errors='replace').read(); m = re.findall(r'prefill: ([\d.]+) t/s, generation: ([\d.]+) t/s', s); n = re.findall(r'processing (\d+) input tokens', s)
    if not m: continue
    v[f'cli {model}_{key} prefill'][who].append(float(m[-1][0])); v[f'cli {model}_{key} gen'][who].append(float(m[-1][1]))
    if n: v[f'cli {model}_{key} tokens'][who].append(float(n[-1]))
    import hashlib; txt[f'{model}_{key}'].add(hashlib.md5(open(p[:-4] + '.txt', 'rb').read()).hexdigest())
mean = lambda x: sum(x) / len(x)
def key(k):
    m = re.match(r'(\w+) (\w+) (\d+)$', k); return (0, m[2], int(m[3])) if m else (1, k, 0)
for k in sorted(v, key=key):
    a, b = ('ds4', 'sf') if 'nano' in k else ('one', 'two'); r = v[k]
    if not r[a] or not r[b]: print('%-30s %s' % (k, dict(r))); continue
    print('%-30s %-4s%8.1f  %-4s%8.1f  %+7.1f%%   %s runs %s  %s runs %s' % (k, a, mean(r[a]), b, mean(r[b]), 100 * (mean(r[b]) / mean(r[a]) - 1),
          a, ' '.join('%.1f' % x for x in r[a]), b, ' '.join('%.1f' % x for x in r[b])))
for k in sorted(txt): print('text %-24s distinct texts across all runs: %d' % (k, len(txt[k])))
