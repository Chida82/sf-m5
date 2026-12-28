# summary.py <out folder of measure.sh>: the mean of every row, and whether all the texts are the same
import glob, hashlib, os, re, sys
from collections import defaultdict
O = sys.argv[1]; v = defaultdict(lambda: defaultdict(list)); texts = defaultdict(set)
for p in sorted(glob.glob(O + '/sweep_*.csv')):
    _, model, who, _ = os.path.basename(p)[:-4].split('_')
    for l in open(p).read().split('\n')[1:]:
        if l: c = l.split(','); v['sweep %s %5s' % (model, c[0])][who].append(float(c[2]))
for p in sorted(glob.glob(O + '/cli_*.err')):
    key, who = re.match(r'cli_(.*)_(ds4|sf|one|two)_\d', os.path.basename(p)).groups()
    s = open(p, errors='replace').read(); m = re.findall(r'prefill: ([\d.]+) t/s, generation: ([\d.]+) t/s', s)
    if not m: continue
    v[f'cli {key} prefill'][who].append(float(m[-1][0])); v[f'cli {key} answer'][who].append(float(m[-1][1]))
    v[f'cli {key} tokens'][who].append(float(re.findall(r'processing (\d+) input tokens', s)[-1]))
    texts['cli ' + key].add(hashlib.md5(open(p[:-4] + '.txt', 'rb').read()).hexdigest())
for p in sorted(glob.glob(O + '/chat_*.txt')):
    who, s = os.path.basename(p).split('_')[1], open(p).read(); texts['chat flash'].add(s.split()[0])
    turns = [tuple(map(float, t.split(':'))) for t in re.findall(r'\d+:\d+', s)]
    for name, some in (('1 first', turns[:1]), ('2 to 300', [t for t in turns if t[0] < 300]), ('3 to 600', [t for t in turns if 300 < t[0] < 600]),
                       ('4 from 1000', [t for t in turns[1:] if t[0] > 1000])):
        v['chat flash ' + name][who].append(sum(n for n, _ in some) / sum(n / speed for n, speed in some))
    v['chat flash answers'][who].append(float(s.split('answers ')[1]))
mean = lambda x: sum(x) / len(x)
for k in sorted(v):
    for a, b in (('ds4', 'sf'), ('one', 'two')):
        x, y = v[k][a], v[k][b]
        if x and y: print('%-28s %s%8.1f  %-3s%8.1f  %+7.1f%%   %s runs %s  %s runs %s' % (k, a, mean(x), b, mean(y), 100 * (mean(y) / mean(x) - 1),
                          a, ' '.join('%.1f' % n for n in x), b, ' '.join('%.1f' % n for n in y)))
for k in sorted(texts): print('text %-24s distinct texts across all runs: %d' % (k, len(texts[k])))
