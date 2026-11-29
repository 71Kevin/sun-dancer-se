"""(round 9) The straps sewn on the cups: for the strap vertices over a cup, the distance to their nearest cup vertex
at rest and under body samples (the player's body, every breast slider alone at +1 and -1, all breast sliders at +1):
the change is how far the strap would lift off (or sink into) the cup. Also the bone weights on both sides."""
import json
import os
import sys

import numpy as np

P = r'C:\Modding\_projects\sun-dancer-se-1.1'
sys.path.insert(0, os.path.join(P, 'tools', 'lib'))
import mk_bs  # noqa
import mk_geom  # noqa
import mk_nif  # noqa

SD = sys.argv[1]
morphs = json.load(open(sys.argv[2]))
player = {}
for s, kv in morphs.items():
    if s.startswith('XPMSE') or s == 'obody_processed':
        continue
    player[s] = player.get(s, 0.0) + sum(kv.values())


def load(stem):
    nif = mk_nif.NifFile(os.path.join(SD, stem + '.nif'))
    osd = mk_bs.read_osd(os.path.join(SD, stem + '.osd'))
    out = {}
    for s in nif.shapes:
        sh = mk_nif.read_shape(s)
        out[sh['name']] = sh
    names = sorted(out, key=len, reverse=True)
    for k, d in osd.items():
        for n in names:
            if k.startswith(n):
                out[n].setdefault('diffs', {})[k[len(n):]] = d
                break
    return out


def morph(sh, vals):
    v = np.array(sh['v'], dtype=np.float64)
    for s, (idx, d) in sh.get('diffs', {}).items():
        x = vals.get(s, 0.0)
        if x:
            v[idx] += d * x
    return v


for stem, cup_shape in (('Wrap', 'Wrap'), ('SheerWrap', 'WrapSheer')):
    pr = load(stem)
    st = pr['WrapStraps']
    cs = pr[cup_shape]
    sv, cv = np.asarray(st['v']), np.asarray(cs['v'])
    breast = sorted({s for s in cs.get('diffs', {}) if 'reast' in s and 'Nipple' not in s and 'Areola' not in s})
    samples = [('rest', {}), ('player w0', dict(player)), ('player w100', dict(player, SkinnyMorph=0.0)),
               ('all breast sliders +1', {s: 1.0 for s in breast})]
    samples += [('%s %+d' % (s, x), {s: float(x)}) for s in breast for x in (1, -1)]
    # strap vertices lying over the cup: within 0.2 of the cup surface at rest (the strap's underside)
    d0 = np.array([np.linalg.norm(cv - p, axis=1).min() for p in sv])
    near = np.nonzero(d0 < 0.12)[0]
    pair = np.array([np.argmin(np.linalg.norm(cv - sv[i], axis=1)) for i in near])
    print('== %s: %d strap verts over the cups (of %d); rest distance %.3f..%.3f' % (stem, len(near), len(sv),
                                                                                    d0[near].min(), d0[near].max()))
    w_s = np.asarray(st['w'])[near]
    w_c = np.asarray(cs['w'])[pair]
    bs, bc = st['bones'], cs['bones']
    diff = 0.0
    for i in range(len(near)):
        a = dict(zip(bs, w_s[i]))
        b = dict(zip(bc, w_c[i]))
        diff = max(diff, max(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)))
    print('   largest weight difference strap vs cup vertex under it: %.3f' % diff)
    worst = []
    for name, vals in samples:
        a = morph(st, vals)[near]
        b = morph(cs, vals)[pair]
        ch = np.linalg.norm(a - b, axis=1) - np.linalg.norm(sv[near] - cv[pair], axis=1)
        worst.append((np.abs(ch).max(), name))
        if name == 'player w0':
            o = np.argsort(-np.abs(ch))[:6]
            for i in o:
                print('      v%d at %s rest d %.3f change %+.3f; strap moved %s cup moved %s' % (near[i], np.round(sv[near[i]], 2), d0[near[i]], ch[i], np.round(a[i] - sv[near[i]], 2), np.round(b[i] - cv[pair[i]], 2)))
        if name in ('rest', 'player w0', 'player w100', 'all breast sliders +1'):
            print('   %-28s change of strap-cup distance: max %+.3f, min %+.3f' % (name, ch.max(), ch.min()))
    worst.sort(reverse=True)
    print('   worst of %d samples: %s' % (len(samples), ', '.join('%s %.3f' % (n, d) for d, n in worst[:4])))
