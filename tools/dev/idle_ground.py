"""Height of the player's feet over the ground (the actor's root, z = 0) in the idles the player can stand in:
barefoot (UBE feet, game NIF + OBody morphs) and with the Sandals (game NIF + morphs + SDTA lift), per foot,
over the frames of each animation. Linear blend skinning as in tools/clip_test.Poser."""
import glob
import json
import os
import sys

import numpy as np

P = r'C:\Modding\_projects\sun-dancer-se-1.1'
sys.path.insert(0, os.path.join(P, 'tools', 'lib'))
import hkx_anim as H  # noqa
import mk_bs  # noqa
import mk_nif  # noqa

M = r'C:\Modding\TrueNorth\mods'
BS = os.path.join(M, '[NoDelete] Tinesh - BodySlide Output UBE')
PG = os.path.join(M, '[NoDelete] Tinesh - PG Patcher Output')
OAR = r'meshes\actors\character\animations\OpenAnimationReplacer'
morphs = json.load(open(sys.argv[1]))
LIFT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
vals = {}
for s, kv in morphs.items():
    if s.startswith('XPMSE') or s == 'obody_processed':
        continue
    vals[s] = vals.get(s, 0.0) + sum(kv.values())
vals.pop('SkinnyMorph', None)


def load(nif_path, tri_path, shape):
    nif = mk_nif.NifFile(nif_path)
    tri = dict((n, dict(m)) for n, m in mk_bs.read_tri(tri_path))
    for s in nif.shapes:
        if s.name != shape:
            continue
        sh = mk_nif.read_shape(s)
        v = np.array(sh['v'], dtype=np.float64)
        for mname, (idx, d) in tri.get(shape, {}).items():
            if vals.get(mname):
                v[idx] += d * vals[mname]
        return v, list(sh['bones']), np.asarray(sh['w'])


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


sk = H.Skeleton(os.path.join(P, 'cache', 'refs', 'anims', 'skeleton_female.hkx'))
ref = H.world_pose(sk, [], None)
# RaceMenu node transforms of the player (co-save, XPMSE RMX leg sliders): CME offsets between animated bones, in the
# parent bone's frame: CME Body (COM -> Pelvis) z +5 +5, CME Thigh (Thigh -> Calf) z +5, CME Calf (Calf -> Foot) z +5
LEGS = float(os.environ.get('LEGS', '1'))
NPC_SCALE = float(os.environ.get('NPC_SCALE', '0.95'))
CME = {'NPC Pelvis [Pelv]': (0, 0, 10.0), 'NPC L Calf [LClf]': (0, 0, 5.0), 'NPC R Calf [RClf]': (0, 0, 5.0),
       'NPC L Foot [Lft ]': (0, 0, 5.0), 'NPC R Foot [Rft ]': (0, 0, 5.0)}
CME_I = {sk.index[k]: np.array(v) * LEGS for k, v in CME.items()}


def world_pose_cme(anim_pose, track_to_bone):
    n = len(sk.names)
    local = list(sk.ref)
    for ti, tr in enumerate(anim_pose):
        b = track_to_bone[ti] if track_to_bone else ti
        if 0 <= b < n:
            local[b] = tr
    world = [None] * n
    for i in range(n):
        t, q, s = local[i]
        p = sk.parents[i]
        if p < 0:
            world[i] = (tuple(t), tuple(q))
        else:
            pt, pq = world[p]
            tt = np.array(t, dtype=np.float64) + CME_I.get(i, 0.0)
            r = H.qrot(pq, tuple(tt))
            world[i] = ((pt[0] + r[0], pt[1] + r[1], pt[2] + r[2]), H.qnorm(H.qmul(pq, q)))
    return world


def bone(b):
    if b in sk.index:
        return b
    return 'NPC Pelvis [Pelv]'


def skin(v, bones, w, pw):
    out = np.zeros_like(v)
    tot = np.zeros(len(v))
    for j, b in enumerate(bones):
        sel = w[:, j] > 0
        if not sel.any():
            continue
        bi = sk.index[bone(b)]
        pp, pq = pw[bi]
        rp, rq = ref[bi]
        R = qmat(pq) @ qmat(rq).T
        t = np.array(pp) - R @ np.array(rp)
        out[sel] += w[sel, j, None] * (v[sel] @ R.T + t)
        tot[sel] += w[sel, j]
    tot[tot == 0] = 1
    return out / tot[:, None]


feet = load(os.path.join(BS, r'meshes\!UBE\Feet\femalefeet_tangent_0.nif'), os.path.join(BS, r'meshes\!UBE\Feet\femalefeet_tangent.tri'), 'Feet')
sand = load(os.path.join(PG, r'meshes\!UBE\Tinesh\SunDancer\sandals_0.nif'), os.path.join(BS, r'meshes\!UBE\Tinesh\SunDancer\sandals.tri'), 'Sandals')
anims = []
for pat in [r'[[]NoDelete[]] Gulan0 - Idles (OAR, static poses)\%s\Gulan0-Idle action\Idle action\female\_variants_mt_idle\*.hkx',
            r'[[]NoDelete[]] Gulan0 - Female Movement (CATA)\%s\CATA\*\female\mt_idle.hkx',
            r'Vanargand Animations II - Female Idle Walk And Run cata\%s\CATA\*\female\mt_idle.hkx',
            r'Leviathan Animations II - Female Idle Walk And Run cata\%s\CATA\*\female\mt_idle.hkx']:
    anims += sorted(glob.glob(os.path.join(M, pat % OAR)))
vanilla = os.path.join(P, 'cache', 'refs', 'anims', 'mt_idle_vanilla.hkx')
if os.path.exists(vanilla):
    anims.append(vanilla)
rows = []
for a in anims:
    try:
        an = H.Animation(a)
    except Exception as e:
        print('skip', a, e)
        continue
    nf = an.nframes
    fr = np.linspace(0, nf - 1, min(nf, 24))
    bare_l, bare_r, shod_l, shod_r = [], [], [], []
    for f in fr:
        pw = world_pose_cme(an.pose(f), an.track_to_bone)
        # the NPC node's scale (RaceMenu height) about the root; the lift is added to the NPC node's position
        pf = skin(*feet, pw) * NPC_SCALE
        ps = skin(*sand, pw) * NPC_SCALE
        bare_l.append(pf[feet[0][:, 0] < 0, 2].min())
        bare_r.append(pf[feet[0][:, 0] > 0, 2].min())
        shod_l.append(ps[sand[0][:, 0] < 0, 2].min() + LIFT)
        shod_r.append(ps[sand[0][:, 0] > 0, 2].min() + LIFT)
    bl, br, sl, sr = map(np.array, (bare_l, bare_r, shod_l, shod_r))
    support_bare = np.minimum(bl, br)      # the lower foot carries the weight
    support_shod = np.minimum(sl, sr)
    name = a.split('mods\\')[-1].split('\\')[0][:32] + ' ' + os.path.basename(a)
    rows.append((name, support_bare.mean(), support_bare.min(), support_bare.max(), support_shod.mean(),
                 support_shod.min(), support_shod.max()))
    print('%-58s bare support %+.2f [%+.2f..%+.2f] | shod %+.2f [%+.2f..%+.2f]' % rows[-1], flush=True)
r = np.array([x[1:] for x in rows])
print('ALL: bare support mean %+.2f, shod %+.2f (lift %.2f)' % (r[:, 0].mean(), r[:, 3].mean(), LIFT))
