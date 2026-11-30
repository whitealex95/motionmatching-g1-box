"""Port of lmm-g1-box's LMMBackend, loadLMM and netsBytes (web/js/mm/controller.js, v5.2temp): Learned Motion Matching.

Per controller ('loco', 'box') a Projector in place of the search, a Stepper in place of the next frame and a
Decompressor in place of the Animation Database (lmm.h of orangeduck/Motion-Matching). There is no frame index. What
the exact search reads from the index of the playing frame, the Decompressor gives as extra outputs: flags, the labels
of the page's tools/export_lmm_labels.mjs. The features are normalized as in training (offset, scale of nets.json), and
the weights of a query are those of training.

The Decompressor of the Box controller also gives the clock, the time to the grasp or the release, and it does not
see the hold state of the features. That state is set from the clock (hold_from_clock).

The Projector and the Stepper do not know the height the box stands at. The Decompressor of the Box controller takes
it and the palm shift as inputs, the conditioning (cond of nets.json), and gives the pose solved for them, with the
lift: how much higher the pelvis is than in the data. scene is what Sim.sync_pick_motion knows of them.

The two controllers have a set of networks each, or one set for both (load_lmm). An input of a network has the
features of the controller at their places among the total features of the set, then the latent variables, then as
much of the conditioning as the network takes (ncond of nets.json): for one set for both, which controller plays.
The places are a block (at) or a list (index of nets.json). A feature of the controller stands there as
value * gain + shift, which is the value itself but in a set with one normalization of the features that both
controllers have.

A set with the goal in every frame (goal of nets.json): every frame has all features of the set, the trajectory and
the carry flag of Locomotion and the goal, the 8 values that only the Box controller has in the other sets. Both
controllers read and write the same places, no network takes which controller plays, and one Projector answers every
query with the nearest frame of both Matching Databases. Which of the two the frame is from is an extra output of the
Decompressor (kind), and that is the controller that plays (active). So a query with a goal asks for no controller:
the answer says whether the Box controller takes over.

A set whose Projector reads a range scan (scan of nets.json): the scan of mm_g1.scan, 120 rays around the root, goes
through an encoder (ScanEncoder of nnet.py), and its code is the last part of the input of the Projector. set_scan
gives the scan before a search. The Stepper and the Decompressor do not read it.

Values are float32 where the page has a Float32Array, and every sum is in float64 in the page's order."""
import copy
import math
import os

import numpy as np

from .database import NDOF, Pose, read_json
from .mathq import add, qfrom_scaled_angle_axis, qfrom_xform_xy, qid, qmul, qmul_vec, qnorm, scale
from .nnet import NNet, ScanEncoder

NETS = ('decompressor', 'stepper', 'projector')


def _or(v, d):
    """v ?? d of JS."""
    return d if v is None else v


def _sq_dist(a, b, n):
    """The page's running sum of (a[i] - b[i]) ** 2 over the first n values."""
    c = 0.0
    for x, y in zip(a[:n].astype(np.float64).tolist(), b[:n].astype(np.float64).tolist()):
        c += (x - y) ** 2
    return c


class LMMBackend:
    kind = 'lmm'

    def __init__(self, cfg, nets, exact=True):
        """nets: {loco, box}, each {cfg (nets.json), decompressor, stepper, projector} (load_lmm). exact False: the
        networks as one matrix product a layer, which differs from the page's sums in the last bits."""
        self.cfg = cfg
        self.nets = nets
        self.exact = exact
        self.db = {}
        self.ctrl = {}
        for name in ('loco', 'box'):
            c = nets[name]['cfg']
            n = c['nfeatures']
            index = c.get('index')
            gain, shift = c.get('gain'), c.get('shift')
            self.ctrl[name] = {
                'nfeatures': n, 'offset': np.asarray(c['offset'], np.float32), 'scale': np.asarray(c['scale'], np.float32),
                'index': np.asarray(index if index is not None else np.arange(n) + _or(c.get('at'), 0), np.int64),  # (n,)
                'gain': np.asarray(gain if gain is not None else np.ones(n), np.float32).astype(np.float64),       # (n,)
                'shift': np.asarray(shift if shift is not None else np.zeros(n), np.float32).astype(np.float64),   # (n,)
                'total': _or(c.get('total'), n), 'cond': _or(c.get('cond'), []), 'ncond': _or(c.get('ncond'), {})}
        self.scene = {'supports': {'pick': 0, 'place': 0}, 'palms': {'pick': 0, 'place': 0}, 'bend': None}
        self.lift = 0.0
        box = nets['box']['cfg']
        self.nlatent = box['nlatent']
        self.labels = box['labels']
        self.first = box['pose']['labels'][0]
        self.hold = box['hold']
        # What the Decompressor does not see: the hold state, and in a set with the goal in every frame also the carry
        # flag, which a frame of the Box Matching Database has as a copy of its hold state.
        self.unseen = [*self.hold['dims'], *_or(self.hold.get('carry'), [])]
        self.goal = box.get('goal')
        self.scan = box.get('scan')
        self.scanValues = np.zeros(self.scan['rays'], np.float32) if self.scan else None  # (rays,)
        self.scanNear = False
        self.scanCode = None
        self.afterFrames = 0
        self.active = 'loco'
        self.loco = None
        self.edits = None
        self.features = np.zeros(self.ctrl['loco']['nfeatures'], np.float32)  # (nfeatures of the active controller,)
        self.latent = np.zeros(self.nlatent, np.float32)                      # (nlatent,)
        self.flags = self.no_flags()

    def evaluate(self, name, net, inp):
        n = self.nets[name][net]
        return n.evaluate(inp) if self.exact else n.evaluate_fast(inp)

    def no_flags(self):
        return {k: False for k in self.labels}

    def normalize(self, name, query):
        c = self.ctrl[name]
        n = c['nfeatures']
        return ((np.asarray(query)[:n].astype(np.float64) - c['offset']) / c['scale']).astype(np.float32)

    def denormalize(self, name, x):
        c = self.ctrl[name]
        n = c['nfeatures']
        return (np.asarray(x)[:n].astype(np.float64) * c['scale'] + c['offset']).astype(np.float32)

    def play_cost(self, name, qn, gain=None):
        if self.active is None or (name != self.active and not self.goal):
            return None
        return math.sqrt(_sq_dist(qn, self.features, len(self.features)))

    def scenebot_stances(self):
        return self.nets['box']['cfg'].get('stances')

    def edit_lift(self):
        return self.lift if self.active == 'box' else 0.0

    def cond_of(self, name, x, net='decompressor'):
        """The conditioning of a network of a controller for features x: fixed values, and for the Decompressor of the
        Box controller the height and the palm shift of the bend that plays, or else of the clip of x (its tag), as
        PickMotion.sync gives the exact search its edits. Each is brought to [-1, 1] over the range the Decompressor
        learned."""
        c = self.ctrl[name]
        every = c['cond']
        as_ = None
        out = []
        for e in every[:_or(c['ncond'].get(net), len(every))]:
            if e.get('name') is None:
                out.append(e['value'])
                continue
            if as_ is None:
                as_ = self.scene['bend'] or ('pick' if self.tag_index(x) == 0 else 'place')
            v = self.scene['supports'][as_] if e['name'] == 'support' else self.scene['palms'][as_]
            out.append(min(1, max(-1, (v - e['offset']) / e['scale'])))
        return out

    def pack(self, name, net, x, z=None):
        """The input of a network: features x, latent variables z (or None) and its conditioning. The Projector of a
        set with a range scan gets the code of the scan after them."""
        c, cond = self.ctrl[name], self.cond_of(name, x, net)
        nz = len(z) if z is not None else 0
        code = self.scan_code() if net == 'projector' and self.scan else None
        n = c['nfeatures']
        inp = np.zeros(c['total'] + nz + len(cond) + (len(code) if code is not None else 0), np.float32)
        inp[c['index']] = np.asarray(x)[:n].astype(np.float64) * c['gain'] + c['shift']
        if z is not None:
            inp[c['total']:c['total'] + nz] = z
        inp[c['total'] + nz:c['total'] + nz + len(cond)] = cond
        if code is not None:
            inp[c['total'] + nz + len(cond):] = code
        return inp

    def set_scan(self, values):
        """values: the range scan at the root now (range_scan of mm_g1.scan). scanNear: a ray ends on an obstacle."""
        values = np.asarray(values, np.float32)
        if self.scanCode is not None and np.array_equal(values, self.scanValues):
            return
        self.scanValues[:] = values
        self.scanNear = bool((self.scanValues > 0).any())
        self.scanCode = None

    def scan_code(self):
        """The code of the scan (the encoder's output), made once a scan."""
        if self.scanCode is None:
            e = self.nets['box']['scanEncoder']
            self.scanCode = e.evaluate(self.scanValues) if self.exact else e.evaluate_fast(self.scanValues)
        return self.scanCode

    def current_features(self):
        return self.features

    def end_of_anim(self):
        """The Stepper has no end of a clip. The Decompressor's end label stands for it. At the end of a clip the pose
        stands still and the Stepper does not reach that label, so the frames played past the event are counted as
        well (frames_after_event of the page's lmm/export_nets.py)."""
        if self.active == 'loco':
            return False
        return bool(self.flags['end']
                    or self.afterFrames >= self.nets['box']['cfg']['frames_after_event'][self.tag_index(self.features)])

    def tag_index(self, x):
        """0 for Box features with the pick tag, 1 with the place tag."""
        h, c = self.hold, self.ctrl['box']
        a, b = h['tag']
        va = float(x[a]) * float(c['scale'][a]) + float(c['offset'][a])
        vb = float(x[b]) * float(c['scale'][b]) + float(c['offset'][b])
        return 0 if va > vb else 1

    def match(self, name, qn, transition_cost=0.0, take=False):
        """projector_evaluate of lmm.h: the projection of the query is taken only when its cost is lower than that of
        the playing features. qn: the normalized query. take: the projection is taken at any cost."""
        c = self.ctrl[name]
        n, total = c['nfeatures'], c['total']
        out = self.evaluate(name, 'projector', self.pack(name, 'projector', qn))
        features = ((out[c['index']].astype(np.float64) - c['shift']) / c['gain']).astype(np.float32)  # (n,)
        cost = _sq_dist(qn, features, n)
        cur = self.play_cost(name, qn)
        # A Projector with a range scan answers with a frame that goes around what the scan sees, which is farther
        # from the query than the frame that walks on. So while Locomotion plays and a ray ends on an obstacle, its
        # answer is taken at every search, as the runtime of the source does.
        around = bool(self.scan) and self.scanNear and self.active == 'loco'
        if cur is not None and not around and not take and cost + transition_cost >= cur * cur:
            return self.stay(name, qn)
        latent = out[total:total + self.nlatent].copy()
        return {'name': self.kind_of(features, latent) if self.goal else name, 'features': features, 'latent': latent,
                'cost': math.sqrt(cost), 'same': False}

    def stay(self, name, qn):
        """The playing features as a match, for a search that may jump to no frame."""
        return {'name': self.active if self.goal else name, 'features': self.features, 'latent': self.latent,
                'cost': self.play_cost(name, qn), 'same': True}

    def kind_of(self, features, latent):
        """A set with the goal in every frame: the Matching Database that the frame of features and latent variables
        is from, 'box' or 'loco', by the kind output of the Decompressor. It is read with the conditioning of
        Locomotion."""
        inp = self.pack('loco', 'decompressor', features, latent)
        inp[self.unseen] = 0
        o = self.evaluate('box', 'decompressor', inp)
        return 'box' if float(o[self.nets['box']['cfg']['pose']['kind'][0]]) > 0.5 else 'loco'

    def commit(self, m):
        self.active = m['name']
        self.features = np.array(m['features'], np.float32)
        self.latent = np.array(m['latent'], np.float32)
        if not m.get('flags'):
            self.match_pose(m, [0.0, 0.0, 0.0], qid(), 0.0)
        self.flags = m['flags']
        self.lift = _or(m.get('lift'), 0.0)
        if m['name'] == 'box':
            self.hold_from_clock(self.features, m['clock'])
        if not m['same']:
            self.afterFrames = 0

    def match_pose(self, m, root_pos, root_rot, dt, speed=1.0):
        p = self.decode(m['name'], m['features'], m['latent'], root_pos, root_rot, dt)
        m['flags'] = p.flags
        m['clock'] = p.clock
        m['lift'] = p.lift
        return p

    def hold_from_clock(self, x, clock):
        """The hold state [1 - soft, soft] of Box features x, from the clock: hold_rule of the page's lmm/common.py."""
        h, c = self.hold, self.ctrl['box']
        sign = h['sign'][self.tag_index(x)]
        soft = min(1, max(0, 0.5 + sign * (clock * h['clock_frames'] + 0.5) / (2 * h['ramp'])))
        for d0, d1 in ([h['dims'], h['carry']] if h.get('carry') else [h['dims']]):
            x[d0] = (1 - soft - float(c['offset'][d0])) / float(c['scale'][d0])
            x[d1] = (soft - float(c['offset'][d1])) / float(c['scale'][d1])

    def step(self, dt):
        self.advance(self.active, self.features, self.latent, dt)

    def advance(self, name, x, z, dt):
        c = self.ctrl[name]
        total, n = c['total'], len(x)
        out = self.evaluate(name, 'stepper', self.pack(name, 'stepper', x, z)).astype(np.float64)
        x[:] = x.astype(np.float64) + dt * out[c['index'][:n]] / c['gain'][:n]
        z[:] = z.astype(np.float64) + dt * out[total:total + self.nlatent]

    def rise_to(self, m, hipz, dt, limit=240):
        """A match in the rise of a clip, played on with the Stepper until its pelvis is as high as hipz, both as the
        data has them (without the lift). The Projector gives a rise near its lowest frame, since the features do not
        tell how far the robot is bent. So a bend that is cancelled half way down rises from the height it is at."""
        x, z = np.array(m['features'], np.float32), np.array(m['latent'], np.float32)
        for _ in range(limit):
            p = self.decode(m['name'], x, z, [0.0, 0.0, 0.0], qid(), 0.0)
            self.hold_from_clock(x, p.clock)
            if p.hipPos[2] - p.lift >= hipz:
                break
            self.advance(m['name'], x, z, dt)
        return dict(m, features=x, latent=z, flags=None)

    def current_pose(self, root_pos, root_rot, dt, speed=1.0):
        p = self.decode(self.active, self.features, self.latent, root_pos, root_rot, dt)
        self.flags = p.flags
        self.lift = p.lift
        if self.active == 'box':
            self.hold_from_clock(self.features, p.clock)
        self.afterFrames = self.afterFrames + 1 if self.active == 'box' and p.flags['after'] else 0
        return p

    def decode(self, name, features, latent, root_pos, root_rot, dt):
        """The pose vector of the page's lmm/train_decompressor.py."""
        inp, pose = self.pack(name, 'decompressor', features, latent), self.nets['box']['cfg']['pose']
        if name == 'box' or self.goal:
            inp[self.ctrl['box']['index'][self.unseen]] = 0
        o = self.evaluate(name, 'decompressor', inp).astype(np.float64)  # (npose,)
        p = Pose()
        p.hipPos = o[0:3].tolist()
        p.hipRot = qfrom_xform_xy(o[3:9].tolist())
        p.hipVel = o[9:12].tolist()
        p.hipAng = o[12:15].tolist()
        p.joints = o[15:15 + NDOF].copy()
        p.jointVel = o[44:44 + NDOF].copy()
        p.rootVel = qmul_vec(root_rot, [float(o[73]), float(o[74]), 0.0])
        p.rootAng = qmul_vec(root_rot, [0.0, 0.0, float(o[78])])
        p.rootPos = add(root_pos, scale(p.rootVel, dt))
        p.rootRot = qnorm(qmul(qfrom_scaled_angle_axis(scale(p.rootAng, dt)), root_rot))
        p.contacts = [bool(o[79] > 0.5), bool(o[80] > 0.5)]
        p.held = float(o[81])
        p.boxPos = o[82:85].tolist()
        p.boxRot = qfrom_xform_xy(o[85:91].tolist())
        p.flags = self.no_flags() if name == 'loco' else {k: bool(o[self.first + i] > 0.5) for i, k in enumerate(self.labels)}
        p.clock = None if name == 'loco' else float(o[pose['clock'][0]])
        p.lift = float(o[pose['lift'][0]]) if name == 'box' and pose.get('lift') else 0.0
        if name == 'box':
            # A pick holds the box from its event on, a place up to it.
            p.flags['after'] = p.clock >= 0
            p.held = 1.0 if (self.tag_index(features) == 0) == p.flags['after'] else 0.0
        return p

    # ---- the replan's snapshot: what plays, never the networks ----

    def state(self):
        return (self.active, self.features.copy(), self.latent.copy(), dict(self.flags), self.lift, self.afterFrames,
                copy.deepcopy(self.scene))

    def set_state(self, s):
        active, features, latent, flags, self.lift, self.afterFrames, scene = s
        self.active, self.features, self.latent = active, features.copy(), latent.copy()
        self.flags, self.scene = dict(flags), copy.deepcopy(scene)


def load_lmm(box_dir, loco_dir=None):
    """The networks of the page's lmm/export_nets.py as LMMBackend takes them: {loco, box}, each {cfg, decompressor,
    stepper, projector}. box_dir has the networks of the Box controller and loco_dir those of Locomotion, or box_dir
    has one set for both (its nets.json has controllers), and the two entries share the three networks."""
    def read(folder):
        cfg = read_json(os.path.join(folder, 'nets.json'))
        out = dict({n: NNet(os.path.join(folder, cfg['files'][n])) for n in NETS}, cfg=cfg)
        if cfg.get('scan'):
            sc = cfg['scan']
            out['scanEncoder'] = ScanEncoder(os.path.join(folder, sc['file']), sc['layers'], sc['rays'])
        return out

    first = read(box_dir)
    if first['cfg'].get('controllers'):
        shared = {k: v for k, v in first['cfg'].items() if k != 'controllers'}
        return {name: dict(first, cfg=dict(shared, **first['cfg']['controllers'][name])) for name in ('loco', 'box')}
    if not loco_dir:
        raise ValueError(f'{box_dir}/nets.json has the networks of one controller')
    return {'box': first, 'loco': read(loco_dir)}


def nets_bytes(nets):
    """The size in bytes of the networks of load_lmm, each set once."""
    sets = {id(n['decompressor']): n['cfg']['sizes'] for n in nets.values()}
    return sum(x['float16_bytes'] for sizes in sets.values() for x in sizes.values())
