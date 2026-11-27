"""Runs mm_g1/pickmotion.py on the cases js_pickmotion.mjs dumped and compares the solved rows of the Animation
Database field by field against the page's.

Run: node tools/page_parity/js_pickmotion.mjs <lmm-g1-box> /tmp/jsout
     python tools/page_parity/check_pickmotion.py /tmp/jsout
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import mujoco  # noqa: E402

from mm_g1.database import DATA, MMBackend  # noqa: E402
from mm_g1.pickmotion import MANUAL, PickMotion, own_manual  # noqa: E402

GROUPS = [
    ('pelvis pos', ['hip_pos']),
    ('pelvis quat', ['hip_quat']),
    ('joints', ['joints']),
    ('box pos', ['box_pos']),
    ('box quat', ['box_quat']),
    ('pelvis vel', ['hip_vel']),
    ('pelvis ang vel', ['hip_ang']),
    ('joint vel', ['joint_vel']),
    ('root (untouched)', ['root_delta', 'root_vel', 'root_ang']),
    ('contacts, held', ['contacts', 'held']),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', help='the directory js_pickmotion.mjs wrote')
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.dir, 'info.json')))
    clips = meta['clips']
    W = meta['width']
    sizes = [(c['stop'] - c['start']) * W for c in clips]

    def read(name):
        v = np.fromfile(os.path.join(a.dir, name), dtype='<f4')
        out, o = [], 0
        for n in sizes:
            out.append(v[o:o + n].reshape(-1, W))
            o += n
        return out

    backend = MMBackend(variant=meta['folder'])
    pm = PickMotion(backend.cfg, backend, os.path.join(DATA, 'physics', 'scene.xml'),
                    os.path.join(DATA, 'physics', 'sonic.json'))
    pm.load_baked(backend.folder)
    baked = pm.baked
    print('pick and place solved ahead: page %d, python %d' % (meta['baked'], len(baked)))
    py_clips = [{k: c[k] for k in ('kind', 'row', 'mirror', 'start', 'stop', 'attach', 'release')} for c in pm.clips]
    print('MuJoCo: page (WASM) %s, python %s' % (meta['mujoco'], mujoco.__version__))
    print('node %s, variant %s' % (meta['node'], meta['variant']))
    print('clips match: %s' % (py_clips == clips))
    if py_clips != clips:
        print('  js %s\n  py %s' % (clips, py_clips))

    js_data = read('data.bin')
    for i, c in enumerate(clips):
        same = np.array_equal(js_data[i], pm.base[c['row']])
        print('data rows of clip %d (%s): byte-identical %s' % (c['row'], c['kind'], same))

    L = backend.cfg['pose_layout']
    worst = {}
    for case in meta['cases']:
        js = read(case['bin'])
        pm.restore()
        pm.settings['autoHeight'] = case['autoHeight']
        pm.settings['autoSize'] = case['autoSize']
        pm.manual = dict(MANUAL, grasp=[list(g) for g in MANUAL['grasp']])
        pm.manual.update(case['manual'] or {})
        pm.manualPlace = own_manual(case['manualPlace']) if case.get('manualPlace') else None
        if case.get('texts'):
            pm.set_manual(case['texts'], case['box'])
        pm.clear_cache()
        pm.solveMs = 0.0
        t0 = time.perf_counter()
        pm.baked = {} if case['solve'] else baked
        changed = pm.sync(case['supports'], case['box'], case.get('bend'), case['palms'])
        wall = (time.perf_counter() - t0) * 1000.0
        py = [np.array(backend.pose[c['start']:c['stop']]) for c in clips]

        print('\n=== %s  supports %s  palms %s  box %s  autoSize %s  manual %s  put down %s  bend %s ===' %
              (case['name'], case['supports'], case['palms'], case['box'], case['autoSize'], case['manual'],
               case.get('manualPlace'), case.get('bend')))
        ahead = [[bool(i and i.get('baked')) for i in (x['pick'], x['place'])] for x in (case['info'], pm.info)]
        print('solved ahead (pick, place): js %s, py %s' % (ahead[0], ahead[1]))
        if ahead[0] != ahead[1]:
            worst['solved ahead (discrete)'] = 1.0
        after = {'manual': own_manual(pm.manual), 'manualPlace': pm.manualPlace, 'texts': pm.manual_texts()}
        flat = lambda v: json.dumps(v, sort_keys=True)
        num = lambda v: [x for g in v for x in (num(g) if isinstance(g, list) else [g])]
        same_manual = all(
            (a is None) == (b is None) and (a is None or (
                max(abs(x - y) for x, y in zip(num([a[k] for k in ('forward', 'left', 'up', 'yaw')] + a['grasp']),
                                               num([b[k] for k in ('forward', 'left', 'up', 'yaw')] + b['grasp']))) < 1e-12
                and a['gripKeep'] == b['gripKeep']))
            for a, b in ((after['manual'], case['after']['manual']), (after['manualPlace'], case['after']['manualPlace'])))
        print('manual edit after: same %s, texts same %s%s' % (same_manual, after['texts'] == case['after']['texts'],
              '' if after['texts'] == case['after']['texts'] else '\n  js %s\n  py %s' % (case['after']['texts'], after['texts'])))
        shown = {k: pm.shown(k) for k in ('pick', 'place')}
        ds = max(abs(x - y) for k in ('pick', 'place') for x, y in zip(case['shown'][k]['offset'], shown[k]['offset']))
        print('shown(): borrowed js %s py %s, offset max abs diff %.3e' %
              ([case['shown'][k]['borrowed'] for k in ('pick', 'place')], [shown[k]['borrowed'] for k in ('pick', 'place')], ds))
        dr = max(abs(x - y) for as_ in ('pick', 'place') for h in (0, 1) for ax in (0, 1)
                 for x, y in zip(case['ranges'][as_][h][ax], pm.palm_range(h, ax, case['box'], as_)))
        print('palm_range() pick and place: max abs diff %.3e' % dr)
        worst['shown, palm range'] = max(worst.get('shown, palm range', 0.0), ds, dr)
        if not same_manual or after['texts'] != case['after']['texts'] or \
                [case['shown'][k]['borrowed'] for k in ('pick', 'place')] != [shown[k]['borrowed'] for k in ('pick', 'place')]:
            worst['manual edit (discrete)'] = 1.0
        print('changed: js %s, py %s' % (case['changed'], changed))
        print('solve: js %.0f ms, py %.0f ms (wall %.0f ms)' % (case['solveMs'], pm.solveMs, wall))
        if case['name'] == 'floor':
            print('no-op: js rows == data %s, py rows == data %s' %
                  (all(np.array_equal(js[i], js_data[i]) for i in range(len(clips))),
                   all(np.array_equal(py[i], js_data[i]) for i in range(len(clips)))))
        print('%-20s %12s %12s %9s %9s' % ('field', 'max abs diff', 'max |value|', 'max ulp', 'n differ'))
        for label, keys in GROUPS:
            d = m = u = 0.0
            n = 0
            for i in range(len(clips)):
                for k in keys:
                    s, e = L[k]
                    x, y = js[i][:, s:e].astype(np.float64), py[i][:, s:e].astype(np.float64)
                    gap = np.abs(x - y)
                    d = max(d, float(np.max(gap)))
                    m = max(m, float(np.max(np.abs(x))))
                    u = max(u, float(np.max(gap / np.spacing(np.maximum(np.abs(js[i][:, s:e]), np.float32(1e-30))))))
                    n += int(np.count_nonzero(gap))
            worst[label] = max(worst.get(label, 0.0), d)
            print('%-20s %12.3e %12.3e %9.2f %9d' % (label, d, m, u, n))

        for kind in ('pick', 'place'):
            ji, pi = case['info'][kind], pm.info[kind]
            if ji is None or pi is None:
                print('%s: js %s, py %s' % (kind, ji, pi))
                continue
            print('%s: pelvisMin js %.6f py %.6f (d %.2e), basePelvisMin js %.6f py %.6f' %
                  (kind, ji['pelvisMin'], pi['pelvisMin'], abs(ji['pelvisMin'] - pi['pelvisMin']),
                   ji['basePelvisMin'], pi['basePelvisMin']))
            if ji['palmMiss'] and pi['palmMiss']:
                print('      palmMiss js %s py %s (d %.2e)' %
                      (['%.6f' % v for v in ji['palmMiss']], ['%.6f' % v for v in pi['palmMiss']],
                       max(abs(x - y) for x, y in zip(ji['palmMiss'], pi['palmMiss']))))
            print('      offset js %s py %s (d %.2e)' %
                  (['%.6f' % v for v in ji['offset']], ['%.6f' % v for v in pi['offset']],
                   max(abs(x - y) for x, y in zip(ji['offset'], pi['offset']))))
            if ji['solved'] and pi['solved']:
                js_s, py_s = ji['solved'], pi['solved']
                print('      frames js %d py %d, grip js %.6f py %.6f, feetLeft js %.6f py %.6f' %
                      (js_s['frames'], len(py_s['qpos']), js_s['grip'], py_s['grip'], js_s['feetLeft'], py_s['feetLeft']))
                if js_s['stand'] and py_s['stand']:
                    print('      stand js %s py %s' % (js_s['stand'], py_s['stand']))
        d = max(abs(x - y) for k in ('pick', 'place') for x, y in zip(case['offsets'][k], pm.offsets()[k]))
        print('offsets(): max abs diff %.3e' % d)
        dl = max(abs(case['lift'][str(g)] - pm.lift(g)) for g in meta['liftRows'])
        print('lift() on %d rows: max abs diff %.3e' % (len(meta['liftRows']), dl))
        print('lift() js %s' % ['%.4f' % case['lift'][str(g)] for g in meta['liftRows']])
        print('lift() py %s' % ['%.4f' % pm.lift(g) for g in meta['liftRows']])

    print('\nworst over every case:')
    for label in [g[0] for g in GROUPS] + ['shown, palm range', 'manual edit (discrete)', 'solved ahead (discrete)']:
        print('  %-22s %12.3e' % (label, worst.get(label, 0.0)))
    pm.restore()

    # The rows solved ahead are a solve in node (the page's tools/bake_pick.mjs): against this port's own solve.
    pm.clear_cache()
    gap, n = 0.0, 0
    t0 = time.perf_counter()
    for k, b in sorted(baked.items())[::max(1, len(baked) // 12)]:
        row, edit = k.split(' ', 1)
        clip = next(c for c in pm.clips if c['row'] == int(row))
        e = json.loads(edit)
        if not e[3] and not any(v for g in e[4] for v in g):
            continue
        pm.baked = {}
        out = pm.solve(clip, pm.source(clip), pm.baked_edit(float(e[3]), e[4][0][1]))
        gap = max(gap, float(np.max(np.abs(out['rows'].astype(np.float64) - b['rows'].astype(np.float64)))))
        n += 1
    pm.baked = baked
    print('  %-22s %12.3e  (%d of the %d clips solved ahead, solved here in %.1f s)' %
          ('solved ahead vs solve', gap, n, len(baked), time.perf_counter() - t0))


if __name__ == '__main__':
    main()
