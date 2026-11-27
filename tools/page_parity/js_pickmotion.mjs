// The page's own web/js/mm/pickmotion.js run in node on a data variant, for a few boxes and table heights. It
// writes the solved rows of the Animation Database (float32, one file per case) and the info of each solve.
// check_pickmotion.py runs mm_g1/pickmotion.py on the same cases and compares.
//
// The variant's pick and place solved ahead (pick_heights) are loaded as the page loads them, so a case at one of
// their heights with the palms of the variant's rule takes those rows. A case with solve: true is solved all the
// same, which checks the solve at such a height.
//
// Run: node tools/page_parity/js_pickmotion.mjs <lmm-g1-box checkout> <out dir> [--variant NAME]
// NAME: the variant's folder in this repo's data/ (sbplace-ahead5-palmup6, the default, or sbplace).

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [repo, out] = process.argv.slice(2);
if (!repo || !out) throw new Error('usage: js_pickmotion.mjs <lmm-g1-box> <out dir>');
const REPO = path.resolve(repo);
const { serveWebFetch, webImport, loadPhysics } = await import(pathToFileURL(path.join(REPO, 'physics/node_env.mjs')).href);
serveWebFetch();
const { MMBackend, loadMMData } = await webImport('js/mm/controller.js');
const { VARIANTS, DEFAULT_VARIANT } = await webImport('js/mm/variants.js');
const { BodyModel } = await webImport('js/edit/bodyik.js');
const { PickMotion, MANUAL, ownManual } = await webImport('js/mm/pickmotion.js');

const vi = process.argv.indexOf('--variant');
const folderOf = (k) => k.replace('holosoma-v3-box338x335x360-apv5-good2-', '').replace('-angle60', '');
const variant = vi > 0 ? Object.keys(VARIANTS).find((k) => folderOf(k) === process.argv[vi + 1]) : DEFAULT_VARIANT;
if (!variant) throw new Error(`--variant: one of ${Object.keys(VARIANTS).map(folderOf).join(', ')}`);
const V = VARIANTS[variant];
const cfg = await (await fetch(`${V.data}/config.json`)).json();
const backend = new MMBackend(cfg, await loadMMData(V.data, cfg, V.shared, V.box));
const P = await loadPhysics();
const model = new BodyModel(P.mj, P.xml, P.meta);
const pm = new PickMotion(cfg, backend, model);
pm.useBaked(await (await fetch(`${V.data}/pick_heights.json`)).json(), await (await fetch(`${V.data}/pick_heights.bin`)).arrayBuffer());
const BAKED = pm.baked;

const DATA_BOX = cfg.box_size.slice();
const SIZE = [0.30, 0.38, 0.30];
// v4.0.1's box of the list standing 20 in high, 14 in between the palms (12 x 14 x 20 in).
const TALL = [12, 14, 20].map((v) => +(v * 0.0254).toFixed(4));
const CASES = [
  { name: 'floor', autoHeight: true, autoSize: false, support: 0, box: DATA_BOX },
  { name: 'support0.3', autoHeight: true, autoSize: false, support: 0.3, box: DATA_BOX, solve: true },
  { name: 'support0.5', autoHeight: true, autoSize: false, support: 0.5, box: DATA_BOX, solve: true },
  // Solved ahead in the variant's data: a height of pick_heights with the palms of the variant's rule or with none.
  { name: 'ahead 0.3', autoHeight: true, autoSize: false, support: 0.3, box: DATA_BOX },
  { name: 'ahead floor, palms 6 cm', autoHeight: true, autoSize: false, support: 0, box: DATA_BOX, palms: { pick: 0.06, place: 0.06 } },
  // Palms by the height (lmm-g1-box v4.5.1), solved: on the floor, on a low support with another shift for the put
  // down, added to a manual shift, and past the top of the side face, where the shift stops.
  { name: 'palms 6 cm, floor', autoHeight: true, autoSize: false, support: 0, box: DATA_BOX, palms: { pick: 0.06, place: 0.06 }, solve: true },
  { name: 'palms 4.5 and 2 cm, 0.13 m', autoHeight: true, autoSize: false, supports: { pick: 0.1, place: 0.13 }, box: DATA_BOX,
    palms: { pick: 0.045, place: 0.02 } },
  { name: 'palms 6 cm + manual', autoHeight: true, autoSize: false, support: 0.07, box: DATA_BOX, palms: { pick: 0.06, place: 0.06 },
    manual: { grasp: [[0.02, 0.01], [-0.01, 0.02]] } },
  { name: 'palms past the face', autoHeight: true, autoSize: false, support: 0, box: DATA_BOX, palms: { pick: 0.06, place: 0.06 },
    manual: { grasp: [[0, 0.14], [0, 0.14]] } },
  { name: 'support0.7', autoHeight: true, autoSize: false, support: 0.7, box: DATA_BOX },
  { name: 'size30x38x30', autoHeight: true, autoSize: true, support: 0, box: SIZE },
  { name: 'size30x38x30+0.5', autoHeight: true, autoSize: true, support: 0.5, box: SIZE },
  { name: 'size12x14x20in', autoHeight: true, autoSize: true, support: 0, box: TALL },
  // The manual palm shift on the side faces and the grip kept on the held box.
  { name: 'grasp+grip', autoHeight: true, autoSize: false, support: 0.5, box: DATA_BOX,
    manual: { grasp: [[0.02, 0.01], [0.02, 0.01]], gripKeep: true } },
  // The put down with a manual edit of its own, on a table of its own height (lmm-g1-box a59750d).
  { name: 'place own', autoHeight: true, autoSize: false, supports: { pick: 0, place: 0.3 }, box: DATA_BOX,
    manual: { forward: 0.03 }, manualPlace: { forward: 0.05, left: -0.02, up: 0, yaw: 0.1, grasp: [[-0.02, 0.02], [0.01, 0]], gripKeep: false } },
  // While a bend plays, both clips get that bend's height and manual edit.
  { name: 'bend place', autoHeight: true, autoSize: false, supports: { pick: 0, place: 0.3 }, box: DATA_BOX, bend: 'place',
    manual: { forward: 0.03 }, manualPlace: { forward: 0.05, left: -0.02, up: 0, yaw: 0.1, grasp: [[-0.02, 0.02], [0.01, 0]], gripKeep: false } },
  { name: 'bend pick', autoHeight: true, autoSize: false, supports: { pick: 0.5, place: 0 }, box: DATA_BOX, bend: 'pick',
    manualPlace: { forward: 0.05, left: -0.02, up: 0, yaw: 0.1, grasp: [[-0.02, 0.02], [0.01, 0]], gripKeep: false } },
  // The manual edit from the texts of the page's address, values outside their ranges among them.
  { name: 'texts', autoHeight: true, autoSize: false, support: 0, box: DATA_BOX,
    texts: { rest: '4,-3,0,60', palms: '1.5,2', grip: 'keep', placeRest: '30,0,0,-10', placePalms: '-40,1,2,40', placeGrip: 'data' } },
];

fs.mkdirSync(out, { recursive: true });
const W = backend.width;
const clips = pm.clips.map((c) => ({ kind: c.kind, row: c.row, mirror: c.mirror, start: c.start, stop: c.stop, attach: c.attach, release: c.release }));
// The rows the data has, so both sides can check the floor case against them.
const dataBin = Buffer.alloc(clips.reduce((n, c) => n + (c.stop - c.start) * W * 4, 0));
let off = 0;
for (const c of clips) {
  const a = backend.pose.subarray(c.start * W, c.stop * W);
  Buffer.from(a.buffer, a.byteOffset, a.byteLength).copy(dataBin, off);
  off += a.byteLength;
}
fs.writeFileSync(path.join(out, 'data.bin'), dataBin);

// Rows of the Animation Database where lift() is read: the clip's start, its grasp and its last frame.
const liftRows = clips.flatMap((c) => [c.start, c.start + 40, c.start + Math.max(0, c.attach), c.stop - 1].filter((g) => g >= c.start && g < c.stop));

const slim = (r) => (r === null ? null : {
  baked: !!r.baked, failed: r.failed ?? null, pelvisMin: r.pelvisMin, basePelvisMin: r.basePelvisMin,
  palmMiss: r.palmMiss ?? null, offset: r.offset, ms: r.ms, clipRow: r.clip.row,
  edit: { forward: r.edit.forward, left: r.edit.left, up: r.edit.up, yaw: r.edit.yaw, box: r.edit.box, alignBox: r.edit.alignBox, fitBox: r.edit.fitBox, gripKeep: r.edit.grip.keep },
  solved: r.solved === null ? null : {
    frames: r.solved.qpos.length, attach: r.solved.attach, stop: r.solved.stop, lifted: r.solved.lifted,
    boxSize: r.solved.boxSize, physBox: r.solved.physBox, grip: r.solved.grip, feetLeft: r.solved.feetLeft,
    stand: r.solved.stand, palm0: r.solved.palm0,
  },
});

const cases = [];
for (const [i, cs] of CASES.entries()) {
  pm.restore();
  pm.settings.autoHeight = cs.autoHeight;
  pm.settings.autoSize = cs.autoSize;
  Object.assign(pm.manual, { ...MANUAL, grasp: MANUAL.grasp.map((g) => g.slice()) }, cs.manual ?? {});
  pm.manualPlace = cs.manualPlace ? ownManual(cs.manualPlace) : null;
  if (cs.texts) pm.setManual(cs.texts, cs.box);
  pm.cache.clear();
  pm.applied = { pick: '', place: '' };
  pm.solveMs = 0;
  pm.baked = cs.solve ? new Map() : BAKED;
  const supports = cs.supports ?? { pick: cs.support, place: cs.support }, palms = cs.palms ?? { pick: 0, place: 0 };
  const changed = pm.sync(supports, cs.box, cs.bend ?? null, palms);
  const shown = Object.fromEntries(['pick', 'place'].map((k) => { const i = pm.shown(k); return [k, { borrowed: i.borrowed, offset: i.offset, up: i.edit.up, forward: i.edit.forward }]; }));
  const ranges = Object.fromEntries(['pick', 'place'].map((as) => [as, [0, 1].map((h) => [0, 1].map((x) => pm.palmRange(h, x, cs.box, as)))]));
  const bin = Buffer.alloc(dataBin.length);
  let o = 0;
  for (const c of clips) {
    const a = backend.pose.subarray(c.start * W, c.stop * W);
    Buffer.from(a.buffer, a.byteOffset, a.byteLength).copy(bin, o);
    o += a.byteLength;
  }
  const file = `case${i}.bin`;
  fs.writeFileSync(path.join(out, file), bin);
  cases.push({
    ...cs, manual: cs.manual ?? null, manualPlace: cs.manualPlace ?? null, texts: cs.texts ?? null, bend: cs.bend ?? null, supports, palms,
    solve: !!cs.solve,
    after: { manual: ownManual(pm.manual), manualPlace: pm.manualPlace, texts: pm.manualTexts() }, shown, ranges,
    bin: file, changed, offsets: pm.offsets(), solveMs: pm.solveMs,
    info: { pick: slim(pm.info.pick), place: slim(pm.info.place) },
    lift: Object.fromEntries(liftRows.map((g) => [g, pm.lift(g)])),
  });
  console.log(`${cs.name}: ${changed.join(',')} ${pm.solveMs.toFixed(0)} ms`);
}
pm.restore();

fs.writeFileSync(path.join(out, 'info.json'), JSON.stringify({
  variant, folder: folderOf(variant), baked: BAKED.size, node: process.version, mujoco: P.mj.mj_versionString ? P.mj.mj_versionString() : String(P.mj.mj_version()),
  width: W, clips, liftRows, cases,
}, null, 1));
console.log(`wrote ${out}`);
process.exit(0);
