# The box task for the Unitree G1

The G1 walks to a box, picks it up, carries it and puts it down, the way of lmm-g1-box's page
([jhkim.me/lmm-g1-box](https://jhkim.me/lmm-g1-box/?physics=1&tracker=sonic_release&tab=play):
the Play tab, physics on, the tracker `sonic_release`, the page's defaults of its tag `v5.2temp`, `b2562be`). The
driver runs the page's controllers: two data variants, each played by Motion Matching (the exact search) or by Learned
Motion Matching in two forms, with each release of the page's networks from v5.0 to v5.2temp (*The controllers*
below). The page's controller, its
networks' evaluation and its pick motion (the pick editor's whole-body IK, which solves the pick and the put-down
again for the height under the box) are ported here from its JavaScript (lmm-g1-box `web/js/`) to Python in
`mm_g1/`, and the page's motion data and networks are copied into `data/` (`data/README.md` lists each file, its
SHA-256 and its terms). Nothing here reads lmm-g1-box.

`sonic_g1_box/mm_driver.py` streams the reference to the SONIC node of
[motionmatching-g1-deploy](https://github.com/whitealex95/motionmatching-g1-deploy), on the real G1 or in that repo's
MuJoCo sim. The robot's pose comes from the map server (the Mid-360 with FAST-LIO2) and the box from `live.sam3box`
(SAM3 on the G1's D435i). The sessions are in that repo's `README_BOX_SIM.md` and `README_BOX_REAL.md`.

## Files

| file | port of (lmm-g1-box `web/js/`) | what it holds |
|---|---|---|
| `mm_g1/database.py` | `mm/controller.js` (`loadMMData`, `loadLoco`, `MMBackend`), `mm/variants.js` | the data variants (`VARIANTS`: a variant's own folder and the folder of the frames it shares), the Animation Database, the Box Matching Database and the Locomotion Matching Database (`emmboth` is built at load time from `emm_loco` and `emm_carry`), exact search, the tables of the walks that end in a SceneBot clip and of the frame each bend rises at |
| `mm_g1/lmm.py` | `mm/controller.js` (`loadLMM`, `LMMBackend`) | Learned Motion Matching: the Projector in place of the search, the Stepper in place of the next frame, the Decompressor in place of the Animation Database, with the height the box stands at and the palm shift as inputs of the Box controller's Decompressor |
| `mm_g1/nnet.py` | `mm/nnet.js` | a network of the page's float16 files, with the page's sums bit for bit (`evaluate`) or one matrix product a layer (`evaluate_fast`) |
| `mm_g1/controller.py` | `mm/controller.js` (`Controller`) | Locomotion and the box controller, inertialization, the simulation object and trajectory, root warping, the moving-target rules, the walk that plays on into its SceneBot clip, the cancel of a bend |
| `mm_g1/ik.py` | `mm/ik.js` | foot locking |
| `mm_g1/pickmotion.py` | `mm/pickmotion.js` | the pick motion: the pick and the put-down solved again for the height under the box, the box size, the palms by the height and the Pick motion tab's edits (the put-down's own, when it has one), put into the Animation Database. The heights and palm shifts a variant has solved ahead (`pick_heights.*`) take no solve |
| `mm_g1/pickedit.py`, `mm_g1/bodyik.py`, `mm_g1/mirror.py` | `edit/pickedit.js`, `edit/bodyik.js`, `edit/mirror.js` | the pick editor's solve: the whole-body IK on the simulated G1 of `data/physics/` (MuJoCo), the mirrored clips |
| `mm_g1/sim.py` | `mm/sim.js`, `mm/scenario.js` | the boxes, the pick and place targets, the grasp and the release, the scripted sequence |
| `mm_g1/mathq.py` | `mm/math.js` | vectors, quaternions, springs |
| `mm_g1/runner.py` | `phys/runner.js` | the stream for a tracked robot: 60 Hz poses resampled to 50 Hz frames, a re-plan every 10 frames with snap-xyyaw, no seed while bent down, the grip check, the box sync |
| `sonic_g1_box/mm_driver.py` | `phys/engine.js` (`graspStep`), `pages/index.js` | the driver: the SLAM pose, the box reports, the palm force, the keys, the headless sequence, the height under the box |
| `sonic_g1_box/pick_worker.py` | | the pick motion's solves on a thread of their own (0.6 to 1.7 s each), and the Pick motion card's numbers and clip |
| `sonic_g1_box/box_window.py` | `pages/index.js` (`bindUI`, the clicks) | the driver's window (UI 2): the loco driver's window and keys, plus the box task |
| `sonic_g1_box/db_page.py`, `web/` | `motions.html`, `pages/motions.js`, `ui/states.js` | the database page (http 8790): the controller's state, the clip the robot plays and the last matches, live, above the page's database page. `web/` is laid out as the page's (`js/mm/`, `js/ui/`, `js/pages/`, `css/`) and holds byte copies of the page's modules and three.js, and `js/pages/db.js`, `index.html`, `css/db.css` and `js/mm/variants.js` made from the page's |
| `sonic_g1_box/route_follow.py` | | UI 1's trajectory, walked with `T`: a copy of the loco driver's `RouteFollow` |
| `sonic_g1_box/operator_link.py` | | UI 3's link through the map server: its keys and commands, the driver's flags, the restart. The same file as the loco driver's |
| `sonic_g1_box/deploy_link.py` | | the node's ZMQ topics and the desktop's JSON bus, mirrored from motionmatching-g1-deploy |
| `tools/page_parity/` | | the parity check against the page's own modules, run in node |
| `assets/unitree_g1/` | | the G1 model the window draws |

## Install

The driver runs in motionmatching-g1-deploy's conda env `mm-g1-deploy` (that repo's `INSTALL.md`). On its own it
needs Python 3.10 or newer and `pip install -r requirements.txt`. The window needs an OpenGL display (`libglfw3`).
The parity check needs node and a checkout of lmm-g1-box.

## Running it

In motionmatching-g1-deploy, the box sessions of `README_BOX_SIM.md` and `README_BOX_REAL.md` (*The session*) run
`python -m sonic_g1_box.mm_driver` from this repo's root: its window (UI 2) by default, `--terminal` for letter +
Enter keys, `--no-window` for none (UI 3, the map server's `/ui3` page, which runs anyway, drives it, and takes part in the other modes
too). UI 1's *Box task* card (the map server's `box_task` op) sets a pick, a carry and a put-down that `BoxRoute` in
`mm_driver.py` walks in POSE. The window has the keys of motionmatching-g1-loco's MM driver window (`]`, `P`, `O`, `Enter`, `W A S D`,
the arrows, `Shift`, `F`, `T`, `Esc`), and the box task adds `X`, `B`, `C`, `V`, `L` and the page's clicks: a click on
a reported box picks it up, a click on the floor puts the held box down there, and with empty hands the robot walks
there (full stick down to 1 m, done within 0.25 m, a key takes over). UI 3's 3-D view takes the same clicks, and its
put-down marker can be dragged. `Shift` + click on the floor (since 2026-11-22, not the page's) sets the put-down
marker also with empty hands, before the pick: the driver keeps it (`place_plan` in `mm_driver.py`) and asks for the
put-down there once the robot has picked the box up and stood with it for `--place-plan-wait` (2 s, live), and again
after a drop and the pick again. A click, `B` or a drag with the box held moves it. `C`, leaving POSE, a *Go* of UI
1's box task and the box put down forget it (the deploy repo's README_BOX_SIM, *The put-down marker before the
pick*, has the rules and the sim runs). The driver also serves the database page, `http://localhost:8790/` (`--db-port`, 0
for none, not headless): the controller's state on the page's state chart, the clip the robot plays on its graph
(*Play it below* plays it), each query's feature weights and the cost share of its last match, and below them the
page's list of every motion of the databases.
The arrows are not the page's: they turn the character (the controller's optional `face` input), and like the page's
keys they take over from a pick or a place while held. Headless, that repo's launcher:

```bash
tools/headless_box_run.sh $PWD/runs/box_pick --secs 300
tools/headless_box_run.sh $PWD/runs/box_shift --secs 300 --box-shift 0.5
```

The box must be the variant's, 0.338 x 0.335 x 0.36 m. `README_BOX_SIM.md` (*The driver*, *Results*) and
`README_BOX_REAL.md` (*Keys in the box driver window*, *Driver options*) have the keys, the results and what
each default below is for.

## The controllers

lmm-g1-box has two data variants and three ways to play each, and for Learned Motion Matching several releases of
its networks: v5.0 and v5.0.1 for every variant and form, and the seven of v5.1 and v5.2temp for the default variant
with `lmm-one`. The driver takes each as a flag, and UI 3's *Controller* card (the deploy repo, the Settings tab)
restarts the driver with another choice, not in POSE.

```bash
python -m sonic_g1_box.mm_driver --no-window
# another controller: add its flags to the line above
#   controller                          networks      add to the command
#   mm                                  -             (nothing: the default)
#   lmm-one, one set for box and loco   v5.1          --backend lmm-one
#   lmm-one, common normalization       v5.1-common   --backend lmm-one --networks v5.1-common
#   lmm-one, goal in every frame        v5.2-1a       --backend lmm-one --networks v5.2-1a
#   lmm-one, goal, also on loco frames  v5.2-1b       --backend lmm-one --networks v5.2-1b
#   lmm-one, range scan                 v5.2-2        --backend lmm-one --networks v5.2-2
#   lmm-one, goal and range scan        v5.2-1a-2     --backend lmm-one --networks v5.2-1a-2
#   lmm-one, goal and range scan        v5.2-1b-2     --backend lmm-one --networks v5.2-1b-2
#   lmm-one, one set for box and loco   v5.0.1        --backend lmm-one --networks v5.0.1
#   lmm-one, one set for box and loco   v5.0          --backend lmm-one --networks v5.0
#   lmm, separate box and loco          v5.0.1        --backend lmm
#   lmm, separate box and loco          v5.0          --backend lmm --networks v5.0
#   --variant sbplace: mm, and lmm-one or lmm with v5.0.1 (its default) or v5.0
```

| `--variant` | on the page | what it is |
|---|---|---|
| `sbplace-ahead5-palmup6` (default) | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60-ahead5-palmup6`, the page's default since v4.5.1 | the settings found on the real robot (the session of 2026-11-20): the box taken as 5 cm farther than in the data, both palms 6 cm up the side faces of a box on the floor, less in a straight line the higher the box stands and as the data from 40 cm on, the shoulders open 0.6 rad |
| `sbplace` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60`, the page's default up to v4.3 | no shift of the box or the palms, the shoulders open 0.4 rad |

Both variants have the same frames and databases (`data/sbplace/`). A variant's own files are its `config.json`, its
picks solved ahead (`pick_heights.*`) and its networks.

| `--backend` | what plays | files |
|---|---|---|
| `mm` (default) | Motion Matching: the exact search of the Matching Databases, the frames of the Animation Database | the databases |
| `lmm-one` | Learned Motion Matching, one set of networks for both controllers: one Projector, one Stepper and one Decompressor (`data/<variant>/nets_one/` and the folders of the other releases) | 3.6 to 4.0 MB of networks (v5.0: 2.6 MB) |
| `lmm` | Learned Motion Matching, a set of networks for each controller: a Projector, a Stepper and a Decompressor for the Box controller of the variant (`data/<variant>/nets/`) and a set for Locomotion (`data/emm_loco/nets/`) | 6.0 MB of networks (v5.0: 4.9 MB) |

| `--networks` | on the page | for | what it is | folder |
|---|---|---|---|---|
| `v5.1` | the networks the page opens the default variant with `lmm-one` with since v5.1 | the default variant, `lmm-one` | the networks of v5.0.1 trained again with the 15 features that both controllers have standing once in an input (37 features in place of 29 + 23), each controller with its own normalization | `nets_one_v5.1/` |
| `v5.1-common` | `?networks=v5.1-common` | the default variant, `lmm-one` | as v5.1, with one normalization of those 15 features | `nets_one_v5.1_common/` |
| `v5.2-1a` | `?networks=v5.2-1a` | the default variant, `lmm-one` | the goal in every frame: no network takes which controller plays, and the Projector decides the take-over. The frames of Locomotion have no goal, and a query has the goal within 1.0 m of a pick and 0.45 m of a place | `nets_one_v5.2_1a/` |
| `v5.2-1b` | `?networks=v5.2-1b` | the default variant, `lmm-one` | as v5.2-1a, and the frames of Locomotion are in the training set a second time with a goal by hindsight, so a query has the goal within 3 m | `nets_one_v5.2_1b/` |
| `v5.2-2` | `?networks=v5.2-2` | the default variant, `lmm-one` | v5.1 with a Projector that also reads a range scan of 120 rays, 0.15 to 1.5 m around the root | `nets_one_v5.2_2/` |
| `v5.2-1a-2` | `?networks=v5.2-1a-2` | the default variant, `lmm-one` | v5.2-1a with such a Projector | `nets_one_v5.2_1a_2/` |
| `v5.2-1b-2` | `?networks=v5.2-1b-2` | the default variant, `lmm-one` | v5.2-1b with such a Projector | `nets_one_v5.2_1b_2/` |
| `v5.0.1` | the networks the page opens every other variant and form with since v5.0.1 | both variants, `lmm-one` and `lmm` | a Decompressor of 2 hidden layers, a Stepper trained on windows of 40 frames, and in the one set for both controllers a Stepper of 724 hidden units whose loss counts a window of the Box controller 4 times | `nets_one/`, `nets/`, `data/emm_loco/nets/` |
| `v5.0` | `?networks=v5.0` | both variants, `lmm-one` and `lmm` | the networks before: a Decompressor of 1 hidden layer, a Stepper of 512 hidden units trained on windows of 20 frames | the same names with `_v5.0` after them |

`--networks` is read only with `--backend lmm-one` or `lmm`. Without the flag the driver plays the release the page
opens the variant and the form with (the user's choice of 2026-11-29): `v5.1` for the default variant with `lmm-one`,
`v5.0.1` for every other. So `--backend lmm-one` alone no longer plays the networks of v5.0.1: `--networks v5.0.1`
does. A release the variant and the form do not have is refused, on the command line and from UI 3. The list is
`LMM_NETWORKS` in `mm_g1/sim.py` (`networks_of(variant, backend)`, the page's default first), and the driver sends it
to UI 3 with the page's words for each release, so a later release is one more entry there and one more folder in
`data/`. The page calls v5.2temp a temporary release to try the five sets of v5.2, one seed each: its numbers do not
rank them.

**The goal in every frame** (`v5.2-1a`, `v5.2-1b` and the two with a scan). One query has the trajectory, the carry
flag and the goal (where the target is and where it points, a pick or a place, the hold state), and the Projector
answers with a frame of Locomotion or of the Box Matching Database: one more output of the Decompressor says which.
The Box controller plays while the answer is a frame of the Box Matching Database. Enter, Leave, the take-over limit
and the three engage distances (`--box-enter-*`, `--box-leave-*`, `--take-over`, `--engage-radius`,
`--force-engage-radius`, `--place-engage-radius`) are read by no rule then: UI 3 marks those rows *not used*, and its
Matching card and state chart say *the Projector decides*. A robot that is bent plays its clip on, and after a bend
that missed Locomotion walks for `--reapproach-time` before the Box controller may take over again. With these
networks Locomotion walks to the centre of the box, not to a stance beside it, and the page's rule that steers around
boxes then sees the box it walks to exactly at the end of its line: whether that box turns the walk is decided by the
last bit of a rounded number (in the first 200 frames of the page's scripted sequence 15 of 53 such frames went one
way and 38 the other, the two directions 28 deg apart). The port does what the page does there.

**A range scan** (`v5.2-2`, `v5.2-1a-2`, `v5.2-1b-2`). The Projector also reads a code of 64 values that an encoder
(`ScanEncoder` in `mm_g1/nnet.py`) makes of 120 rays around the root. On the page the rays see the page's six pillars
only (`mm_g1/scan.py`, `Sim.set_pillars`, for the parity checks). The driver asks the map server for the scan (its
op `rangescan`, the spec the networks name in `nets.json`): once every re-plan, at the robot's SLAM pose, on the map
the controller reads there with its padding, and every frame of that re-plan reads the same scan, as the loco driver
reads its own. While Locomotion plays and a ray ends on an obstacle the Projector's answer is taken at every search
and the simulation object follows the robot, the page's rule. What is not the page's:

| flag (live, UI 3's *Range scan* card) | default | what it does |
|---|---|---|
| `--scan-from map\|free` | `map` | `free`: no ray ends on anything, what the page reads with no pillars |
| `--scan-skip-box on\|off` | `on` | the map server erases the task's box (the one X or a click took) where it stands, before it casts the rays |
| `--scan-skip-held on\|off` | `on` | the same for the box in the hands, in the robot's frame where the reference holds it |
| `--scan-skip-trail S` | 10 s | the same for every place that box was in the last S s, standing or in the hands (0 to 60, 0: off) |
| `--scan-skip-place on\|off` | `on` | the same for the box's footprint at the put-down marker |
| `--scan-skip-margin M` | 0.1 m | how far past the footprint it erases, 0 to 0.5 m |

The reason for them: a scan with an obstacle straight ahead stops Locomotion some 0.3 m before it (the page's walk
past a pillar), the map holds the box the robot is to pick up and the box it carries, and on the page no box is in
the scan: the controller knows its boxes by its own rules. The trail is for the map's memory. A height map keeps
what it saw of a box that was lifted and carried under the place the box was, which is where the robot walks next,
and the box in the hands hides those cells from the LiDAR, so nothing clears them before the map forgets them (the
local map's 10 s, the default of `--scan-skip-trail`). A robot that stands in such a cell reads every ray as ended
at the robot (`SCAN_TRAIL_STEP` in the driver: a place every 0.1 m or 15 deg). The cells are cleared before the
padding, so what stands beside an erased box keeps its own, and what the box stands on (a table, a wider box) stays
in the scan. With no answer from the map server, with no pose and with `free` the scan is empty. The scan steers
Locomotion only: a frame of the Box Matching Database has no penalty in the Projector's training.

With Learned Motion Matching the Projector takes the place of the search, the Stepper of the next frame and the
Decompressor of the Animation Database. The Decompressor of the Box controller takes the height the box stands at
(0 to 50 cm, a higher box is picked up as at 50 cm) and the palm shift as inputs, so no pick motion is solved. What
the networks learned stays as it is: the Locomotion data (`--loco`), the box database (`--box-db`), the speed of the
box clips (`--pick-speed`, `--pick-slow`), the end of a walk (`--walk-on`), the weights, the pick motion's flags and
the palms by the height. The driver says so for each such flag on its command line and runs its default, and UI 3
greys those rows. Another box size and a manual edit of the pick motion are for `--backend mm` only. The driver still
loads the databases, for what it shows (the state chart's tables of the walks and the bends, the database page):
the robot's motion comes from the networks alone, and UI 3's Matching card has no frame or clip to draw.

`--net-sums` picks how the networks are evaluated: `fast` (default), one matrix product a layer in float32, or
`page`, each sum rounded to float32 after every term as the page's JavaScript does, bit for bit. The two differ by
1e-6 to 5e-5 in a network's output. A re-plan of 60 frames took 176 ms with `mm`, 60 ms with `lmm` and `fast` and
125 ms with `page` (medians, on a machine loaded by other work, 2026-11-27, the networks of v5.0). One step of the
controller, a 60 Hz frame of the scripted sequence with no robot and `fast`, on a quiet machine (2026-11-28, medians
of 1,800 frames): 0.98 ms with `mm`, 1.07 ms with `lmm-one` and the networks of v5.0.1 (0.66 ms with those of v5.0),
0.64 ms with `lmm` (0.65 ms). The seven sets of v5.1 and v5.2temp take 1.07 to 1.16 ms, measured the same way on
2026-11-29 with other work on the machine (load 3 to 15), with the page's pillars in the scan too. In the driver a set
with a range scan adds one request to the map server a re-plan (0.3 to 0.7 ms, deploy's `live/README.md`).

The page's own notes on Learned Motion Matching (its README and CHANGELOG under v5.0 and v5.0.1): in its kinematic
mode both forms finish its scripted sequence in both variants, with either release. With the networks of v5.0, in its
physical mode with SONIC release the run it opens with finishes with `lmm-one` in both variants and stops with `lmm`
in both, the robot standing still beside its stance in the arrive state of Locomotion while it carries a box, and the
one set is less exact on the frames of the Box controller. With the networks of v5.0.1 the page's rollout check over
the stretch with no projection has the grasp or the release in every rollout of the one set, at most 1 frame off
(v5.0's one set: up to 10 frames off, and none in 22 of the 682 rollouts of `sbplace`). The page's one physical run
of each with them: `lmm-one` finishes in both variants, `lmm` finishes with `sbplace` and not with the default
variant, where a box slips out of the hands. The deploy repo's `README_BOX_SIM.md`, *Results*, has our sim runs with
the networks of v5.0. Those of v5.0.1 were not run in the sim.

## The page's settings

The settings of the page's Play panel are flags of `mm_driver.py`, each with the page's default. Where the page takes
the default from the data variant's `config.json`, the driver takes the same value. UI 3's *Settings* tab (the deploy
repo, `README_BOX_SIM.md`, *UI 3*) sets them while the driver runs, and a restart from UI 3 keeps them.

One default is not the page's: `--palm-force` 30 N (the page: 40) since 2026-11-30, the user's choice after the robot
experiment of 2026-11-29. From 2026-11-26 until then it was 10 N, from the robot session of 2026-11-20 with a box on
the floor. The other three values that session ended with are the default data variant's own since lmm-g1-box v4.5.1,
so the driver takes them from its `config.json` as the page does: the box 5 cm farther than in the data
(`--box-ahead`), the shoulders open 0.6 rad (`--shoulder-open`) and both palms 6 cm up their side faces for a box on
the floor (`--palm-up-floor`, with `--palm-up-zero-at` 0.4 m: the palms by the height). `--variant sbplace` has 0,
0.4 rad and no palm shift. From 2026-11-26 to the port of v5.0 the driver set all four itself, the palms as the
manual edit `--pick-palms 0,0.06,0,0.06`, at every height: that default is `0,0,0,0` again, and the variant's rule
moves the palms 6 cm on the floor and not at all from 40 cm on. That agrees with the robot session, where a 12 in box
on top of a 16 in box was taken with no palm shift and 30 N. The page keeps 40 N: the real robot
had boxing gloves on its hands, the page's simulation has bare palms, and with 10 N the box drops there while the
robot carries it (the page's README). In our sim it does too (the deploy repo's `README_BOX_SIM.md`, *Results*). The
30 N was not run in the sim, so a sim session still takes `--palm-force 40` on the command line. The deploy repo's `README_BOX_REAL.md`, *Defaults from the robot
session of 2026-11-20*, has what each value does.

| page setting | flag | default |
|---|---|---|
| Anchoring | `--yaw-gain` (snap-xyyaw: 1, snap-xy: 0), `--hold` | 1, `low` |
| Grasp heuristic (and its nine presets) | `--palm-force`, `--force-at` (the force on the palms or on the wrists), `--palm-target`, `--shoulder-squeeze`, `--wrist-squeeze`, `--shoulder-open` | 30 N (the page: 40), `palm`, `box`, 0, 0, the variant's: 0.6 rad, `sbplace` 0.4 |
| Data variant, what plays it, the release of the networks (*The controllers*) | `--variant`, `--backend`, `--networks`, `--net-sums` | `sbplace-ahead5-palmup6`, `mm`, the page's for the variant and the form (`v5.1` or `v5.0.1`), `fast` |
| The range scan of the networks that read one (*A range scan*, not the page's) | `--scan-from`, `--scan-skip-box`, `--scan-skip-held`, `--scan-skip-trail`, `--scan-skip-place`, `--scan-skip-margin` | `map`, `on`, `on`, 10 s, `on`, 0.1 m |
| Pick and place speed, slowed down | `--pick-speed`, `--pick-slow` | 1, `clip` |
| Root warping, leave when moved | `--warp`, `--leave-moved` | `pickstep`, 0.5 m |
| Box search, rising, transition cost | `--box-entry`, `--rise`, `--transition-cost` | `walk`, `finish`, 0 |
| The end of a walk | `--walk-on` (`step`: from its last step a walk plays on into the SceneBot clip with no search. `start`: from the frame where that clip starts in it. `off`: the search goes on to the end of the walk) | `step` |
| A bend ends | `--bend-out` (`cancel`: only by its grasp or release, or by a cancel, which rises at the frame of the other SceneBot clip with the same joints, with no search. `leave`: back to Locomotion while upright, a cancel only while bent, at the frame the search finds) | `cancel` |
| Upright tilt, box database | `--upright-tilt`, `--box-db` | 30 deg, `same` |
| Foot locking, a foot still in the air when its contact starts | `--foot-lock`, `--foot-land` (m above the playing frame's foot, `off`: locked at once) | `on`, 0.02 m |
| Walk to, box farther than in the data | `--loco-target` (`arrive`: the stance, arriving there in 1 s; `stance`; `centre`), `--box-ahead` | `arrive`, the variant's: 0.05 m, `sbplace` 0 |
| Turning in Locomotion: turn speed limit, rotation halflife | `--turn-rate` (deg/s the simulation object of Locomotion turns at most, `0`: no limit), `--rot-halflife` (s, the halflife of the spring that turns it) | 60 deg/s (no limit until v4.2.1), 0.27 s |
| Matching weights | `--weights-loco`, `--weights-arrive`, `--weights-pick`, `--weights-place` (pick and place: 7 values, or 9 with a weight for x and one for y of the box position and of the box direction) | the variant's; Arriving: trajectory positions 1, directions 1.5, velocity 0 |
| Transitions: by cost | `--box-enter-pick`, `--box-enter-place`, `--box-leave-pick`, `--box-leave-place` | 1.5, 1.5, 2.0, 2.0 (2.5, 2.5, 4.0, 4.0 until v4.0.1) |
| Transitions: side margin, only within | `--side-margin-pick`, `--side-margin-place`, `--take-over` | 0.25, 0.25, 1 m |
| Transitions: a box that leaves the hands while lifting | `--retry-lift` | `on` |
| Grasp: shoulder open from | `--shoulder-open-from` (`take`: the take-over, `step`: the last step) | `take` |
| Transitions: by distance, for a pick and for a put-down (0: by the cost only) | `--force-engage-radius`, `--place-engage-radius` | 0.6 m (1.1 m until v4.0.1), the variant's 0.4 m |
| The distance rules' constants of the page's controller, not on its panel | `--engage-radius`, `--reapproach-time` | 3 m, 1 s |
| Pick motion: adjust to the height under the box, to the box size | `--pick-height`, `--pick-size` | `on`, `off` |
| Pick motion: the box solved for, the box at rest, the palms, the grip | `--pick-box`, `--pick-forward`, `--pick-left`, `--pick-up`, `--pick-yaw`, `--pick-palms`, `--pick-grip-keep` | `data`, 0, 0, 0, 0, `0,0,0,0`, `off` |
| Pick motion: the palms by the height (both palms this far up their side faces for a box on the floor, less in a straight line the higher it stands, as the data from the second height on) | `--palm-up-floor` (0 to 0.1 m), `--palm-up-zero-at` (0.1 to 0.6 m) | the variant's: 0.06 m and 0.4 m, `sbplace` 0 (off) |
| Pick motion: the put down has its own box at rest and palms | `--place-edit` (`pick`: the pick's, or `own`), `--place-edit-forward`, `--place-edit-left`, `--place-edit-up`, `--place-edit-yaw`, `--place-edit-palms`, `--place-edit-grip-keep` | `pick`, 0, 0, 0, 0, `0,0,0,0`, `off` |

The page's Transitions tab (lmm-g1-box v3.6.1) has one threshold for a pick and one for a place, so `--box-enter`,
`--box-leave` and `--side-margin` of the driver before are each two flags now. The page's Pick motion tab has two
more settings that are not the page's controller: the table height, below, and the box solved for, which the page
takes from its Box tab.

Since lmm-g1-box v4.1 the task has two states before a grasp and two before a release: *Stepping to the box* and
*Bending down* (Picking up before), *Stepping to the marker* and *Lowering the box* (Putting down before). The step
is the walk that ends in the SceneBot clip, the bend is that clip. With `--walk-on step` the search no longer jumps
back into a walk next to the box, and with `--bend-out cancel` a bend that loses its target (the box moved, the
target cleared, a walk key, the cost above Leave) plays the other SceneBot clip from the frame with the same
joints: a cancelled pick rises as a put-down rises, empty-handed, and a cancelled put-down rises as a pick, with
the box. While a bend plays, both SceneBot clips are solved for that bend's height and manual edit, so the palms
stay where they are at the cancel. `--walk-on off --bend-out leave --foot-land off` are the rules before.

The seed's own rules, none of them the page's, are switches on the same *Anchoring* card of UI 3, in the order a
re-plan checks them, each on by default. UI 3 highlights the page's two (`--hold`, `--yaw-gain`), has a button that
puts all of them back to their defaults, and shows each re-plan's outcome (snapped, or the rule that skipped the
snap) and how often each rule skipped one (`seed_rules` in the driver's state).

| rule | flag (off) | default |
|---|---|---|
| no seed while stopped (O) | `--skip-stopped off` | on |
| no seed without a SLAM pose from the last 0.5 s | `--skip-stale off`: the newest pose, however old | on |
| in POSE, no seed from a pose that jumped in 0.2 s | `--max-seed-jump 0` | 0.5 m |
| in Locomotion, no seed into a box's collision zone | `--keep-out off` | on |
| before POSE, all of the yaw against the frame of the pose's time | `--pre-pose-full off`: as in POSE | on |
| in POSE, compare with the frame this much before the pose's time | `--track-delay 0` | 0.1 s |
| in POSE, the heading sent leaves out the seeds' turns | `--strip-seed-turns off`: the robot turns with each seed | on |

The squeezes turn the shoulder roll and wrist yaw targets inward through the node's `arm_tau` (q_target += tau / kp),
so `--shoulder-kp` and `--wrist-kp` must be the node's kps: the defaults are the node's own, in the sim and on the robot,
and 40 and 20 go with the lab's `--debug-arm-pd-gains` on the node (the deploy repo's README_REAL.md, "Run SONIC"). Not
ported: the tracker choice (the node runs SONIC), the other anchoring modes, the pick and place check, the box mass
and the number of sides.

## The height under the box

The page knows its tables. The driver has the box reports and the map:

- The pick: a box reported with its bottom `--table-min` (0.1 m) or higher stands on something that high, else on the
  floor. live.sam3box puts every bottom below 0.08 m on the floor, so a box on the floor never comes near the
  threshold. The height is rounded to 1 cm, and a change below 3 cm is not taken (the solve is 0.6 to 1.7 s).
- The put-down: the median height of the global map within 0.1 m of the marker, when half of those cells or more are
  occupied and it is from `--table-min` to 1.2 m, else the floor. The map server must map (its `--no-integrate` off,
  the box sessions' default since 2026-11-16).

With `--pick-height on`, the pick and the put-down are solved for that height on a thread (`pick_worker.py`), and the
motion solved before plays until a solve is done. The heights 0 to 50 cm every 5 cm are solved ahead in the
variant's data, with the palm shifts its palms by the height gives (`pick_heights.*`: 11 heights in `sbplace`, 11
heights times 9 shifts in `sbplace-ahead5-palmup6`), and take no solve: a box on the floor plays from the first frame
of the driver. Any other height, another box size or a manual edit is solved when it comes up. UI 3's *Pick motion*
card (the deploy repo) shows what plays, its numbers, the solve's state and its clip, and sets the flags above. With
Learned Motion Matching nothing is solved: the Decompressor of the Box controller takes the height and the palm
shift.

## What differs from the page

The page simulates the robot. Here the robot is measured, a little late and with some error, and these differ
(each a default of `mm_driver.py`):

- `--lookahead 60` (the page: 25). The node plays a streamed frame only once 46 frames follow it.
- The seed compares the SLAM pelvis with the reference frame of the pose's own time plus `--track-delay 0.1` s (the
  page: the frame tracked now). It turns all of the yaw gap, as the page does, since 2026-11-06 (`--yaw-gain 1`, 0.3
  before). Before POSE it moves the controller onto the robot with all of the yaw, as the loco driver does.
- In POSE each frame's heading is sent without the seeds' turns since POSE started. The deploy node takes the stream's
  heading at the start of POSE as the robot's and turns the robot with every change of it, so a seed sent with its
  turn turned the robot as much as the reference, and a yaw gap at the start of POSE never closed: both turned on
  forever.
- In planner mode the keys go to the node's planner (the page has none), turned from the map frame into the planner's
  own, whose +x is the robot's heading when the planner started (the node's heading state on `g1_debug`).
- The box is `live.sam3box`'s report, a few times a second and 0.2 to 0.6 s late. A move is taken after
  `--sync-need 2` reports that agree, the grip check after `--grip-need 2` reports.
- Since 2026-11-09 the reports move the box only while that can be trusted (`--box-lock on`, UI 3's *Box* tab): the
  median of `--box-lock-need 3` reports seen while the measured pelvis stands still in Locomotion (within 5 cm and
  3.4° for `--box-still-s 0.5`) locks it, and then no report moves it until the task leaves Locomotion
  (`--box-lock-moving on`); none ever moves it during Pick up, Lift, the carry or the put-down. Back in Locomotion the
  next stand measures it again. A pick asked for before the lock waits for it, up to `--box-lock-wait 3` s.
  `--box-freeze on` stops every update. The page has no such rule: its box sync (runner.js `syncBoxes`) reads the
  physics' box.
- The palm force aims at a fresh report of the box on the floor until the reference lifts the box, then at the box
  where the reference holds it (the page: the physical box always).
- In locomotion no seed puts the controller's simulation object inside a box's collision zone (the box's half size
  plus `collisionRadius` 0.36 m). The controller pushes the simulation object out of the zone at its next step, so
  such a seed is undone within 0.1 s. After a place the robot often stands 0.2 to 0.3 m closer to the box than the
  reference, and seeding it every 0.2 s made the reference shuffle in place until the robot kicked the box. While
  the robot stands that close, the reference stays where it is, up to 0.44 m behind the robot (`--keep-out off`
  turns the rule off).
- A grip-check drop clears the place target. On the page the drop comes during the rise, before any place is asked
  for. Here the D435i sees the box left on the floor some 2 s after the grasp, and a place asked for meanwhile made
  the controller put down the box right after its next lift, held or not.
- The page presses the palms only while the physical box is within 0.45 m of their midpoint (`graspStep`) and checks
  the grip on the physics' box at every step (`checkGrip`). The driver has no such box, so the measured palms take
  its place: palm sites closer together than `--empty-gap` (0.3 m, they sit 5.3 cm
  inside each hand, so the box held is about 0.44 m) with the palm force on hold no box. The force and the squeezes stop at once, before the hands
  meet, and 0.2 s later the hold is dropped as by the grip check. UI 1 and UI 3 draw the last 12 s of the gap
  (`grasp_trace`) and say what dropped each hold (`last_drop`: grip, palms, pose). Beside it, for display only, the
  driver asks the map server for its newest LiDAR scan in a vertical column at the palms' midpoint (the `column`
  op, 10 Hz): the box's top while the hands hold it. A hold disagrees when the column tops more than 0.05 m below
  the palms, or is empty where the LiDAR sees it at the palms' height (`grasp_trace.column`, `between` events, and
  each drop's `between_s`: how long before it the column disagreed). Nothing is dropped for it. The force stays off until the frames of the re-plan after the drop play: in the middle of a
  lift the controller grasps again on its first frame (the clip's held output is high and `graspReach` is horizontal
  only), as the page's controller does.
- Leaving POSE (`P`, `O`) drops the hold and clears the targets. Out of POSE the node's planner has the arms and the
  palm force is off, and the reference went on carrying with its hands together, which the next POSE went back to.
- UI 3's *Box task state* card draws the task as a state machine: the state at the played frame, the signals its
  transitions read, and the last 16 transitions with their causes (the driver's state, `fsm`).

## Parity with the page

```bash
V=sbplace-ahead5-palmup6      # or sbplace
B=mm                          # or lmm-one, lmm
N=v5.0.1                      # the release of the networks of lmm-one and lmm (the table above), no --networks: the page's own
node tools/page_parity/js_trace.mjs ~/Projects/lmm-g1-box /tmp/js.jsonl --states /tmp/states.jsonl --variant $V --backend $B --networks $N
python tools/page_parity/check_parity.py /tmp/js.jsonl --forced /tmp/states.jsonl --variant $V --backend $B --networks $N
python tools/page_parity/check_parity.py /tmp/js.jsonl --variant $V --backend $B --networks $N
node tools/page_parity/js_match_cases.mjs ~/Projects/lmm-g1-box /tmp/cases.json --variant $V
python tools/page_parity/check_parity.py /tmp/cases.json --cases --variant $V
node tools/page_parity/js_pickmotion.mjs ~/Projects/lmm-g1-box /tmp/pickmotion --variant $V
python tools/page_parity/check_pickmotion.py /tmp/pickmotion
```

The lmm-g1-box checkout is at the tag the check is against (`--networks` needs `v5.0.1` or later, the sets of v5.1
and v5.2 `v5.2temp`). A copy of a tag does as well: `git -C ~/Projects/lmm-g1-box archive v5.2temp physics web/js
web/data web/vendor web/package.json | tar -x -C DIR`. `--pillars` on both sides puts the page's six pillars in the
world, which only a Projector with a range scan sees.

The forced check loads the page's whole state before each frame of the page's scripted sequence, steps once and
compares the state after it. A free run (the third line) follows the page until rounding decides a near tie in the
search, and from there it takes another path of the same controller. In one test the costs were 4.1112789 and
4.1112797 at frame 484. With `--backend mm` both sides solve the pick of box C from the table with the whole-body
IK. `--baked` on both sides takes the rows the variant has solved ahead, as the page does. The checks evaluate the
networks with the page's sums (`NNet.evaluate`), not with the driver's default `--net-sums fast`.

All checks pass against lmm-g1-box `v5.2temp` (`b2562be`, 2026-11-29), for both data variants, the three backends and
every release of the networks, as they did against `v5.0.1` (`568904a`), `v5.0` (`3bce03f`), `v4.2.3` (`9c45ac7`),
`v4.2.2` (`3d599cf`), `v4.2.1` (`121379f`), `v4.2` (`b2a0a84`), `v4.0.1` (`114dcef`) and `v4.0` (`51f3eae`) and the
first two against `v3.0`. The numbers against `v5.2temp` (2026-11-29, on a copy of the tag):

| variant | backend | networks | frames | forced check: discrete differences ↓ | forced check: largest gap ↓ | free run follows the page for |
|---|---|---|---|---|---|---|
| `sbplace-ahead5-palmup6` | `mm`, the picks solved here | - | 5,106 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `mm`, the picks solved ahead | - | 5,029 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.1, the page's own | 5,015 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.1, with the pillars | 5,015 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.1-common | 4,953 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-1a | 5,074 | 0 | below 1.6e-13 | 133 frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-1b | 5,015 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-2 | 4,969 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-2, with the pillars | 9,000 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-1a-2 | 5,662 | 0 | below 1.6e-13 | 133 frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-1a-2, with the pillars | 9,000 | 0 | below 1.6e-13 | 2,705 frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-1b-2 | 5,351 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.2-1b-2, with the pillars | 5,266 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.0.1 | 5,033 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm-one` | v5.0 | 4,981 | 0 | below 1.6e-13 | 451 frames |
| `sbplace-ahead5-palmup6` | `lmm` | v5.0.1 | 4,964 | 0 | below 1.6e-13 | all frames |
| `sbplace-ahead5-palmup6` | `lmm` | v5.0 | 4,959 | 0 | below 1.6e-13 | all frames |
| `sbplace` | `mm`, the picks solved here | - | 4,966 | 0 | below 1.6e-13 | all frames |
| `sbplace` | `mm`, the picks solved ahead | - | 4,959 | 0 | below 1.6e-13 | all frames |
| `sbplace` | `lmm-one` | v5.0.1 | 4,960 | 0 | below 1.6e-13 | all frames |
| `sbplace` | `lmm-one` | v5.0 | 4,905 | 0 | below 1.6e-13 | all frames |
| `sbplace` | `lmm` | v5.0.1 | 4,979 | 0 | below 1.6e-13 | all frames |
| `sbplace` | `lmm` | v5.0 | 4,954 | 0 | below 1.6e-13 | all frames |

Every forced check passes, so no value is bold. 1.6e-13 is the largest gap of the 23 forced checks. The rows of `mm`
and of the networks of v5.0.1 and v5.0 have the frames and the results they had against `v5.0.1`. With the pillars,
the page's sequence does not finish in 150 s with v5.2-2 and v5.2-1a-2 (the page's own note: with v5.2-2 the robot
stands before a pillar on its way), so those two traces are 9,000 frames. Four free runs leave the page, and their
forced checks pass. With the networks of v5.0, at frame 451, as against `v5.0`: a difference in the last bits of a
library function between node and Python grows over the Stepper's steps there until a rule of the controller decides
the other way. With v5.2-1a and v5.2-1a-2, at frame 133 and, with the pillars, at frame 2,705, each in a walk to a
box: these networks walk to the centre of the box, the page's steering rule then compares two numbers that are equal
but for their last bit (how far the box is along the walk, and how far the goal is), and the box turns the walk by
28 deg or does not. In the first 200 frames of v5.2-1a, 53 frames have that comparison and it goes one way in 15 and
the other in 38, so a free run cannot follow the page there: the comparison is the page's own, and what it decides is
rounding noise on both sides. A free run that follows the page agrees with it to the 6 or 7 digits the trace is
written with.

- `--cases`: 5,408 searches for each variant, the costs within 5.8e-13.
- The pick motion: 18 cases for each variant, with the palms by the height, a palm shift past the face's edge and
  the manual edit added to it. The joints agree within 1.1e-13 and their velocities within 7.5e-9. The rows a
  variant has solved ahead are read as the page reads them (no discrete difference), and those the check solves
  again with this port's whole-body IK agree with them within 7.5e-9 (13 of the 198 clips of
  `sbplace-ahead5-palmup6`, 20 of the 22 of `sbplace`).

What each release changed for this port:

- `v5.2temp` (the page: a temporary release to try five sets, one seed each) brought the goal in every frame
  (v5.2-1a, v5.2-1b) and a Projector with a range scan (v5.2-2, v5.2-1a-2, v5.2-1b-2), all for the default variant
  with `lmm-one`. Here: `mm_g1/scan.py` (the page's `web/js/mm/scan.js`, the scan of its pillars), `ScanEncoder` in
  `mm_g1/nnet.py`, in `mm_g1/lmm.py` the goal (`kind_of`, the hold state and the carry flag from the clock, the
  Decompressor's `kind`) and the scan (`set_scan`, `scan_code`, the answer taken at every search near an obstacle),
  in `mm_g1/controller.py` the one query with the goal, the take-over and the leave by the Projector's answer (the
  causes `network` and `leave-network`), the bent robot that plays its clip on, the wait after a missed bend and the
  simulation object that follows the robot near an obstacle. The driver's part is above (*The goal in every frame*,
  *A range scan*). The exact search, `lmm`, the other variant and the sets before move as before.
- `v5.1` brought, for the default variant with `lmm-one`, the networks of v5.0.1 trained again with merged features:
  the 15 features that both controllers have stand once in an input (37 in place of 29 + 23), with each controller's
  own normalization (v5.1, which the page opens with since) or one normalization of the 15 (v5.1-common). Here:
  `index`, `gain` and `shift` of `nets.json` in `mm_g1/lmm.py` (`pack`, `match`, `advance`, `decode`), and the
  default of `--networks` by the variant and the form.
- `v5.0.1` brought a second release of every network, more exact, from the same databases and features and under
  the same rules of the page (only settings of the trainers changed: a Decompressor of 2 hidden layers, Stepper
  windows of 40 frames, and in the one set a Stepper of 724 hidden units with 4 times the weight on the windows of
  the Box controller). The page opens with them and keeps those of v5.0 beside them (`?networks=v5.0`). Here:
  `--networks` (`LMM_NETWORKS` in `mm_g1/sim.py`), the page's folders in `data/` (`nets/`, `nets_one/`,
  `emm_loco/nets/` for v5.0.1 and the same names with `_v5.0` for the files that were there), and no change to
  `mm_g1/lmm.py` or `mm_g1/nnet.py`: a network file says its own layers. The exact search moves as before.
- `v5.0` brought Learned Motion Matching for both data variants in two forms: a set of networks for the Box
  controller of a variant beside the Locomotion set of `v4.3` (`lmm`), and one set for both controllers (`lmm-one`).
  The Decompressor of the Box controller takes the height the box stands at and the palm shift, and gives the lift of
  the pelvis as one more output, so the networks take a box from a table. `mm_g1/lmm.py` and `mm_g1/nnet.py` are new,
  and `mm_g1/controller.py` has the page's branches for a backend with no frames (`set_backend`, the clock to the
  grasp or the release and the labels of the playing frame as Decompressor outputs).
- `v4.5.1` brought the second data variant, `sbplace-ahead5-palmup6`, as the page's default: the settings found on
  the real robot (the box 5 cm farther than in the data, the shoulders open 0.6 rad, the palms by the height). It has
  the frames and the databases of `sbplace` and its own `config.json`. Both variants got their picks solved ahead
  (`pick_heights.*`, `PickMotion.use_baked`), a put down keeps the palm shift its box was picked up with, and the
  table of the scripted sequence is 0.4 m high (0.5 before).
- `v4.3` brought Learned Motion Matching back to the page, with the Locomotion set this port loads from
  `data/emm_loco/nets/`, and the scripted sequence without tables (`--no-tables` in the two trace tools).
- `v4.2.4` changed the page's recorded runs only.

- `v4.2.3` brought two settings and changed no default, so the robot moves as with `v4.2.2`. The Pick up and the Put
  down query can take a weight for x and one for y of the box position and of the box direction, in the robot's root
  frame (x ahead of the robot, y to its left): a weight list of 9 values in place of 7, `[.., x, y, ..]` where the one
  weight of the group was (`AXIS_GROUPS`, `has_axis_weights`, `axis_weights`, `group_weights` in
  `mm_g1/controller.py`). The two values of a group are normalized together, so equal x and y weights are the one
  weight. And the force of the grasp heuristic can act on the wrists in place of the palms (`--force-at wrist`: the
  origin of each wrist yaw link, 10 cm before the palm site. `--palm-target mid` is then the midpoint of the two
  wrists). It still comes on by the midpoint of the palms. The force is the driver's (`PalmGrasp`), on the measured
  robot, so no parity check covers it: its torque on the left arm agrees with MuJoCo's `mj_jacBody` to 0 in a unit
  check, and with the force on the wrists the wrist yaw joints get no torque.
- `v4.2.2` brought the turn speed limit: the simulation object of Locomotion turns at most 60 deg/s
  (`simMaxTurnRate`, the driver's `--turn-rate`). It turns to the direction asked for with a spring, and a spring
  turns faster the larger the angle, so a turn to a target behind the robot turned the pelvis at about 300 deg/s on
  the page. The spring now sees at most `2 * limit / y` of the angle to its goal (`y`: its damping), and the
  trajectory of the query is stepped with the same limit. A smaller turn is the spring of before, and the box
  controller, which has no simulation object, is not changed. `--turn-rate 0` is the rule before. The rotation
  halflife of that spring (`simRotationHalflife`, 0.27 s as before) is the flag `--rot-halflife` now. No data
  changed. `mm_g1/mathq.py`'s limited spring agrees with the page's `math.js` within 9.3e-15 on 400 random
  springs of 30 steps (165 of them start above the limit's angle).
- `v4.2.1` changed only the data of the empty-handed Locomotion: the EMM takes `strafe` and `turn_in_place` are left
  out (`data/README.md`). No rule and no default changed, so the port's code is the same.
- `v4.1` (`a59750d`, 2026-11-17) is the release with new rules: the two states before a grasp and before a release,
  the walk that plays on into its SceneBot clip (`walkOn`), the bend that ends only by its event or by a cancel
  (`bendOut`), the foot lock that waits for a foot still in the air (`landHeight`), the put down's own manual edit,
  and a rise that ends at the end of its clip.
- `v4.2` moved the page's scripts into folders (`web/js/mm/`, `ui/`, `pages/`) and removed its Learned Motion
  Matching networks, which this port never ran. Of the data only `sbplace/config.json` changed (its `nlatent`, the
  networks' latent size, is gone).
- `v4.0.1` changed only the controller's defaults (the enter and leave thresholds and the pick's engage radius).

The numbers against `v4.2.3`, kept as they were written then, the same as against `v4.2.2` (with the turn speed limit
the sequence is 43 frames longer than `v4.2.1`'s, 4,923 frames then):

- The forced check: 4,966 frames, no discrete difference, the largest gap 5.3e-14 (the feet). The sequence
  plays *Stepping to the box* for 292 frames and *Bending down* for 594, and one pick and one put-down are cancelled
  in it (`cancel-moved`: the pick rises as a put-down rises, the put-down as a pick). Each of its put-downs is taken
  by distance inside the bend, so *Stepping to the marker* does not play. It takes box C from the page's table, so it
  runs the pick motion too. The free run follows the page for all of its 4,966 frames.
- Two feet wait in that sequence at the page's 0.02 m, 0.13 s in all (none with `v4.2.1`). With `--foot-land 0.002`
  on both sides 13 feet waited with `v4.2.1`, 0.90 s in all, and the forced check passed the same way (not run
  again since).
- A weight for x and one for y: the same sequence with `--w-pick 0.75,1,1,3,1,1.5,2.5,3,3 --w-place` the same on
  both sides (`js_trace.mjs` and `check_parity.py` take the two options) is another sequence, 4,982 frames. The
  forced check passes on it with no discrete difference and the largest gap 1.1e-13 (the feet), and the free run
  follows the page for all of its frames.
- `--cases` checks `Controller.match` alone on 5,408 searches made around the SceneBot pick and place, each one as
  Locomotion and as the box controller before its event (2,704 with `v4.0.1`, which had one rule for both). The
  playing frame is every 5th frame of each SceneBot range plus 60 random frames, and each query is a database
  frame's features plus noise. It also compares the tables the new rules read: the 200 frames where a SceneBot clip
  starts in a walk, the 60 walk ranges, the 562 frames a walk hands over at, and the 2,098 frames a bend rises at.
- The pick motion check runs the page's `mm/pickmotion.js` and `mm_g1/pickmotion.py` on the same boxes and table
  heights (12 cases: 4 of them are the put down's own edit, a bend that lends its edit to the other clip, and the
  manual edit read from its texts) and compares the solved rows of the Animation Database: the box is the same, the
  pelvis position within 9.1e-13, its rotation within 1.8e-12, the joints within 3.6e-15 and the velocities within
  7.5e-9 (MuJoCo 3.14.0 in the page's WASM, 3.3.3 here).

## Results

In the sim with the LiDAR, FAST-LIO2 and SAM3 (motionmatching-g1-deploy's `README_BOX_SIM.md` *Results* has the
tables): picking the box up and putting it down in front worked on the first try in all four runs, the box landing
0.06 to 0.20 m beyond the place target. When the box jumps 0.5 m back as the hands reach it, the regrasp is not
reliable: one run lifted it on the first regrasp, one on the second, four on the third to fifth crouch, and one not in
300 s. The regrasp bends down 0.5 to 0.9 m from the box, and the hands reach it from about 0.5 m. One run of each
scenario (pick9, shift7) ran the port of `1721681`, the others the port of `a41bd3f`. Untested on the robot.

The networks of lmm-g1-box v5.0.1 (2026-11-28) were not run in the sim: the parity checks above say that the driver
plays what the page plays with them. The runs of 2026-11-27 below are of the networks of v5.0 (`--networks v5.0`).
The sets of v5.1 and v5.2temp were each run once in the floor session on 2026-11-29 (`README_BOX_SIM.md` *Results*,
2026-11-29), to see that the driver plays them and that the scan comes from the map: one run a set does not rank
them. `v5.1`, `v5.1-common` and `v5.2-1a` picked the box up, carried it 3 s and put it down. `v5.2-1b` did not take
the put-down over and stood with the box. The three sets with a range scan put the box down after a 1 s carry, on free
floor. After the 3 s carry the session's marker lies at the room's office chair: `v5.2-2` and `v5.2-1a-2` stood with
the box before it, and `v5.2-1b-2` put the box down. With the task's box left in the scan the box left the hands 1.2
and 2.2 s after it rose, and before the driver erased the places the box had been at (`--scan-skip-trail`) it left
the hands after 0.21 to 1.05 m of carry, the robot standing in cells the map kept of the lifted box.

With lmm-g1-box v5.0's six controllers (2026-11-27, `README_BOX_SIM.md` *Results*), the floor pick with a 3 s carry and
the put-down, palm force 40 N: `mm` and `lmm` put the box down in 4 of 4 runs each, two runs a variant. `lmm-one` with
`sbplace` put it down in 4 of 4, and the robot fell once after the release. `lmm-one` with `sbplace-ahead5-palmup6` put
it down in 0 of 3 (two at 40 N, one at 10 N): in two the robot stood in the arrive state of Locomotion 0.48 to 0.53 m
from the marker, outside the 0.4 m of `--place-engage-radius`, and the Box controller did not take the put-down over.
With `--place-engage-radius 0.55` it put the box down in 3 of 3. Not run on the robot with the networks.

With lmm-g1-box v4.2.1 (2026-11-18, `README_BOX_SIM.md` *Results*): with empty hands the robot's torso stood 10 deg back
after POSE started with the data before (on `turn_in_place`) and stands 4 deg forward with v4.2.1's (on
`basic_locomotion_1`). It strafed with its torso 6 to 10 deg back (on `strafe`) and strafes with it 5 to 7 deg forward
(on `locomotion_loops_2`), about as far in 3 s. The floor pick with a 3 s carry and the put-down worked in three runs of
three, each pick on the first crouch and each box upright after the put-down.

With lmm-g1-box v4.2 (2026-11-18, `README_BOX_SIM.md` *Results*): the floor pick with a 3 s carry and the put-down
worked in three runs of three with the defaults and in three of three with the rules before (`--walk-on off --bend-out
leave --foot-land off`), every pick on the first crouch. One box of the six ended on its side (a run with the
defaults), which three runs a side do not pin on the rules: the box hangs tilted in the hands in every run. `C` from
UI 3 while bending down made the robot rise empty-handed in 1.0 s, and `C` while lowering the box made it rise still
holding in 1.0 s, both with no search. The put-down on a 0.5 m table went as before (the box on the table, on its
side). A box that jumps 0.2 m back at the grasp was lifted on the sixth crouch in one run and on the third in another,
as unreliable as before. In both, one bend passed its grasp frame with no grasp, and the controller cancelled it and
took the pick again (`cancel-missed`, which the driver prints).

With lmm-g1-box v4.0.1's defaults (2026-11-16, `README_BOX_SIM.md` *Results*): the box controller takes a pick
0.55 to 0.59 m from the box (1.0 m with v4.0's), and the floor pick, the pick from a 0.5 m stand with the put-down 1 m
to the side (two runs, and two with v4.0's values) and the put-down on a 0.5 m table went as with v4.0. A put-down 0.8 m
ahead of a box on a stand lies behind the stand, where the robot cannot stand: there the box dropped and the robot fell.

With lmm-g1-box v4.0 (2026-11-16, `README_BOX_SIM.md` *Results*): the floor pick and put-down worked with SAM3. With
the sim's true box, a box on a 0.5 m stand was picked with the pick motion solved for that height, and a box was put
down on a 0.5 m table whose height came from the map, where it landed on its side (the box hangs tilted in the hands,
as before the port). SAM3 on the D435i does not see a box on a 0.5 m stand from 2 m: the image's top is 26° below
level.

## Credits

- G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_g1` (license in
  `assets/unitree_g1/LICENSE`).
- Motion data and method: `data/README.md`.
