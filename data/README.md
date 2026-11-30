# Motion data

The databases and the networks that `mm_g1` (the box task's controller, `sonic_g1_box/mm_driver.py`) reads. They are
copies of the files that lmm-g1-box's page loads for its two data variants,
`holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60-ahead5-palmup6` (here `sbplace-ahead5-palmup6`, the page's
default since v4.5.1) and `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60` (here `sbplace`, its default up to
v4.3), with the Locomotion Matching Database `emmboth`, the page's default. Nothing here is regenerated: the files
are copied byte for byte from lmm-g1-box `b2562be` (v5.2temp, 2026-11-29), so this repository runs without lmm-g1-box.

Since `121379f` (v4.2.1) no database changed. v4.3 added the networks of Learned Motion Matching for Locomotion
(`emm_loco/nets/`). v4.5.1 added the second variant, which has the frames and the databases of `sbplace` and its own
`config.json` (the box 5 cm farther than in the data, the shoulders open 0.6 rad, the palms by the height), the key
`pick_heights` in both `config.json` files and the picks solved ahead for those heights (`pick_heights.json` and
`.bin`). v5.0 added the networks of the Box controller of each variant (`nets/`) and one set for both controllers
(`nets_one/`). v5.0.1 added a second release of every network, trained on the same databases with the same features
(a Decompressor of 2 hidden layers, Stepper windows of 40 frames, and in the one set a Stepper of 724 hidden units):
as on the page, `nets/`, `nets_one/` and `emm_loco/nets/` hold the networks of v5.0.1, and those of v5.0 are in the
folders with `_v5.0` after their name, the same files as before (`--networks` of the driver, `LMM_NETWORKS` in
`mm_g1/sim.py`). v5.1 and v5.2temp added seven more sets, all for the default variant with one set of networks for
both controllers (`sbplace-ahead5-palmup6/nets_one_v5.1/` and the folders after it in the table), and changed no file
that was there. A set with a range scan has the Decompressor and the Stepper of the set it is made from, file for
file, a Projector of its own and the scan's encoder (`one_scan.bin`). The page's `evaluate.json`, `goal.json` and
`scan_examples.json` of these folders (its own measurements and the examples of its Goal and range scan page) are not
copied: nothing here reads them. The training record of every network (hardware, seed, optimizer, updates, measured times, the W&B
run) is in the `nets.json` next to it, as lmm-g1-box wrote it.

Since `51f3eae` (v4.0) two more things changed. v4.2 took `nlatent`, the latent size of the Learned Motion Matching networks that
the page removed then, out of `sbplace/config.json`. v4.2.1 left the EMM takes `strafe` and `turn_in_place` out of
`emm_loco/`: 14 takes stay, 106,584 frames with their mirrors (119,996 before). The retargeting of the two has the
pelvis about 19 deg back and the waist pitch about 27 deg forward in every frame, and SONIC release holds the waist
pitch near 0 and follows the pelvis, so on them the robot stood, strafed and turned with its torso leaning back.
Strafing and turning in place now play from the other takes. Before
2026-11-16 `sbplace/` held the variant `holosoma-v3-box338x335x360-apv4-scenebox-sbplace-angle60` (lmm-g1-box
`a41bd3f`, ApproachPick v4 with the SceneBot pick). `emm_carry/` and `robot.*` are the same in both.

| here | lmm-g1-box `web/data/` | what it holds |
|---|---|---|
| `sbplace/config.json` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60/config.json` | the variant: clips, ranges, feature layout, box size, controller settings |
| `sbplace/mm_box.bin` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60/mm_box.bin` | the Box Matching Database: 12,832 frames in 62 ranges, the picks of the ApproachPick v5 `xy_yaw` clips (the pick indexed once) and one place |
| `sbplace/mm_pose.bin` | `holosoma-v3-box338x335x360-apv5-good2-angle60/mm_pose.bin` | the Animation Database the variant shares with `apv5-good2-angle60` (`shares` in lmm-g1-box's `lmm/variants.py`) |
| `sbplace/mm_loco.bin` | `holosoma-v3-box338x335x360-apv5-good2-angle60/mm_loco.bin` | the variant's own Locomotion Matching Database (`--loco nsm`), shared the same way |
| `sbplace/pick_heights.json`, `.bin` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60/pick_heights.*` | the pick and the place solved ahead by the page's `tools/bake_pick.mjs` for a box 0 to 50 cm above the floor every 5 cm: 11 heights, 22 clips, their rows of the Animation Database as float32 |
| `sbplace/nets/` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60/nets/` | Learned Motion Matching, the Box controller: `box_projector.bin`, `box_stepper.bin`, `box_decompressor.bin` (float16) and `nets.json` (the feature layout, the conditioning, the stances, the training records) |
| `sbplace/nets_one/` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60/nets_one/` | Learned Motion Matching, one set for Locomotion and the Box controller: `one_projector.bin`, `one_stepper.bin`, `one_decompressor.bin`, `nets.json` |
| `sbplace/nets_v5.0/`, `nets_one_v5.0/` | the same folder, `nets_v5.0/`, `nets_one_v5.0/` | the two sets of v5.0, with the same file names (`--networks v5.0`) |
| `sbplace-ahead5-palmup6/config.json` | `holosoma-v3-box338x335x360-apv5-good2-sbplace-angle60-ahead5-palmup6/config.json` | the second variant: `sbplace`'s config with `box_ahead_m` 0.05, `shoulder_open_rad` 0.6 and `palm_up` (6 cm on the floor, as the data from 0.4 m). Its frames and databases are `sbplace/`'s (`VARIANTS` in `mm_g1/database.py`) |
| `sbplace-ahead5-palmup6/pick_heights.json`, `.bin` | the same folder, `pick_heights.*` | its picks solved ahead: the 11 heights times the 9 palm shifts its palms by the height gives at them (0 to 6 cm every 0.75 cm), 198 clips, since a put down keeps the shift its box was picked up with |
| `sbplace-ahead5-palmup6/nets/`, `nets_one/` | the same folder, `nets/`, `nets_one/` | its networks, as `sbplace`'s. Their Decompressor learned its picks solved ahead (11 heights, 9 palm shifts). The box 5 cm farther is not in them: the controller applies it |
| `sbplace-ahead5-palmup6/nets_v5.0/`, `nets_one_v5.0/` | the same folder, `nets_v5.0/`, `nets_one_v5.0/` | its two sets of v5.0 |
| `sbplace-ahead5-palmup6/nets_one_v5.1/` | the same folder, `nets_one_v5.1/` | `--networks v5.1`, which the page opens this variant with `lmm-one` with since v5.1: the 15 features that both controllers have stand once in an input (`index` of `nets.json`) |
| `sbplace-ahead5-palmup6/nets_one_v5.1_common/` | the same folder, `nets_one_v5.1_common/` | `--networks v5.1-common`: as v5.1 with one normalization of those 15 features (`gain`, `shift` of `nets.json`) |
| `sbplace-ahead5-palmup6/nets_one_v5.2_1a/`, `nets_one_v5.2_1b/` | the same folder, the same names | `--networks v5.2-1a`, `v5.2-1b`: the goal in every frame (`goal` of `nets.json`), a Decompressor with one more output that says which Matching Database a frame is from |
| `sbplace-ahead5-palmup6/nets_one_v5.2_2/`, `nets_one_v5.2_1a_2/`, `nets_one_v5.2_1b_2/` | the same folder, the same names | `--networks v5.2-2`, `v5.2-1a-2`, `v5.2-1b-2`: v5.1, v5.2-1a and v5.2-1b with a Projector that also reads a range scan (`scan` of `nets.json`, the encoder in `one_scan.bin`) |
| `emm_loco/nets/` | `emm_loco/holosoma-v3/nets/` | Learned Motion Matching, Locomotion (the EMM takes, empty-handed and carrying): `loco_projector.bin`, `loco_stepper.bin`, `loco_decompressor.bin`, `nets.json`. `--backend lmm` runs it beside a variant's `nets/` |
| `emm_loco/nets_v5.0/` | `emm_loco/holosoma-v3/nets_v5.0/` | the Locomotion set of v5.0 (the page's set of v4.3), which `--backend lmm --networks v5.0` runs beside a variant's `nets_v5.0/` |
| `physics/scene.xml`, `physics/sonic.json` | `physics/scene.xml`, `physics/sonic.json` | the simulated G1 of the page's physical mode (GR00T-WholeBodyControl's), which the pick motion's whole-body IK solves on |
| `emm_loco/` | `emm_loco/holosoma-v3/` | 14 of the 16 EMM locomotion takes retargeted with holosoma v3 (`strafe` and `turn_in_place` left out since v4.2.1): Locomotion Matching Database and its poses |
| `emm_carry/` | `emm_carry/` | the EMM carry spans, the same way |
| `robot.json` | `robot.json` | the G1's bodies and joints for forward kinematics and the foot locking |
| `robot.bin` | `robot.bin` | the G1's meshes, which the database page (`web/`) draws |
| `HOLOSOMA-LICENSE.txt`, `G1-LICENSE.txt` | the same names | the licenses below |
| `physics/G1-SONIC-LICENSE.txt` | `assets/g1_sonic/LICENSE` | the license of the simulated G1 |

`emmboth` is built at load time from `emm_carry/` (taken while the robot holds the box) and `emm_loco/` (with empty
hands), as the page builds it.

## SHA-256

```
85457729b12a8e5690d51bf315d066544871ee035cc66f2f5ff43adfe52fb7af  sbplace/config.json
1e9fcc2d7a802dd0e0412529518f0b421704ce557d98d6d3c72c0382159e0e2a  sbplace/mm_box.bin
b15661ed3c7a2e02c57adfa8de892ebab14043573a5962a1d425598461105d4f  sbplace/mm_loco.bin
065ad6ead90cca2e5ff338875abe86987c7085dfefa3263fd0b20507d2e9f16a  sbplace/mm_pose.bin
1cb1bf45eb9dd41c00d05c124795936460f722ca2132ca4740b7eeebc64a4b86  sbplace/pick_heights.json
ba735613f8ca33e098859a301e7bc1f3c0644eeee3dd5c3a927519989a862287  sbplace/pick_heights.bin
bd55afc2643359ae4fd5f8edac88fd7f40c61abd1a8c2460af510e3a48f7068b  sbplace/nets/nets.json
f24c4e7a200a1c1a48f6683395834acfd217ec346a18f11660f1ac3d4cde39a4  sbplace/nets/box_projector.bin
7cb7cad11e4e55422f05baa7c1253fe9d813586488180a1eb971c1e968693471  sbplace/nets/box_stepper.bin
d103b059d639f21c2693e2d455e1fbeed6b58ec254bf9e15d226c92698d3386a  sbplace/nets/box_decompressor.bin
40f99b997ce3c7b9eaeac367537df2ae610d91bf329cdb07bee0467619cca32f  sbplace/nets_v5.0/nets.json
e704dd8fedefc713bb63525b3cad1b90083ac76d563e30a514883484728179bb  sbplace/nets_v5.0/box_projector.bin
2f20362e560d5de451acb641eb62c8dce89ff2852eebb828fc3e99a1a2783951  sbplace/nets_v5.0/box_stepper.bin
bf37b7d34133dafb9f8e875bc2cf4bb5cd6a564942cbc41c5fcc9caa3e3e081c  sbplace/nets_v5.0/box_decompressor.bin
851017277a126cbba1c3582403323b939fd19a8b25e52aebd8233a480a5aab74  sbplace/nets_one/nets.json
81e9aa90558ba4158d7a17bbdaf52673b73a614314a59f5f073d47b0ceb59ce4  sbplace/nets_one/one_projector.bin
d6b119084ca7d363b1991a18d73ea0bb93859e519c5e804b733781068bc564c1  sbplace/nets_one/one_stepper.bin
8123d7be7c614aee9681650b137727a23aa16d5a906d257f994771ab3714b89b  sbplace/nets_one/one_decompressor.bin
f3a6363d824a06ccf5352ffd062b6977f5027d75ae293162f493331217ca73ab  sbplace/nets_one_v5.0/nets.json
b34672107bfdfe6914b944024b35f30800ef6c4c233299c4334e157312f5b0d9  sbplace/nets_one_v5.0/one_projector.bin
9edfb0cb9070cb5a1b0f696974a6350fca7ce913e7a794315bcc80002795a741  sbplace/nets_one_v5.0/one_stepper.bin
e1bab5cbbb756060ecd35debcef630ac29023c210f50c2f9d01d2569fb144031  sbplace/nets_one_v5.0/one_decompressor.bin
0c9df85cbffc247ed91030f4964ccf8994667246b5f09c098b1789f22a294fc4  sbplace-ahead5-palmup6/config.json
61125b793249d0fe8d0349c6b75b07ee50fb4e32a88e0ab34069c9e1a25d8962  sbplace-ahead5-palmup6/pick_heights.json
d75f8cf34a2b016cf04f256eb52116f2920d4e78477f28ad2449371bfaddc295  sbplace-ahead5-palmup6/pick_heights.bin
7b8aa3e3303ea8c89abb8f7e9df1e52fb86ea5273a2cd1ffb62dde9460d07dbb  sbplace-ahead5-palmup6/nets/nets.json
8a116df8049a2b9a91f17f57236266bb7bd71b6f09b8ffc213219a523b97db39  sbplace-ahead5-palmup6/nets/box_projector.bin
f986af3988a21747191675e856965b38f516680a87101fb89ecc430cfe151f07  sbplace-ahead5-palmup6/nets/box_stepper.bin
f4c43b646fbb4c5ad80e8dbdaae88fdc57a245cb9a08dc42c7f807f2f550e2c1  sbplace-ahead5-palmup6/nets/box_decompressor.bin
0219d3fb43ada70ca22b34c7f30c9a01bdbd29784aec445dbab57306f5d71336  sbplace-ahead5-palmup6/nets_v5.0/nets.json
664cbdee21ad0715d518cd716ba20dc45391a50d7bccc0e84a5eeb9f030e0d82  sbplace-ahead5-palmup6/nets_v5.0/box_projector.bin
3eab2029c5922e90b13e0b7d923a41124d18fc9371c929425bb8bfb3da0e0126  sbplace-ahead5-palmup6/nets_v5.0/box_stepper.bin
9a00957dfe5961b8bb9c6b75c3abfab3a3d070153f94e2df960754a0c121a4aa  sbplace-ahead5-palmup6/nets_v5.0/box_decompressor.bin
aeb6cc1afcd94419a0ed930c92ca8d8a404fad6f66e9517002c5f134a7b4c81b  sbplace-ahead5-palmup6/nets_one/nets.json
73d778a2318a82b63789972173069b0bcc07bdbac31b488209a16da97c393c68  sbplace-ahead5-palmup6/nets_one/one_projector.bin
412d29adc67af5759e0b3cf40cfa7930bd1392668cbea36d7d89d8ef89c77d20  sbplace-ahead5-palmup6/nets_one/one_stepper.bin
fd9a3c1813cb13a929a8e1327d849b2d554444d1ae0ad516b494eded9924dcd9  sbplace-ahead5-palmup6/nets_one/one_decompressor.bin
45253ab89e3473ced376d3d6c31ecf164776a9e8c74fa72dd37a31746bccc1fa  sbplace-ahead5-palmup6/nets_one_v5.0/nets.json
883d1f6e647534e94e5c34f2f1a9198715f37bf9a0e8426b1aab28d3070b020b  sbplace-ahead5-palmup6/nets_one_v5.0/one_projector.bin
46ef436a4da899bc8c8bdb074f769487ee382b6cac06af6047fc3501323f9713  sbplace-ahead5-palmup6/nets_one_v5.0/one_stepper.bin
c2682824bfec609f67a8af6f6f504deaa3eef15e98cc87dbfd01ef3b5c6d1206  sbplace-ahead5-palmup6/nets_one_v5.0/one_decompressor.bin
47962b96bdf989809f73c26181cf4d9b3beeb60b55c9bc2b11d6efc4c84d9e87  sbplace-ahead5-palmup6/nets_one_v5.1/nets.json
00a01481878834c7c9207988c9bd658dfc8660d80973b8a23c6b73aa9df9eff1  sbplace-ahead5-palmup6/nets_one_v5.1/one_projector.bin
4c9057a287e85705beb6a1cdf31b5abc186d0cf336dcd37fbe259d8db6667442  sbplace-ahead5-palmup6/nets_one_v5.1/one_stepper.bin
c1bfbe846ad0617597a9af96558d97e59aaa29a18d1349c62019be69bebab3df  sbplace-ahead5-palmup6/nets_one_v5.1/one_decompressor.bin
ca6113fa91d06d34d3d77cfe3e122d5973a931727d4aab0f54d4354d2ae59062  sbplace-ahead5-palmup6/nets_one_v5.1_common/nets.json
7b82cc63b98c1b7e5e5afdff55fd011da9d6b0f39f4728543cfece180ccdf7eb  sbplace-ahead5-palmup6/nets_one_v5.1_common/one_projector.bin
ab5f96f47593e9fcb9387afbaa530d631374b0542f93bcae77733ed88db0bb1b  sbplace-ahead5-palmup6/nets_one_v5.1_common/one_stepper.bin
59b4e4347c041f43b7e8efb9fa5f0f9f638139ba69a9c2194c0c71ba6567aaa1  sbplace-ahead5-palmup6/nets_one_v5.1_common/one_decompressor.bin
22e9efbdd745ed155bee13d2108bbce5bafc9a4547b806838ff3d07117a3b135  sbplace-ahead5-palmup6/nets_one_v5.2_1a/nets.json
31ac58d7a0a2da85200568dc0f254de12aa64d37a46da10e13e51672a63c1e7d  sbplace-ahead5-palmup6/nets_one_v5.2_1a/one_projector.bin
1a8bcd9c8136329a4641a8df5957b1a49e3bd1e1f5c7ddb610b825eacc3db01e  sbplace-ahead5-palmup6/nets_one_v5.2_1a/one_stepper.bin
e866f199e85a1281a3e675dba95ef291889ff2957b8bf491f657f9231f8a3091  sbplace-ahead5-palmup6/nets_one_v5.2_1a/one_decompressor.bin
97ebf2df323572a4d5a30c5e2527d78986c53b0d22e544eab8d0e280b3d07600  sbplace-ahead5-palmup6/nets_one_v5.2_1b/nets.json
0c16d4669e6a48722bec198da9ecfcad2d48385d4e254038c1d3b3d88ba1a85c  sbplace-ahead5-palmup6/nets_one_v5.2_1b/one_projector.bin
acda66ee2a278346f7bbd5c5af43f72ffb822b70a3a59a73a5505a62a46627de  sbplace-ahead5-palmup6/nets_one_v5.2_1b/one_stepper.bin
321d7fdc75b4fea1e8c667c3d8b6871cadeb4527f0f59c4b2439309974db21b4  sbplace-ahead5-palmup6/nets_one_v5.2_1b/one_decompressor.bin
1428f45b2669d3656a81b1a1d0ef5eebe04bc56720cd0e6392405c21fcc7e331  sbplace-ahead5-palmup6/nets_one_v5.2_2/nets.json
97e0f06d9a5ebd403003db85ebdff9297f419fb09a630abc9a7bfd1fdf7c5b3c  sbplace-ahead5-palmup6/nets_one_v5.2_2/one_projector.bin
4c9057a287e85705beb6a1cdf31b5abc186d0cf336dcd37fbe259d8db6667442  sbplace-ahead5-palmup6/nets_one_v5.2_2/one_stepper.bin
c1bfbe846ad0617597a9af96558d97e59aaa29a18d1349c62019be69bebab3df  sbplace-ahead5-palmup6/nets_one_v5.2_2/one_decompressor.bin
8e3a124289fa2b401d639c5255a1ce4d0582f90bc390fa8680a8e3a230178b9f  sbplace-ahead5-palmup6/nets_one_v5.2_2/one_scan.bin
1979bbc98ef32e093034fbd43127620c7d93c8db8d7ae15cc1a68345d5372515  sbplace-ahead5-palmup6/nets_one_v5.2_1a_2/nets.json
b2f9ca99be82e8e0070e1dc7e08c36b13c5b052fe43689fdcca5c72d4f6ba0fc  sbplace-ahead5-palmup6/nets_one_v5.2_1a_2/one_projector.bin
1a8bcd9c8136329a4641a8df5957b1a49e3bd1e1f5c7ddb610b825eacc3db01e  sbplace-ahead5-palmup6/nets_one_v5.2_1a_2/one_stepper.bin
e866f199e85a1281a3e675dba95ef291889ff2957b8bf491f657f9231f8a3091  sbplace-ahead5-palmup6/nets_one_v5.2_1a_2/one_decompressor.bin
91095649c3d6e5d89bcef17d34f7cb4d9dbe94f8ab676f919f1136a5ca857376  sbplace-ahead5-palmup6/nets_one_v5.2_1a_2/one_scan.bin
bef18fd06706bf3c42fa194fd75d50772578c856fe924f5d89de3fa0602a8333  sbplace-ahead5-palmup6/nets_one_v5.2_1b_2/nets.json
276b596b76e6b62afeaa3be2b4f524a6a2495a4d5a1aec2e559c3bfc15e58ec4  sbplace-ahead5-palmup6/nets_one_v5.2_1b_2/one_projector.bin
acda66ee2a278346f7bbd5c5af43f72ffb822b70a3a59a73a5505a62a46627de  sbplace-ahead5-palmup6/nets_one_v5.2_1b_2/one_stepper.bin
321d7fdc75b4fea1e8c667c3d8b6871cadeb4527f0f59c4b2439309974db21b4  sbplace-ahead5-palmup6/nets_one_v5.2_1b_2/one_decompressor.bin
6c98170cc0f5fc272a223286126dad400b89def5bcfadde9729076f0e049b7a2  sbplace-ahead5-palmup6/nets_one_v5.2_1b_2/one_scan.bin
c895820b6f6f9e34219d8ce966bf2ebe864edc1b2d9e17715b020da7da02e995  emm_loco/nets/nets.json
6981be1a72b4df2afdadc6cdafc5b58fd2a308e248566b901ccd88ee17ee70ee  emm_loco/nets/loco_projector.bin
b4bd74af2dc8995118905c55d9d60bb4aa7968cf14fafc505d70ebe684a809b9  emm_loco/nets/loco_stepper.bin
c9d6e49674a9bc4e2a7081a646421ea528f3334727c9290e516dcc8f363d5559  emm_loco/nets/loco_decompressor.bin
fdfaa7220f4acaee2a191047e539d075251b8cbf2d9d06f71f566e0920a547a8  emm_loco/nets_v5.0/nets.json
77c531b2d38991837f2a5ea253c24a893ec7e2a5ff4a663596cca26d5792597c  emm_loco/nets_v5.0/loco_projector.bin
145191b0f9c2ad65c423a029f63a182df6117fb34330d0cd54c79c2997a8a6b1  emm_loco/nets_v5.0/loco_stepper.bin
d6f1ce83a9789f12c27eca9595a76966981aa850af77f3a1812988c7377911e6  emm_loco/nets_v5.0/loco_decompressor.bin
04b246b6d9cc724a11d3d7bdff9b189508f54223c61985f26a490036f0f6a0cc  physics/scene.xml
ea2d0abeaec9530bf0fb4f83db7ae24116723b19a44ed779880c8d2a77fbb745  physics/sonic.json
24ab66be50d1aca4fc5e029ef76ce4ceaac6557ea21665caf4b140695a76ffee  physics/G1-SONIC-LICENSE.txt
579c0cc361143d66de7886c0328095940035c750ecfec18e0a41bf57123a79f6  emm_loco/config.json
7a17d3ec85b96f0124ed5cff824783c2fcd7da5e6cc054f0b55f9778934e356a  emm_loco/mm_loco.bin
63a056d545fa64422ade19544a906c5d1402fd4cef761d7153fea3e906f64909  emm_loco/mm_pose.bin
62ed3f56c5dde207976cd0fd411367cd04c451b96689da46c8aa693f628073ad  emm_carry/config.json
480b0af91ffc75d9a6e33115f2e443cceb094d83a2c805729172b4b8ee95fcb0  emm_carry/mm_loco.bin
4667537e84f730e8f0b2356835f6724175a8ad05b1018f9bbf7dcadde35984a1  emm_carry/mm_pose.bin
a80dc63a59a859e92a3a288420bdeada19fb52fbf18277d99e7db6978ef2bec9  robot.json
6fc851dd97ec61b3cb4c6f10cb44ee4b5a822be868caba039103abdda7fba2ed  robot.bin
09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b  HOLOSOMA-LICENSE.txt
84aac59fd3246e3ddc49d1387644e8fcf43b0def4f0b9fe687f372e90446df2d  G1-LICENSE.txt
```

`cd data && sha256sum -c` with these lines checks a copy.

## Where the motions come from, and their terms

* Locomotion (`emm_loco/`, `emm_carry/`): the locomotion takes of J. L. Ponton, S. Andrews, C. Andújar, N. Pelechano,
  *Environment-aware Motion Matching*, ACM TOG (SIGGRAPH Asia 2025), data on
  [Zenodo](https://zenodo.org/records/17220516), CC BY 4.0. Retargeted to the G1.
* The picks (`sbplace/mm_box.bin`): the ApproachPick v5 clips of holosoma-jh (branch `approach-pick-v5`, reassembled
  at `8f2fc861`). Their walks are Kimodo-G1 walks timed as the page's controller walks to the stance, and each ends in
  the pick `good2-ori` of lmm-g1-box's pick editor, an edit of the pick of clip 11 of the SceneBot web demo
  ([ericcsr.github.io/scenebot](https://ericcsr.github.io/scenebot/)), S. Chen, S. Zhao, Z. Wu, J. Li et al.,
  *SceneBot: Contact-Prompted General Humanoid Whole Body Tracking with Scene-Interaction*. The place is the same pick
  played backward. The SceneBot demo files have no stated license, so these frames are not covered by the licenses
  here.
* `sbplace/mm_pose.bin` and `sbplace/mm_loco.bin` also hold the Neural State Machine episodes of the variant
  (Starke et al. 2019, CC BY-NC 4.0, non-commercial use only).
* Retargeting: holosoma (Apache 2.0, `HOLOSOMA-LICENSE.txt`).
* Robot model (`robot.json`, `robot.bin`): the Unitree G1 description, BSD 3-Clause (`G1-LICENSE.txt`).
* The simulated G1 (`physics/scene.xml`, `physics/sonic.json`): from
  [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl), Apache 2.0 for the code and the
  model files (`physics/G1-SONIC-LICENSE.txt`, which also carries the NVIDIA Open Model License of SONIC's weights,
  none of which are here).
* Method: [orangeduck/Motion-Matching](https://github.com/orangeduck/Motion-Matching) (MIT), as ported in
  lmm-g1-box's `web/js/` and from there to `mm_g1/`.
