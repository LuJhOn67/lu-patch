# lu-patch: EffectCraft مع تتبّع الأسطح وNVENC / EffectCraft with surface tracking and NVENC

## العربي

**هذا فورك غير رسمي من [storytold/effectcraft](https://github.com/storytold/effectcraft)** (التوثيق الأصلي بملف `README.upstream.md`). غير تابع للمشروع الأصلي ولا معتمد منه. الرخصة نفسها: Apache-2.0 / MIT.

### التحميل
نسخة ويندوز جاهزة بصفحة [Releases](https://github.com/LuJhOn67/lu-patch/releases): فك الضغط وشغّل `effectcraft.exe`. ما تحتاج تنصيب.

### تتبّع السطح من الواجهة
1. ارسم قناعاً على الحايط بفريم واضح، وخلي وضعه None.
2. حط طبقة الكلمة بمكانها على الحايط بنفس الفريم.
3. حدّد القناع، وافتح لوحة Tracker، واختار الكلمة بقسم **Surface Pin**، واضغط **Track Surface**.

### شنو بيه
1. **تتبّع السطح المستوي (`Planar Surface`)**: ترسم مضلعاً على حايط أو أرضية بفريم واضح، وتحط كلمة أو صورة بمكان تختاره، فتلتصق بالسطح حتى وقت لفّات الكاميرا السريعة والوميض والشرر. التتبّع مستقل عن زوايا الكلمة.
   - يحسب تحويل منظور (Homography) مقاوم للنقاط الشاذة، ويرفض الحلول غير المنطقية.
   - لما يضيع السطح (انفجار، حجب) يعلّمه مفقود ويلقاه من جديد بدون ما يقفز لسطح ثاني، وما يدّعي دقة وقت الحجب الكامل.
   - يفصل عند القطّات، ويقبل تصحيحاً يدوياً (pins) يعيد حل الجزء بين أقرب مرجعين.
   - أوامر: `track.surface` (يكتب `Corner Pin`، ويخفي الكلمة وقت ما السطح مو موثوق)، و`track.surfaceExport` (JSON: الزوايا والثقة وحالة كل فريم)، و`track.stop` للإلغاء. كلها تشتغل من سطر الأوامر، والتراجع خطوة وحدة.
   - الكود: `crates/track/src/surface.rs` و`crates/engine/src/analysis/surface_track.rs`.
2. **تصدير NVENC (تجريبي)**: يشغّل `ffmpeg` خارجياً (`h264_nvenc` و`hevc_nvenc` و`av1_nvenc`) على كرت NVIDIA بدل الـ encoders الداخلية. يتفعّل بـ `EFFECTCRAFT_ENCODER=nvenc`، ويرجع للـ encoders الداخلية إذا ffmpeg ما اشتغل. ما تحقق منه كاتب هذا الملف على كرت فعلي.

### شنو ما اشتغل أو ما انختبر (بصراحة)
- قسم الواجهة بلوحة Tracker جديد: أقنعة الاستبعاد والتصحيح اليدوي (pins) بعدها بالأوامر بس.
- يشتغل على الأسطح **المستوية** وبتفاصيل واضحة. الحايط الأملس الغامق أو الجسم الثلاثي الأبعاد ما ينتتبّع زين.
- القياس على لقطات ألعاب فقط (فيديوين). نسبة الفريمات الصالحة مقابل المتتبّع القديم: الحايط الأحمر 92% مقابل 14%، ومقطع CS2 حايط الدرج 94% مقابل 67%، بس 4 مقاطع من 8 بقت ضعيفة. الأرقام مو ضمان للقطات ثانية.
- الثقة (`confidence`) مو دايماً صادقة: لقينا فريمات علّمها موثوقة والقياس المستقل لقى انزلاقاً بيها.

### البناء والتجربة
```
cargo build --release -p effectcraft -p effectcraft-cli
cargo test -p effectcraft-track --lib surface
cargo test -p effectcraft-engine --lib tests::track
```
مثال أوامر (ملف JSON تشغّله بـ `effectcraft-cli run --commands steps.json`):
```json
[
  {"command": "file.import", "params": {"paths": ["clip.mp4"], "importAs": "composition"}},
  {"command": "project.select", "params": {"items": ["clip.mp4"]}},
  {"command": "file.newCompFromSelection", "params": {}},
  {"command": "layer.newSolid", "params": {"width": 300, "height": 120, "color": "#ffffff"}},
  {"command": "track.surface", "params": {"layer": "#2", "target": "#1",
     "region": [[720,228],[1248,228],[1248,540],[720,540]],
     "corners": [[800,300],[1100,300],[1100,420],[800,420]],
     "ref": 22.0, "start": 22.0, "end": 22.6, "wait": true}},
  {"command": "track.surfaceExport", "params": {"path": "surface.json"}}
]
```
أداة القياس على لقطاتك: `cargo run --release -p effectcraft-track --example surface_eval -- <مجلد>` (شوف التعليق بأول الملف `crates/track/examples/surface_eval.rs`).

### الفروع
- `lu-patch` (الافتراضي): هذا الملف.
- `surface-track`: التتبّع وNVENC بدون README، ومنه ينبني أي طلب دمج.
- `nvenc-wip`: شغل NVENC القديم.

---

## English

**This is an unofficial fork of [storytold/effectcraft](https://github.com/storytold/effectcraft)** (the original README is `README.upstream.md`). It is not affiliated with or endorsed by the upstream project. Same licence: Apache-2.0 / MIT.

### Download
A ready Windows build is on the [Releases](https://github.com/LuJhOn67/lu-patch/releases) page: unzip and run `effectcraft.exe`. No installer.

### Surface tracking from the interface
1. Draw a mask on the wall on a clear frame and set its mode to None.
2. Put the word layer in place on the wall on the same frame.
3. Select the mask, open the Tracker panel, choose the word under **Surface Pin**, and press **Track Surface**.

### What is in it
1. **Planar surface tracking**: draw a polygon on a wall or floor on a clear frame, place a word or image anywhere on that surface, and it stays stuck through fast camera turns, flicker and sparks. The tracking area is independent from the text corners.
   - Robust homography (RANSAC plus weighted refinement) with checks that reject impossible solutions.
   - When the surface is lost (explosion, occlusion) frames are marked lost and the surface is found again without jumping to another one; no precision is claimed during a full blackout.
   - Cut detection, and manual pins that re-solve the part between the nearest two references.
   - Commands: `track.surface` (writes a `Corner Pin`, optionally hides the layer where the surface is not trusted), `track.surfaceExport` (JSON with corners, confidence and per-frame status), `track.stop` to cancel. All work from the CLI; one undo step.
   - Code: `crates/track/src/surface.rs`, `crates/engine/src/analysis/surface_track.rs`.
2. **NVENC export (experimental)**: pipes frames to an external `ffmpeg` (`h264_nvenc`, `hevc_nvenc`, `av1_nvenc`) on an NVIDIA card instead of the built-in encoders. Enabled with `EFFECTCRAFT_ENCODER=nvenc`; falls back to the built-in encoders if ffmpeg fails. The author of this file has not verified it on a real card.

### What did not work or is not tested (honestly)
- The Tracker panel section is new: exclusion masks and manual pins are still command-only.
- It works on **planar** surfaces with clear detail. A dark smooth wall or a 3D object is not tracked well.
- Measured on game footage only (two videos). Share of valid frames, new tracker vs the old one: red wall 92% vs 14%, a CS2 stair wall 94% vs 67%, but 4 of 8 clips stayed weak. These numbers are not a promise for other footage.
- `confidence` is not always honest: some frames marked trusted were found to slip by an independent measurement.

### Build and try
```
cargo build --release -p effectcraft -p effectcraft-cli
cargo test -p effectcraft-track --lib surface
cargo test -p effectcraft-engine --lib tests::track
```
A command file (run with `effectcraft-cli run --commands steps.json`) is shown in the Arabic section above. The measuring tool for your own footage is `cargo run --release -p effectcraft-track --example surface_eval -- <folder>` (see the header of `crates/track/examples/surface_eval.rs`).

### Branches
- `lu-patch` (default): this file.
- `surface-track`: tracking and NVENC without the README; any pull request is built from it.
- `nvenc-wip`: the older NVENC work.
