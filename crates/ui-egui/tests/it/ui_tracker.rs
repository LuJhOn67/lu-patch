//! Headless checks for the Tracker panel and the viewer's track point widgets (egui_kittest, UI
//! logic only: no GPU needed).

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui_kittest::Harness;
use serde_json::json;

fn app() -> EffectcraftApp {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Track", "width": 640, "height": 360, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Target", "width": 80, "height": 80})).unwrap();
    s.execute("layer.select", json!({"layers": ["Plate"]})).unwrap();
    EffectcraftApp::new(s)
}

fn ids(h: &Harness<'_, EffectcraftApp>) -> Vec<String> {
    h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).map(|e| e.id.clone()).collect()
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    egui::Rect::from_min_size(egui::pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3]))
}

#[test]
fn tracker_panel_and_track_point_widgets() {
    let mut h =
        Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_context_setup(effectcraft_ui_egui::framework::install_headless).build_eframe(|_| app());
    h.state_mut().show_panel(PanelKind::Tracker);
    h.run_steps(3);
    let r = rect(&h, "tracker.trackMotion");
    h.input_mut().events.push(egui::Event::PointerMoved(r.center()));
    h.input_mut().events.push(egui::Event::PointerButton {
        pos: r.center(),
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: Default::default(),
    });
    h.input_mut().events.push(egui::Event::PointerButton {
        pos: r.center(),
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: Default::default(),
    });
    h.run_steps(3);
    let st = h.state_mut().session.execute("track.status", json!({})).unwrap();
    assert_eq!(st["tracker"]["name"], "Tracker 1", "{st}");
    h.state_mut().session.execute("track.setPoint", json!({"point": 1, "featureSize": [60, 60], "searchSize": [120, 120]})).unwrap();
    h.state_mut().show_panel(PanelKind::Composition);
    h.run_steps(3);
    let all = ids(&h);
    for want in ["viewer.track.1.feature", "viewer.track.1.search", "viewer.track.1.attach", "viewer.track.1.feature.0", "viewer.track.1.search.2"] {
        assert!(all.iter().any(|i| i == want), "missing {want}");
    }
    let c0 = st["tracker"]["points"][0]["center"].clone();
    let fr = rect(&h, "viewer.track.1.feature");
    let zoom = {
        let a = rect(&h, "viewer.comp");
        a.width() / 640.0
    };
    let from = fr.center() + egui::vec2(15.0, 0.0);
    let to = from + egui::vec2(40.0, 20.0);
    h.input_mut().events.push(egui::Event::PointerMoved(from));
    h.input_mut().events.push(egui::Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    for i in 1..=8 {
        h.input_mut().events.push(egui::Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
        h.step();
    }
    h.input_mut().events.push(egui::Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
    let st = h.state_mut().session.execute("track.status", json!({})).unwrap();
    let c1 = &st["tracker"]["points"][0]["center"];
    let dx = c1[0].as_f64().unwrap() - c0[0].as_f64().unwrap();
    let dy = c1[1].as_f64().unwrap() - c0[1].as_f64().unwrap();
    assert!((dx - 40.0 / zoom as f64).abs() < 1.0 && (dy - 20.0 / zoom as f64).abs() < 1.0, "moved by ({dx}, {dy}) at zoom {zoom}");
    let undo = h.state().session.history.undo.iter().filter(|(l, _)| l == "Move Track Point").count();
    assert_eq!(undo, 2, "one undo step per drag");
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "track.optionsDialog", json!({})).unwrap();
    assert_eq!(h.state().dialog, Some(effectcraft_ui_egui::Dialog::TrackOptions));
    h.step();
    assert!(ids(&h).iter().any(|i| i == "dialog.trackOptions.ok"));
    h.state_mut().dialog = None;
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "track.editTargetDialog", json!({})).unwrap();
    assert_eq!(h.state().dialog, Some(effectcraft_ui_egui::Dialog::TrackTarget));
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: egui::Pos2, to: egui::Pos2) {
    h.input_mut().events.push(egui::Event::PointerMoved(from));
    h.input_mut().events.push(egui::Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    for i in 1..=8 {
        h.input_mut().events.push(egui::Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
        h.step();
    }
    h.input_mut().events.push(egui::Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
}

/// #1067: zoomed out, a default track point's feature region is smaller on screen than the attach
/// point's grab area, which used to swallow every press inside it: the point itself could not be
/// grabbed. Inside the region off its centre moves the point at any zoom; the centre still grabs the
/// attach point.
#[test]
fn zoomed_out_track_point_can_be_grabbed() {
    for mag in [0.25f32, 0.5, 1.0] {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Track", "width": 1920, "height": 1080, "duration": 2})).unwrap();
        s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
        s.execute("layer.select", json!({"layers": ["Plate"]})).unwrap();
        s.execute("track.motion", json!({})).unwrap();
        let mut h = Harness::builder()
            .with_size(egui::vec2(1600.0, 1000.0))
            .with_context_setup(effectcraft_ui_egui::framework::install_headless)
            .build_eframe(move |_| EffectcraftApp::new(s));
        h.state_mut().show_panel(PanelKind::Composition);
        h.run_steps(3);
        h.state_mut().ui.viewer.zoom = Some(mag);
        h.run_steps(3);
        let zoom = rect(&h, "viewer.comp").width() / 1920.0;
        let point = |h: &mut Harness<'_, EffectcraftApp>| h.state_mut().session.execute("track.status", json!({})).unwrap()["tracker"]["points"][0].clone();
        let p0 = point(&mut h);
        let fr = rect(&h, "viewer.track.1.feature");
        let from = fr.center() + egui::vec2(fr.width() * 0.35, 0.0);
        drag(&mut h, from, from + egui::vec2(40.0, 20.0));
        let p1 = point(&mut h);
        let dx = p1["center"][0].as_f64().unwrap() - p0["center"][0].as_f64().unwrap();
        let dy = p1["center"][1].as_f64().unwrap() - p0["center"][1].as_f64().unwrap();
        assert!((dx - 40.0 / zoom as f64).abs() < 1.0 && (dy - 20.0 / zoom as f64).abs() < 1.0, "{mag}×: the point moved by ({dx}, {dy}), {p1}");
        assert_eq!(p1["attachOffset"], p0["attachOffset"], "{mag}×: the attach point moves with the point");
        let fr = rect(&h, "viewer.track.1.feature");
        drag(&mut h, fr.center(), fr.center() + egui::vec2(40.0, 20.0));
        let p2 = point(&mut h);
        assert_eq!(p2["center"], p1["center"], "{mag}×: the centre grabs the attach point, not the point");
        assert_ne!(p2["attachOffset"], p1["attachOffset"], "{mag}×: the centre grabs the attach point");
        // Dragged out of the region, the attach point keeps its full grab area.
        assert_eq!(rect(&h, "viewer.track.1.attach").width(), 12.0, "{mag}×");
    }
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    h.input_mut().events.push(egui::Event::PointerMoved(at));
    for pressed in [true, false] {
        h.input_mut().events.push(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
    }
    h.run_steps(3);
}

/// With a mask selected the panel pins a chosen layer to the surface under it, and a finished run
/// shows its frame counts in the panel and a grid in the viewer.
#[test]
fn surface_pin_section_runs_the_command_and_shows_the_result() {
    use effectcraft_engine::surface_track::{SurfaceEffect, SurfaceReport};
    use effectcraft_engine::track::surface::{FrameSolution, FrameStatus, SurfaceTrack};

    let mut app = app();
    let s = &mut app.session;
    let comp = s.state.active_comp.unwrap();
    let layer = |s: &Session, name: &str| s.active_comp().unwrap().layers.iter().find(|l| l.name == name).unwrap().id;
    let (plate, target) = (layer(s, "Plate"), layer(s, "Target"));
    let region = json!([[100, 80], [400, 80], [400, 280], [100, 280]]);
    s.execute("mask.new", json!({"layer": plate.0, "vertices": region, "closed": true})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(move |_| app);
    h.state_mut().show_panel(PanelKind::Tracker);
    h.run_steps(3);

    // No target chosen yet: the button does nothing.
    click(&mut h, "tracker.surface.track");
    assert!(!h.state().session.is_surface_tracking() && h.state().session.surface_error.is_none());

    // With one, it runs `track.surface`: a flat solid has nothing to follow, so the run says so.
    h.state_mut().ui.tracker_surface_target = Some(target.0);
    h.run_steps(2);
    click(&mut h, "tracker.surface.track");
    for _ in 0..600 {
        if h.state().session.surface_error.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        h.step();
    }
    assert!(h.state().session.surface_error.is_some(), "the button did not run the track: {}", h.state().ui.status);

    // A finished run: the Corner Pin on the target and the report behind it.
    let s = &mut h.state_mut().session;
    s.surface_error = None;
    s.execute("effect.apply", json!({"effect": "ec.distort.cornerpin", "layers": [target.0]})).unwrap();
    let effect = s.active_comp().unwrap().layer(target).unwrap().effects().unwrap().groups().next().unwrap().uid;
    // The pin is found by its name, as after a reopen, so the group must carry the surface name.
    s.execute("prop.renameGroup", json!({"comp": comp.0, "layer": target.0, "prop": effect, "name": effectcraft_engine::surface_track::SURFACE_PIN})).unwrap();
    let frame = |frame, status| FrameSolution {
        frame,
        status,
        confidence: 1.0,
        visible: status == FrameStatus::Tracked,
        features: 40,
        inliers: 40,
        cells: 12,
        rms_px: 0.2,
        corners: [[100.0, 80.0], [400.0, 90.0], [390.0, 280.0], [110.0, 270.0]],
        homography: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    let fd = s.active_comp().unwrap().frame_duration().seconds();
    s.surface_effect = Some(SurfaceEffect { comp, target, effect, hid: false });
    s.surface_last = Some(SurfaceReport {
        comp: comp.0,
        layer: plate.0,
        target: target.0,
        times: vec![0.0, fd],
        track: SurfaceTrack {
            ref_frame: 0,
            analysis_factor: 1,
            frames: vec![frame(0, FrameStatus::Tracked), frame(1, FrameStatus::Lost)],
            cuts: vec![],
            ref_features: vec![],
            skipped_pins: vec![],
        },
    });
    h.run_steps(3);
    let label = |h: &Harness<'_, EffectcraftApp>, id: &str| h.state().auto.find(id).map(|e| e.label.clone());
    let summary = label(&h, "tracker.surface.summary").expect("no summary");
    assert!(summary.contains("Tracked 1") && summary.contains("Lost 1"), "{summary}");
    h.state_mut().show_panel(PanelKind::Composition);
    h.run_steps(3);
    assert_eq!(label(&h, "viewer.surfaceGrid").as_deref(), Some("Surface"));
}
