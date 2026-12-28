use super::{
    JOB_HOOK_PARENTS, JOB_HOOKS, ModEvent, error_meaning, load_folders, load_from, named_job_hooks,
    quiet_job_hooks,
};
use std::path::{Path, PathBuf};

/// The switches `set` gives, read as `load_mods` reads them.
fn env<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |key| set.iter().find(|(k, _)| *k == key).map(|(_, v)| (*v).to_owned())
}

#[test]
fn a_damaged_mod_fails_without_a_box_and_leaves_the_error_mode() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetThreadErrorMode() -> u32;
    }
    let path = std::env::temp_dir().join(format!("larp-damaged-mod-{}.dll", std::process::id()));
    std::fs::write(&path, b"not a library").unwrap();
    // SAFETY: plain query.
    let before = unsafe { GetThreadErrorMode() };
    // ERROR_BAD_EXE_FORMAT
    assert_eq!(super::load_library(&path), Err(193));
    // SAFETY: plain query.
    assert_eq!(unsafe { GetThreadErrorMode() }, before);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn mods_turn_off_the_job_hooks_the_user_did_not_set() {
    let off = quiet_job_hooks(env(&[("LARP_JOB_FUTEX", "1")]), None, None);
    assert!(!off.contains(&"LARP_JOB_FUTEX"));
    assert!(off.contains(&"LARP_TTAS_SPINFIX"));
    assert_eq!(off.len(), JOB_HOOKS.len() - 1);
    assert!(quiet_job_hooks(env(&[]), Some("1"), None).is_empty());
    // An empty value is not a choice: the hook is turned off with the rest.
    assert_eq!(quiet_job_hooks(env(&[("LARP_JOB_FUTEX", " ")]), None, None), JOB_HOOKS);
    // A hook the user turned off stays theirs (it is already off).
    assert!(!quiet_job_hooks(env(&[("LARP_JOB_FUTEX", "0")]), None, None).contains(&"LARP_JOB_FUTEX"));
}

#[test]
fn each_job_hook_alone_keeps_only_itself_and_what_it_acts_through() {
    for &hook in JOB_HOOKS {
        let off = quiet_job_hooks(env(&[(hook, "1")]), None, None);
        let parent = JOB_HOOK_PARENTS.iter().find(|(child, _)| *child == hook).map(|&(_, parent)| parent);
        let kept: Vec<&str> = JOB_HOOKS.iter().copied().filter(|key| !off.contains(key)).collect();
        let mut expected = vec![hook];
        expected.extend(parent);
        expected.sort_unstable_by_key(|key| JOB_HOOKS.iter().position(|k| k == key));
        assert_eq!(kept, expected, "{hook} alone");
    }
    // The descriptor wait is placed by the join wake: asking for it keeps both.
    let off = quiet_job_hooks(env(&[("LARP_JOINWAKE_5DF640", "on")]), None, None);
    assert!(!off.contains(&"LARP_JOIN_WAKE") && !off.contains(&"LARP_JOINWAKE_5DF640"));
    assert_eq!(off.len(), JOB_HOOKS.len() - 2);
    // Unless the user turned the parent off themselves, or the child off.
    let off = quiet_job_hooks(env(&[("LARP_JOINWAKE_5DF640", "1"), ("LARP_JOIN_WAKE", "0")]), None, None);
    assert_eq!(off.len(), JOB_HOOKS.len() - 2);
    assert!(quiet_job_hooks(env(&[("LARP_JOINWAKE_5DF640", "off")]), None, None).contains(&"LARP_JOIN_WAKE"));
    // A named list still only narrows what is turned off.
    assert!(quiet_job_hooks(env(&[("LARP_JOINWAKE_5DF640", "1")]), None, Some("JOIN_WAKE")).is_empty());
}

#[test]
fn a_named_list_turns_off_only_those_job_hooks() {
    // Isolate the spin fix: every other hook stays on.
    assert_eq!(quiet_job_hooks(env(&[]), None, Some("LARP_TTAS_SPINFIX")), vec!["LARP_TTAS_SPINFIX"]);
    assert_eq!(
        quiet_job_hooks(env(&[]), None, Some(" ttas_spinfix , LARP_JOB_FUTEX,bogus,TTAS_SPINFIX ")),
        vec!["LARP_JOB_FUTEX", "LARP_TTAS_SPINFIX"]
    );
    // A hook the user set themselves is never overwritten.
    assert!(quiet_job_hooks(env(&[("LARP_TTAS_SPINFIX", "1")]), None, Some("TTAS_SPINFIX")).is_empty());
    // Unset, empty or `all`: the 0.4.3 default, every hook.
    for all in [None, Some(""), Some("  "), Some("ALL")] {
        assert_eq!(named_job_hooks(all), None);
        assert_eq!(quiet_job_hooks(env(&[]), None, all), JOB_HOOKS);
    }
    // Only unknown names: nothing is turned off.
    assert!(quiet_job_hooks(env(&[]), None, Some("nothing")).is_empty());
    // Keeping them all still wins over a list.
    assert!(quiet_job_hooks(env(&[]), Some("1"), Some("TTAS_SPINFIX")).is_empty());
}

fn run(folders: Vec<Vec<&str>>, fail: &[&str]) -> Vec<ModEvent> {
    let folders = folders.into_iter().map(|f| (Vec::new(), f.into_iter().map(PathBuf::from).collect())).collect();
    let mut events = Vec::new();
    load_folders(
        folders,
        |p| if fail.iter().any(|f| p.ends_with(f)) { Err(126) } else { Ok(()) },
        |e| events.push(e),
    );
    events
}

#[test]
fn loads_dlls_and_asis_and_skips_duplicate_names() {
    let events = run(vec![vec!["a/menu.dll", "a/trainer.asi"], vec!["b/MENU.dll", "b/other.dll"]], &[]);
    assert_eq!(
        events,
        vec![
            ModEvent::Loaded("a/menu.dll".into()),
            ModEvent::Loaded("a/trainer.asi".into()),
            ModEvent::Loaded("b/other.dll".into()),
        ]
    );
}

#[test]
fn asis_beside_vicehook_are_left_to_it_unless_it_fails() {
    let events = run(vec![vec!["m/x.asi", "m/ViceHook.dll"]], &[]);
    assert_eq!(
        events,
        vec![
            ModEvent::Loaded("m/ViceHook.dll".into()),
            ModEvent::LeftToHost { asi: "m/x.asi".into(), host: "m/ViceHook.dll".into() },
        ]
    );
    let events = run(vec![vec!["m/x.asi", "m/ViceHook.dll"]], &["ViceHook.dll"]);
    assert_eq!(
        events,
        vec![ModEvent::Failed("m/ViceHook.dll".into(), 126), ModEvent::Loaded("m/x.asi".into())]
    );
}

/// A temporary folder, removed when dropped.
struct Temp(PathBuf);

impl Temp {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("larp-mods-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Temp(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn from(dirs: &[&Path], fail: &[&str]) -> Vec<ModEvent> {
    let dirs: Vec<PathBuf> = dirs.iter().map(|d| d.to_path_buf()).collect();
    let mut events = Vec::new();
    load_from(&dirs, |p| if fail.iter().any(|f| p.ends_with(f)) { Err(193) } else { Ok(()) }, |e| events.push(e));
    events
}

#[test]
fn a_missing_or_empty_mods_folder_reports_nothing() {
    let temp = Temp::new("empty");
    assert_eq!(from(&[&temp.0.join("mods")], &[]), vec![]);
    temp.write("mods/readme.txt", "");
    temp.write("mods/load-order.txt", "gone.dll\n");
    std::fs::create_dir_all(temp.0.join("mods/disabled")).unwrap();
    assert_eq!(from(&[&temp.0.join("mods")], &[]), vec![]);
}

#[test]
fn follows_the_load_order_skips_disabled_and_counts() {
    let temp = Temp::new("order");
    let a = temp.write("mods/a.dll", "");
    let b = temp.write("mods/b.asi", "");
    let c = temp.write("mods/c.dll", "");
    let off = temp.write("mods/disabled/d.dll", "");
    temp.write("mods/removed/e.dll", "");
    temp.write("mods/load-order.txt", "# first\r\n\r\nC.DLL\r\nunknown.dll\r\nd.dll\r\nc.dll\r\n");
    assert_eq!(
        from(&[&temp.0.join("mods")], &["a.dll"]),
        vec![
            ModEvent::Loaded(c),
            ModEvent::Failed(a, 193),
            ModEvent::Loaded(b),
            ModEvent::Disabled(off),
            ModEvent::Summary { loaded: 2, failed: 1, disabled: 1 },
        ]
    );
}

#[test]
fn the_off_marker_of_any_folder_turns_every_folder_off() {
    let temp = Temp::new("off");
    temp.write("one/a.dll", "");
    temp.write("two/b.dll", "");
    let marker = temp.write("two/all-off.txt", "");
    assert_eq!(from(&[&temp.0.join("one"), &temp.0.join("two")], &[]), vec![ModEvent::Off(marker)]);
}

#[test]
fn names_the_usual_load_errors() {
    for code in [126, 127, 193] {
        assert!(error_meaning(code).is_some());
    }
    assert_eq!(error_meaning(5), None);
}
