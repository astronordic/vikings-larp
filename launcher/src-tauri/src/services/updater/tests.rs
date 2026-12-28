use super::*;
use reqwest::ResponseBuilderExt;
use tauri::http;
use zip::write::SimpleFileOptions;

const TEST_REPO: &str = "owner/port";
const TEST_SOURCE: Source = Source::GitHub(TEST_REPO);

#[test]
fn no_repository_means_no_request_and_no_update() {
    let info = check_with(None, |_| panic!("the updater went to the network without a repository")).unwrap();
    assert!(!info.update_available);
    assert_eq!(info.latest_version, CURRENT_VERSION);
    assert!(info.release_url.is_empty());
    assert!(info.asset_url.is_none() && info.checksums_url.is_none());
}

#[test]
fn a_configured_repository_is_the_one_asked() {
    let error = check_with(Some(TEST_SOURCE), |source| {
        assert_eq!(source.latest_api(), "https://api.github.com/repos/owner/port/releases/latest");
        assert_eq!(source.latest_page(), "https://github.com/owner/port/releases/latest");
        bail!("asked")
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "asked");
}

#[test]
fn this_build_names_no_repository_unless_configured() {
    assert_eq!(REPO, option_env!("VIKINGS_LARP_UPDATE_REPO").filter(|repo| !repo.is_empty()));
}


#[test]
fn shader_variant_folders_are_allowed() {
    for sub in ["nvidia-od", "raw"] {
        let entry = format!("shader-replace/{sub}/0123456789abcdef.compute.dxil");
        assert!(allowed_release_entry(&entry).is_some(), "{entry}");
    }
    assert!(allowed_release_entry("shader-replace/other/0123456789abcdef.compute.dxil").is_none());
    assert!(allowed_release_entry("shader-replace/raw/x/0123456789abcdef.compute.dxil").is_none());
}
#[test]
fn latest_redirect_extracts_the_original_version_segment() {
    for (suffix, tag) in [
        ("v0.4.4", "v0.4.4"),
        ("V1.2.3-rc.1/", "V1.2.3-rc.1"),
        ("1.2.3?ref=latest#notes", "1.2.3"),
    ] {
        let url = Url::parse(&format!(
            "https://github.com/Owner/Port/releases/tag/{suffix}"
        ))
        .unwrap();
        assert_eq!(github_release_tag("owner/port", &url), Some(tag));
    }
}

#[test]
fn latest_redirect_rejects_wrong_origin_repo_and_unsafe_tags() {
    for raw in [
        "http://github.com/o/p/releases/tag/v1",
        "https://github.com.evil.example/o/p/releases/tag/v1",
        "https://evil@github.com/o/p/releases/tag/v1",
        "https://github.com:8443/o/p/releases/tag/v1",
        "https://github.com/other/p/releases/tag/v1",
        "https://github.com/o/p2/releases/tag/v1",
        "https://github.com/o/p/releases/latest",
        "https://github.com/o/p/releases/tag/",
        "https://github.com/o/p/releases/tag/nightly",
        "https://github.com/o/p/releases/tag/v1.2.3-/file",
        "https://github.com/o/p/releases/tag/v1.2.3-rc%2Ffile",
        "https://github.com/o/p/releases/tag/v1.2.3-rc%5Cfile",
        "https://github.com/o/p/releases/tag/v1.2.3-",
    ] {
        assert_eq!(
            github_release_tag("o/p", &Url::parse(raw).unwrap()),
            None,
            "{raw}"
        );
    }
}

fn page_response(status: u16, path: &str) -> Response {
    http::Response::builder()
        .status(status)
        .url(Url::parse(&format!("https://github.com/{TEST_REPO}/releases/{path}")).unwrap())
        .body("")
        .unwrap()
        .into()
}

#[test]
fn github_rate_limit_pins_both_downloads_to_the_redirect_tag() {
    for status in [403, 429, 503] {
        let mut api = http::Response::builder().status(status);
        if status == 503 {
            api = api.header("x-ratelimit-remaining", "0");
        }
        let info = check_response(TEST_SOURCE, api.body("limited").unwrap().into(), || {
            Ok(page_response(200, "tag/v99.1.2?ref=latest"))
        })
        .unwrap();
        let base = format!("https://github.com/{TEST_REPO}/releases");
        assert!(info.update_available);
        assert_eq!(info.latest_version, "99.1.2");
        assert_eq!(info.release_name, "v99.1.2");
        assert_eq!(info.release_url, format!("{base}/tag/v99.1.2"));
        assert_eq!(
            info.asset_url.unwrap(),
            format!("{base}/download/v99.1.2/vikings-larp-win64.zip")
        );
        assert_eq!(
            info.checksums_url.unwrap(),
            format!("{base}/download/v99.1.2/SHA256SUMS.txt")
        );
        assert_eq!(info.asset_size, None);
        assert_eq!(info.source, TEST_SOURCE.name());
    }
    for version in ["0.0.0", CURRENT_VERSION] {
        let page = page_response(200, &format!("tag/v{version}"));
        assert!(!github_page_info(TEST_REPO, page).unwrap().update_available);
    }
}

#[test]
fn github_fallback_reports_both_failures() {
    for (page, expected) in [
        (page_response(404, "tag/v1"), "404"),
        (page_response(200, "latest"), "valid release tag"),
    ] {
        let api = http::Response::builder().status(403).body("").unwrap();
        let err = check_response(TEST_SOURCE, api.into(), || Ok(page)).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("403") && message.contains(expected),
            "{message}"
        );
    }
}

#[test]
fn github_preserves_successful_metadata_and_unrelated_errors() {
    let no_page = || panic!("unexpected release fallback");
    let body = r#"{"tag_name":"v99.1.2","body":"notes","assets":[
            {"name":"vikings-larp-win64.zip","browser_download_url":"https://github.com/zip","size":42}
        ]}"#;
    // The final request in the quota is still a successful API response.
    let api = http::Response::builder()
        .header("x-ratelimit-remaining", "0")
        .body(body)
        .unwrap();
    let info = check_response(TEST_SOURCE, api.into(), no_page).unwrap();
    assert_eq!(info.notes, "notes");
    assert_eq!(info.asset_size, Some(42));
    assert_eq!(info.asset_url.as_deref(), Some("https://github.com/zip"));
    assert!(info.checksums_url.is_none());
    for status in [200, 401, 404, 500, 503] {
        let api = http::Response::builder()
            .status(status)
            .body("invalid")
            .unwrap();
        assert!(check_response(TEST_SOURCE, api.into(), no_page).is_err());
    }
}

#[test]
fn semver_ordering_handles_v_prefix_and_prereleases() {
    assert!(is_newer("0.1.1", "0.2.0"));
    assert!(is_newer("0.1.1", "v0.2.0"));
    assert!(is_newer("0.2.9", "0.2.10"));
    assert!(is_newer("0.2.0-beta.1", "0.2.0"));
    assert!(!is_newer("0.2.0", "0.2.0"));
    assert!(!is_newer("0.2.0", "0.1.9"));
    assert!(!is_newer("0.2.0", "0.2.0-rc.1"));
    assert!(!is_newer("0.2.0", "not-a-version"));
}

// Run the exact updater replacement/launch path in a disposable directory.
// A child running from the installed name replaces its own mapped image,
// then launches the new one to process the committed journal.
#[test]
fn live_self_replace_and_relaunch() {
    const NAME: &str = "services::updater::tests::live_self_replace_and_relaunch";
    let exe = std::env::current_exe().unwrap();
    if exe.file_name().is_some_and(|n| n == "vikings-larp-launcher.exe")
        && exe.parent().unwrap().file_name().is_some_and(|n| n.to_string_lossy().starts_with("tequila-test-"))
    {
        let root = exe.parent().unwrap();
        if root.join(JOURNAL).exists() {
            recover_installation().unwrap();
            assert!(!root.join(JOURNAL).exists());
            assert_eq!(fs::read(root.join("vikings-larp.exe")).unwrap(), b"new core");
            fs::write(root.join("restarted"), b"ok").unwrap();
            return;
        }
        let mut bytes = fs::read(&exe).unwrap();
        // Harmless PE overlay distinguishes the two process images.
        bytes.extend_from_slice(b"vikings-larp test fixture");
        let lock = install_lock(root).unwrap();
        plan_rollback(root, &sha_hex(&bytes), &[PathBuf::from("vikings-larp.exe")]).unwrap();
        write_atomic_file(&root.join("vikings-larp.exe"), b"new core").unwrap();
        fs::write(root.join(JOURNAL).join("complete"), b"").unwrap();
        self_replace_executable(&exe, &bytes).unwrap();
        drop(lock);
        assert!(process::command(&exe).args(["--exact", NAME]).status().unwrap().success());
        return;
    }
    let temp = tempfile::Builder::new().prefix("tequila-test-").tempdir().unwrap();
    let target = temp.path().join("vikings-larp-launcher.exe");
    fs::copy(exe, &target).unwrap();
    fs::write(temp.path().join("vikings-larp.exe"), b"old core").unwrap();
    assert!(process::command(&target).args(["--exact", NAME]).status().unwrap().success());
    assert_eq!(fs::read(temp.path().join("restarted")).unwrap(), b"ok");
    assert!(append_suffix(&target, ".old").is_file());
}

#[test]
fn recovery_is_repeatable_and_keeps_the_active_release_coherent() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let core = root.join("vikings-larp.exe");
    let launcher = root.join("vikings-larp-launcher.exe");
    let added = root.join("README.md");
    fs::write(&core, b"original").unwrap();
    fs::write(&launcher, b"old launcher").unwrap();
    let paths = vec![PathBuf::from("vikings-larp.exe"), PathBuf::from("README.md")];
    plan_rollback(root, &sha_hex(b"next"), &paths).unwrap();
    fs::write(&core, b"incomplete").unwrap();
    fs::write(&added, b"partial").unwrap();
    recover(root, Some(&launcher)).unwrap();
    recover(root, Some(&launcher)).unwrap();
    assert_eq!(fs::read(&core).unwrap(), b"original");
    assert!(!added.exists());
    plan_rollback(root, &sha_hex(b"next"), &paths).unwrap();
    fs::write(&core, b"complete").unwrap();
    fs::write(root.join(JOURNAL).join("complete"), b"").unwrap();
    fs::write(&launcher, b"next").unwrap();
    recover(root, Some(&launcher)).unwrap();
    assert_eq!(fs::read(&core).unwrap(), b"complete");
    assert!(!root.join(JOURNAL).exists());
    let _lock = install_lock(root).unwrap();
    assert!(install_lock(root).is_err());
}

#[test]
fn an_update_of_a_runtime_in_another_folder_is_recovered_too() {
    let dir = tempfile::tempdir().unwrap();
    let (base, runtime, launcher) = (dir.path().join("base"), dir.path().join("runtime"), dir.path().join("launcher.exe"));
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&runtime).unwrap();
    fs::write(&launcher, b"old launcher").unwrap();
    recover_runtime(&base, &launcher).unwrap();
    let core = runtime.join("vikings-larp.exe");
    fs::write(&core, b"original").unwrap();
    let mut config = Config::default();
    config.paths.larp_exe = core.clone();
    config.save(&base).unwrap();
    recover_runtime(&base, &launcher).unwrap();
    plan_rollback(&runtime, &sha_hex(b"next"), &[PathBuf::from("vikings-larp.exe")]).unwrap();
    fs::write(&core, b"incomplete").unwrap();
    recover_runtime(&base, &launcher).unwrap();
    assert_eq!(fs::read(&core).unwrap(), b"original");
    assert!(!runtime.join(JOURNAL).exists());
}

#[test]
fn parses_sha256sums_lines() {
    let hash = "6d8e088e9e26c112fccf49f4655b974637f537947412da59fe8942ec71a720ae";
    let text = format!("# release sums\n{hash}  vikings-larp-win64.zip\n");
    assert_eq!(parse_checksum(&text, ASSET_NAME).as_deref(), Some(hash));
    let star = format!("{} *dist/vikings-larp-win64.zip\n", hash.to_uppercase());
    assert_eq!(parse_checksum(&star, ASSET_NAME).as_deref(), Some(hash));
    assert_eq!(parse_checksum("badhash  vikings-larp-win64.zip", ASSET_NAME), None);
}

#[test]
fn release_stamps_reject_mixed_or_development_binaries() {
    let temp = tempfile::tempdir().unwrap();
    let exe = temp.path().join("vikings-larp.exe");
    let id = "123456abcdef-20261216000000";
    fs::write(&exe, format!("MZ...TEQUILA-BUILD-ID:{id};")).unwrap();
    assert_eq!(installed_build_id(&exe).as_deref(), Some(id));
    fs::write(
        &exe,
        format!("MZ...TEQUILA-BUILD-ID:{id};TEQUILA-BUILD-ID:000000abcdef-20261216000000;"),
    )
    .unwrap();
    assert_eq!(installed_build_id(&exe), None);
    fs::write(&exe, "MZ...TEQUILA-BUILD-ID:0.2.0-dev;").unwrap();
    assert_eq!(installed_build_id(&exe), None);
}

#[test]
fn orphaned_sidecars_abort_before_the_update_is_published() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("vikings-larp.exe"), b"original").unwrap();
    let zip = root.join("partial.zip");
    let mut archive = zip::ZipWriter::new(File::create(&zip).unwrap());
    archive
        .start_file("vikings-larp.exe", SimpleFileOptions::default())
        .unwrap();
    archive.write_all(b"replacement").unwrap();
    archive
        .start_file(
            "shader-replace/0123456789abcdef.compute.tuavs",
            SimpleFileOptions::default(),
        )
        .unwrap();
    archive.write_all(b"declaration").unwrap();
    drop(archive.finish().unwrap());
    let error = apply_archive(File::open(zip).unwrap(), root).unwrap_err();
    assert!(error.to_string().contains("Orphaned shader file"));
    assert_eq!(fs::read(root.join("vikings-larp.exe")).unwrap(), b"original");
    assert!(!root.join(JOURNAL).exists());
}

#[test]
fn shader_update_prunes_retired_variants_and_rolls_back_all_changes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let dir = root.join("shader-replace");
    fs::create_dir_all(dir.join("nvidia-od/old")).unwrap();
    let stale = [
        "123456789abcdef0.compute.cbvs",
        "nvidia-od/123456789abcdef0.compute.dxil",
        "nvidia-od/old/123456789abcdef0.compute.views",
        ".shader-pack-version",
    ];
    for name in stale {
        fs::write(dir.join(name), b"old").unwrap();
    }
    fs::write(dir.join("notes.txt"), b"keep").unwrap();
    let zip = root.join("release.zip");
    let mut archive = zip::ZipWriter::new(File::create(&zip).unwrap());
    let stem = "191ecaed66eea3b1.compute";
    for ext in [
        "dxil",
        "cbvs",
        "srvs",
        "tsrvs",
        "tuavs",
        "views",
        "interface",
    ] {
        archive
            .start_file(
                format!("shader-replace/{stem}.{ext}"),
                SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(b"new").unwrap();
    }
    archive
        .start_file(
            format!("shader-replace/nvidia-od/{stem}.dxil"),
            SimpleFileOptions::default(),
        )
        .unwrap();
    archive.write_all(b"variant").unwrap();
    drop(archive.finish().unwrap());
    apply_archive(File::open(zip).unwrap(), root).unwrap();
    for name in stale {
        assert!(!dir.join(name).exists());
    }
    assert_eq!(fs::read(dir.join("notes.txt")).unwrap(), b"keep");
    assert_eq!(
        fs::read(dir.join(format!("nvidia-od/{stem}.dxil"))).unwrap(),
        b"variant"
    );
    recover(root, None).unwrap();
    for name in stale {
        assert_eq!(fs::read(dir.join(name)).unwrap(), b"old");
    }
    assert!(!dir.join(format!("nvidia-od/{stem}.dxil")).exists());
}

#[test]
fn archive_extraction_updates_release_files_and_preserves_user_data() {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let save_file = data_dir.join("settings.ini");
    fs::write(&save_file, b"heat_haze=off\n").unwrap();

    let zip_path = dir.path().join("release.zip");
    {
        let f = File::create(&zip_path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = SimpleFileOptions::default();
        zw.start_file("vikings-larp.exe", opts).unwrap();
        zw.write_all(b"NEW-vikings-larp-CORE").unwrap();
        zw.start_file("vikings-larp-launcher.exe", opts).unwrap();
        zw.write_all(b"NEW-LAUNCHER").unwrap();
        zw.start_file("shader-replace/0123456789abcdef.pixel.dxil", opts)
            .unwrap();
        zw.write_all(b"SHADER").unwrap();
        // Disallowed entries (traversal and user data) must be ignored.
        zw.start_file("../escape.txt", opts).unwrap();
        zw.write_all(b"NOPE").unwrap();
        zw.start_file("data/settings.ini", opts).unwrap();
        zw.write_all(b"OVERWRITE").unwrap();
        zw.finish().unwrap();
    }

    let (launcher, installed_tequila) =
        apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
    assert!(installed_tequila);
    assert_eq!(launcher.as_deref(), Some(b"NEW-LAUNCHER".as_slice()));
    assert_eq!(fs::read(dir.path().join("vikings-larp.exe")).unwrap(), b"NEW-vikings-larp-CORE");
    assert_eq!(
        fs::read(dir.path().join("shader-replace/0123456789abcdef.pixel.dxil")).unwrap(),
        b"SHADER"
    );
    // User data untouched!
    assert_eq!(fs::read(&save_file).unwrap(), b"heat_haze=off\n");
    assert!(!dir.path().parent().unwrap().join("escape.txt").exists());
}

#[test]
fn allowed_github_hosts_rejects_untrusted_urls() {
    assert!(allowed_update_url(
        "https://github.com/skuza-oss/vodka/releases/download/v0.2.0/vodka-win64.zip"
    ));
    assert!(allowed_update_url(
        "https://objects.githubusercontent.com/abc/vodka-win64.zip"
    ));
    assert!(!allowed_update_url("http://github.com/skuza-oss/vodka"));
    // A mirror: only GitHub has releases of this program.
    assert!(!allowed_update_url(
        "https://git.example.com/attachments/0b5a598c-ceb8-453a-b96b-795148bcf850"
    ));
    assert!(!allowed_update_url("https://github.com.evil.example/x.zip"));
    assert!(!allowed_update_url("https://evil.example.com/vodka-win64.zip"));
}

/// Network: `cargo test -- --ignored github_release_is_usable`.
#[test]
#[ignore]
fn github_release_is_usable() {
    let source = Source::GitHub(REPO.expect("set VIKINGS_LARP_UPDATE_REPO when compiling"));
    let client = http_client(Duration::from_secs(20)).unwrap();
    let limited = http::Response::builder().status(403).body("").unwrap();
    let fallback = check_response(source, limited.into(), || {
        client.head(source.latest_page()).send()
    })
    .expect("GitHub release redirect");
    for url in [&fallback.asset_url, &fallback.checksums_url] {
        let response = client.head(url.as_deref().unwrap()).send().unwrap();
        assert!(response.status().is_success(), "{}", response.status());
    }
    for info in [
        fallback,
        check_source(source).expect("GitHub release check"),
    ] {
        assert_eq!(info.source, source.name());
        assert!(info.asset_url.as_deref().is_some_and(allowed_update_url));
        assert!(
            info.checksums_url
                .as_deref()
                .is_some_and(allowed_update_url)
        );
        println!(
            "github latest v{} {:?}",
            info.latest_version, info.asset_url
        );
    }
}
