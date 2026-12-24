//! `ff-runtime` command-line front-end.
//!
//! Commands that exist today are inspection, diagnostics and profile tools.
//! There is intentionally no `run` command that pretends to launch the game:
//! execution is blocked on instruction translation and the Android
//! compatibility layer, and the CLI says so instead of simulating success.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use ff_apk_parser::ApkArchive;
use ff_diagnostics::{host_report, process_snapshot, FrameStats};
use ff_elf_loader::{parse_elf, plan_load};
use ff_input::profiles::InputProfile;
use ff_input::serialization::{load_profile, profile_to_toml, save_profile};
use ff_runtime_core::assess;

fn usage() -> &'static str {
    "ff-runtime — Linux runtime research for Garena Free Fire (Rust)\n\
     \n\
     USAGE:\n\
     \x20 ff-runtime diagnose\n\
     \x20 ff-runtime inspect <game.apk>\n\
     \x20 ff-runtime elf <library.so>\n\
     \x20 ff-runtime profile-default [output.toml]\n\
     \x20 ff-runtime profile-check <profile.toml>\n\
     \x20 ff-runtime telemetry <frame-times-ms.txt>\n\
     \n\
     There is no working `run` command yet: the AArch64 interpreter, guest\n\
     ELF loader and Bionic host bridge exist and are tested, but JNI/ART,\n\
     graphics/audio and a legitimate game APK are still missing, and this\n\
     tool will not simulate launching the game.\n"
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    };

    let result = match command {
        "diagnose" => {
            cmd_diagnose();
            Ok(())
        }
        "inspect" => cmd_inspect(args.get(1)),
        "elf" => cmd_elf(args.get(1)),
        "profile-default" => cmd_profile_default(args.get(1)),
        "profile-check" => cmd_profile_check(args.get(1)),
        "telemetry" => cmd_telemetry(args.get(1)),
        "run" => Err(
            "execution is not implemented: ARM->x86_64 instruction translation and the \
             Android/Bionic/JNI compatibility layer are still blocked milestones. \
             Run `ff-runtime inspect <game.apk>` for the exact blockers."
                .to_owned(),
        ),
        "help" | "--help" | "-h" => {
            print!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command: {other}\n\n{}", usage())),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_diagnose() {
    print!("{}", host_report().render());
    let snapshot = process_snapshot();
    println!(
        "Launcher RSS: {}",
        snapshot.resident_kib.map_or_else(
            || "not detected".into(),
            |kib| format!("{} MiB", kib / 1024)
        )
    );
}

fn cmd_inspect(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime inspect <game.apk>")?;
    let apk = ApkArchive::open(path).map_err(|e| e.to_string())?;
    let assessment = assess(&apk, env::consts::ARCH);
    print!("{}", assessment.render());
    Ok(())
}

fn cmd_elf(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime elf <library.so>")?;
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let info = parse_elf(&bytes).map_err(|e| e.to_string())?;
    println!("Machine: {}", info.machine);
    println!(
        "Class: {}",
        match info.class {
            ff_elf_loader::ElfClass::Elf32 => "ELF32",
            ff_elf_loader::ElfClass::Elf64 => "ELF64",
        }
    );
    println!("Type: {} (3 = ET_DYN shared object)", info.elf_type);
    println!(
        "Interpreter: {}",
        info.interpreter.as_deref().unwrap_or("none")
    );
    println!(
        "SONAME: {}",
        info.dynamic.soname.as_deref().unwrap_or("none")
    );
    println!("DT_NEEDED: {}", info.dynamic.needed.join(", "));
    println!(
        "Android system dependencies: {}",
        info.android_system_dependencies().join(", ")
    );
    println!(
        "Bundled dependencies: {}",
        info.bundled_dependencies().join(", ")
    );
    println!("Load span: {} bytes", info.load_span);
    println!("Max PT_LOAD alignment: {}", info.max_load_alignment);
    println!("TLS segment: {}", info.has_tls);
    println!("Executable stack: {}", info.executable_stack);

    let page_size = host_report().page_size_bytes.unwrap_or(4096);
    let plan = plan_load(&info, env::consts::ARCH, page_size);
    println!(
        "Load plan: {} PT_LOAD segment(s), reserve {} bytes",
        plan.load_segments, plan.reserve_bytes
    );
    if plan.blockers.is_empty() {
        println!("Load blockers: none known (mapping itself is not implemented yet)");
    } else {
        println!("Load blockers:");
        for blocker in &plan.blockers {
            println!("  - {blocker}");
        }
    }
    Ok(())
}

fn cmd_profile_default(output: Option<&String>) -> Result<(), String> {
    let profile = InputProfile::default_profile();
    match output {
        Some(path) => {
            save_profile(&profile, Path::new(path)).map_err(|e| e.to_string())?;
            println!("wrote default profile to {path}");
        }
        None => {
            print!("{}", profile_to_toml(&profile).map_err(|e| e.to_string())?);
        }
    }
    Ok(())
}

fn cmd_profile_check(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime profile-check <profile.toml>")?;
    let profile = load_profile(Path::new(path)).map_err(|e| e.to_string())?;
    println!(
        "Profile '{}': {} bindings",
        profile.name,
        profile.bindings.len()
    );
    let conflicts = profile.conflicts();
    if conflicts.is_empty() {
        println!("Conflicts: none");
        Ok(())
    } else {
        println!("Conflicts:");
        for conflict in &conflicts {
            println!("  - {conflict}");
        }
        Err(format!("{} conflict(s) found", conflicts.len()))
    }
}

fn cmd_telemetry(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime telemetry <frame-times-ms.txt>")?;
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut stats = FrameStats::new(100_000);
    for token in text.split_whitespace() {
        let ms: f64 = token
            .parse()
            .map_err(|_| format!("invalid frame time: {token}"))?;
        if ms < 0.0 {
            return Err(format!("negative frame time: {token}"));
        }
        stats.record(Duration::from_secs_f64(ms / 1000.0));
    }
    let summary = stats.summary().ok_or("no frame times in file")?;
    println!("Frames: {}", summary.frames);
    println!("Average FPS: {:.2}", summary.average_fps);
    println!("Mean frame time: {:.3} ms", summary.mean_frame_ms);
    println!("p50 frame time: {:.3} ms", summary.p50_frame_ms);
    println!("p99 frame time: {:.3} ms", summary.p99_frame_ms);
    println!("p99.9 frame time: {:.3} ms", summary.p999_frame_ms);
    println!("1% low FPS: {:.2}", summary.one_percent_low_fps);
    println!("0.1% low FPS: {:.2}", summary.point_one_percent_low_fps);
    println!("Worst frame: {:.3} ms", summary.worst_frame_ms);
    Ok(())
}
