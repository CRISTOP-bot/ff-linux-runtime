//! `ff-runtime` command-line front-end.
//!
//! Commands: inspection, diagnostics, profile tools, the APK boot
//! pipeline (`run-apk`: splits -> guest loader -> Bionic/JNI/graphics
//! bridges -> `JNI_OnLoad`, with an honest report) and an interpreter
//! benchmark. `run-apk` never claims the game is running; exit code 0
//! means only that the main library's `JNI_OnLoad` returned a valid
//! JNI version.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use ff_apk_parser::ApkArchive;
use ff_diagnostics::{host_report, process_snapshot, FrameStats};
use ff_elf_loader::{parse_elf, plan_load};
use ff_input::profiles::InputProfile;
use ff_input::serialization::{load_profile, profile_to_toml, save_profile};
use ff_runtime_core::{assess, bench_cpu, bench_cpu_jit, run_apk, RunOptions};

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
     \x20 ff-runtime run-apk <base.apk> [split.apk ...] [--data-dir <dir>]\n\
     \x20     [--max-instructions N] [--jit]\n\
     \x20 ff-runtime bench-cpu [instructions] [--jit]\n\
     \n\
     run-apk loads the arm64-v8a libraries from the splits into the\n\
     AArch64 interpreter with the Bionic/JNI/graphics bridges attached,\n\
     runs initializers and JNI_OnLoad, and reports exactly how far it\n\
     got. Exit code 0 means only that the main library's JNI_OnLoad\n\
     returned a valid JNI version; the game itself does not run yet\n\
     (no Java/Activity layer, real rendering or audio), and this tool\n\
     will not simulate otherwise.\n\
     \n\
     --jit executes JNI_OnLoad through the experimental AArch64->x86_64\n\
     block JIT instead of the interpreter (initializers still run in\n\
     the interpreter during load). The default is the interpreter,\n\
     which is the validated engine; if the JIT adapter cannot run,\n\
     the report says it fell back and why. bench-cpu --jit measures\n\
     both engines on the same counting loop and prints the speedup.\n"
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    };

    let result: Result<ExitCode, String> = match command {
        "diagnose" => {
            cmd_diagnose();
            Ok(ExitCode::SUCCESS)
        }
        "inspect" => cmd_inspect(args.get(1)).map(|()| ExitCode::SUCCESS),
        "elf" => cmd_elf(args.get(1)).map(|()| ExitCode::SUCCESS),
        "profile-default" => cmd_profile_default(args.get(1)).map(|()| ExitCode::SUCCESS),
        "profile-check" => cmd_profile_check(args.get(1)).map(|()| ExitCode::SUCCESS),
        "telemetry" => cmd_telemetry(args.get(1)).map(|()| ExitCode::SUCCESS),
        "run-apk" => cmd_run_apk(&args[1..]),
        "bench-cpu" => cmd_bench_cpu(&args[1..]),
        "run" => Err(
            "there is no `run` command: use `ff-runtime run-apk <base.apk> [split.apk ...]` \
             for the boot pipeline (load + JNI_OnLoad with an honest report). \
             The game itself does not run yet."
                .to_owned(),
        ),
        "help" | "--help" | "-h" => {
            print!("{}", usage());
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!("unknown command: {other}\n\n{}", usage())),
    };

    match result {
        Ok(code) => code,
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
        println!(
            "Load blockers: none known (note: this command only plans; \
             guest mapping/execution lives in `run-apk`)"
        );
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

fn cmd_run_apk(args: &[String]) -> Result<ExitCode, String> {
    let mut options = RunOptions::default();
    let mut apk_paths: Vec<&String> = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--data-dir" => {
                let dir = iter.next().ok_or("--data-dir needs a directory")?;
                options.data_dir = Some(PathBuf::from(dir));
            }
            "--max-instructions" => {
                let value = iter.next().ok_or("--max-instructions needs a number")?;
                options.max_instructions = value
                    .parse()
                    .map_err(|_| format!("invalid --max-instructions value: {value}"))?;
            }
            "--jit" => options.use_jit = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown run-apk option: {other}"));
            }
            _ => apk_paths.push(arg),
        }
    }
    if apk_paths.is_empty() {
        return Err(
            "usage: ff-runtime run-apk <base.apk> [split.apk ...] [--data-dir <dir>] \
             [--max-instructions N]"
                .to_owned(),
        );
    }
    let mut apk_bytes = Vec::with_capacity(apk_paths.len());
    for path in apk_paths {
        apk_bytes.push(fs::read(path).map_err(|e| format!("reading {path}: {e}"))?);
    }
    let report = run_apk(apk_bytes, &options);
    print!("{}", report.render());
    Ok(ExitCode::from(report.exit_code()))
}

fn cmd_bench_cpu(args: &[String]) -> Result<ExitCode, String> {
    let mut instructions: u64 = 30_000_000;
    let mut compare_jit = false;
    for arg in args {
        match arg.as_str() {
            "--jit" => compare_jit = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown bench-cpu option: {other}"));
            }
            value => {
                instructions = value
                    .parse()
                    .map_err(|_| format!("invalid instruction count: {value}"))?;
            }
        }
    }
    if instructions == 0 {
        return Err("instruction count must be positive".to_owned());
    }
    let interpreter = bench_cpu(instructions);
    print!("{}", interpreter.render());
    if compare_jit {
        let jit = bench_cpu_jit(instructions);
        print!("{}", jit.render());
        if jit.mips > 0.0 && interpreter.mips > 0.0 {
            println!(
                "JIT speedup on this loop: {:.1}x",
                jit.mips / interpreter.mips
            );
        } else {
            println!("JIT benchmark unavailable on this platform (0 MIPS reported).");
        }
    }
    Ok(ExitCode::SUCCESS)
}
