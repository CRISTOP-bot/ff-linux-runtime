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
use std::io::{self, Write};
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
     \x20 ff-runtime run-apk-synthetic [--jit]  (CI self-test, synthetic APK)\n\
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

/// Write all of `text` to stdout; on BrokenPipe (e.g. `| grep -q`,
/// `| head`) stop quietly with FAILURE instead of panicking in
/// `print!` (release uses panic=abort, which turned a closed pipe
/// into SIGABRT 134 in CI). Other I/O errors also fail quietly.
fn print_stdout(text: &str) -> ExitCode {
    let mut out = io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        return print_stdout(usage());
    };

    let result: Result<ExitCode, String> = match command {
        "diagnose" => Ok(print_stdout(&cmd_diagnose())),
        "inspect" => cmd_inspect(args.get(1)).map(|()| ExitCode::SUCCESS),
        "elf" => cmd_elf(args.get(1)).map(|()| ExitCode::SUCCESS),
        "profile-default" => cmd_profile_default(args.get(1)).map(|()| ExitCode::SUCCESS),
        "profile-check" => cmd_profile_check(args.get(1)).map(|()| ExitCode::SUCCESS),
        "telemetry" => cmd_telemetry(args.get(1)).map(|()| ExitCode::SUCCESS),
        "run-apk" => cmd_run_apk(&args[1..]),
        "run-apk-synthetic" => cmd_run_apk_synthetic(&args[1..]),
        "bench-cpu" => cmd_bench_cpu(&args[1..]),
        "run" => Err(
            "there is no `run` command: use `ff-runtime run-apk <base.apk> [split.apk ...]` \
             for the boot pipeline (load + JNI_OnLoad with an honest report). \
             The game itself does not run yet."
                .to_owned(),
        ),
        "help" | "--help" | "-h" => Ok(print_stdout(usage())),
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

fn cmd_diagnose() -> String {
    let snapshot = process_snapshot();
    let rss = snapshot.resident_kib.map_or_else(
        || "not detected".to_string(),
        |kib| format!("{} MiB", kib / 1024),
    );
    format!("{}Launcher RSS: {rss}\n", host_report().render())
}

fn cmd_inspect(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime inspect <game.apk>")?;
    let apk = ApkArchive::open(path).map_err(|e| e.to_string())?;
    let assessment = assess(&apk, env::consts::ARCH);
    let _ = print_stdout(&assessment.render());
    Ok(())
}

fn cmd_elf(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime elf <library.so>")?;
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let info = parse_elf(&bytes).map_err(|e| e.to_string())?;
    let mut out = String::new();
    out.push_str(&format!("Machine: {}\n", info.machine));
    out.push_str(&format!(
        "Class: {}\n",
        match info.class {
            ff_elf_loader::ElfClass::Elf32 => "ELF32",
            ff_elf_loader::ElfClass::Elf64 => "ELF64",
        }
    ));
    out.push_str(&format!(
        "Type: {} (3 = ET_DYN shared object)\n",
        info.elf_type
    ));
    out.push_str(&format!(
        "Interpreter: {}\n",
        info.interpreter.as_deref().unwrap_or("none")
    ));
    out.push_str(&format!(
        "SONAME: {}\n",
        info.dynamic.soname.as_deref().unwrap_or("none")
    ));
    out.push_str(&format!("DT_NEEDED: {}\n", info.dynamic.needed.join(", ")));
    out.push_str(&format!(
        "Android system dependencies: {}\n",
        info.android_system_dependencies().join(", ")
    ));
    out.push_str(&format!(
        "Bundled dependencies: {}\n",
        info.bundled_dependencies().join(", ")
    ));
    out.push_str(&format!("Load span: {} bytes\n", info.load_span));
    out.push_str(&format!(
        "Max PT_LOAD alignment: {}\n",
        info.max_load_alignment
    ));
    out.push_str(&format!("TLS segment: {}\n", info.has_tls));
    out.push_str(&format!("Executable stack: {}\n", info.executable_stack));

    let page_size = host_report().page_size_bytes.unwrap_or(4096);
    let plan = plan_load(&info, env::consts::ARCH, page_size);
    out.push_str(&format!(
        "Load plan: {} PT_LOAD segment(s), reserve {} bytes\n",
        plan.load_segments, plan.reserve_bytes
    ));
    if plan.blockers.is_empty() {
        out.push_str(
            "Load blockers: none known (note: this command only plans; \
             guest mapping/execution lives in `run-apk`)\n",
        );
    } else {
        out.push_str("Load blockers:\n");
        for blocker in &plan.blockers {
            out.push_str(&format!("  - {blocker}\n"));
        }
    }
    let _ = print_stdout(&out);
    Ok(())
}

fn cmd_profile_default(output: Option<&String>) -> Result<(), String> {
    let profile = InputProfile::default_profile();
    if let Some(path) = output {
        save_profile(&profile, Path::new(path)).map_err(|e| e.to_string())?;
        let _ = print_stdout(&format!("wrote default profile to {path}\n"));
    } else {
        let text = profile_to_toml(&profile).map_err(|e| e.to_string())?;
        let _ = print_stdout(&text);
    }
    Ok(())
}

fn cmd_profile_check(path: Option<&String>) -> Result<(), String> {
    let path = path.ok_or("usage: ff-runtime profile-check <profile.toml>")?;
    let profile = load_profile(Path::new(path)).map_err(|e| e.to_string())?;
    let mut out = format!(
        "Profile '{}': {} bindings\n",
        profile.name,
        profile.bindings.len()
    );
    let conflicts = profile.conflicts();
    if conflicts.is_empty() {
        out.push_str("Conflicts: none\n");
        let _ = print_stdout(&out);
        Ok(())
    } else {
        out.push_str("Conflicts:\n");
        for conflict in &conflicts {
            out.push_str(&format!("  - {conflict}\n"));
        }
        let _ = print_stdout(&out);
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
    let out = format!(
        "Frames: {}\nAverage FPS: {:.2}\nMean frame time: {:.3} ms\np50 frame time: {:.3} ms\np99 frame time: {:.3} ms\np99.9 frame time: {:.3} ms\n1% low FPS: {:.2}\n0.1% low FPS: {:.2}\nWorst frame: {:.3} ms\n",
        summary.frames,
        summary.average_fps,
        summary.mean_frame_ms,
        summary.p50_frame_ms,
        summary.p99_frame_ms,
        summary.p999_frame_ms,
        summary.one_percent_low_fps,
        summary.point_one_percent_low_fps,
        summary.worst_frame_ms
    );
    let _ = print_stdout(&out);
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
    let written = print_stdout(&report.render());
    if written != ExitCode::SUCCESS {
        return Ok(written);
    }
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
    let mut out = interpreter.render();
    if compare_jit {
        let jit = bench_cpu_jit(instructions);
        out.push_str(&jit.render());
        if jit.mips > 0.0 && interpreter.mips > 0.0 {
            out.push_str(&format!(
                "JIT speedup on this loop: {:.1}x\n",
                jit.mips / interpreter.mips
            ));
        } else {
            out.push_str("JIT benchmark unavailable on this platform (0 MIPS reported).\n");
        }
    }
    let _ = print_stdout(&out);
    Ok(ExitCode::SUCCESS)
}


/// `run-apk-synthetic`: end-to-end self-test exercised in CI with a
/// fully synthetic split set (no real APK involved): a binary
/// manifest + one arm64 `libtest.so` whose `JNI_OnLoad` runs the JNI
/// handshake and RegisterNatives. Exits 0 only when the pipeline
/// reaches a valid JNI_OnLoad — this proves the loader/bridge/JNI
/// plumbing, never that any real game runs.
fn cmd_run_apk_synthetic(args: &[String]) -> Result<ExitCode, String> {
    let mut options = RunOptions::default();
    for arg in args {
        match arg.as_str() {
            "--jit" => options.use_jit = true,
            other => return Err(format!("unknown run-apk-synthetic option: {other}")),
        }
    }
    let report = run_apk(ff_runtime_core::synthetic_split_set(), &options);
    let written = print_stdout(&report.render());
    if written != ExitCode::SUCCESS {
        return Ok(written);
    }
    Ok(ExitCode::from(report.exit_code()))
}
