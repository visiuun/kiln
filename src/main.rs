#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod captions;
mod dataset;
mod icon;
mod paths;
mod pipeline;
mod proc;
mod setup;
mod train;
mod ui;

const HELP: &str = "\
kiln: a folder of an artist's images in, an Illustrious style LoRA out

USAGE
    kiln                      open the app
    kiln --start [--shutdown] open the app and start the saved job right away
    kiln --setup              install the training environment and exit
    kiln --headless <req>     run a request.json without the window (prints progress)
    kiln --help               show this help
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--help" | "-h") => print!("{HELP}"),
        Some("--setup") => {
            let cancel = proc::Cancel::default();
            let r = setup::install(&cancel, &mut |s| println!("== {s}"), &mut |l| println!("{l}"));
            match r {
                Ok(()) => println!("environment ready"),
                Err(e) => {
                    eprintln!("setup failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("--headless") => headless(args.get(1).expect("--headless needs a request.json")),
        Some("--start") => ui::run(true, args.iter().any(|a| a == "--shutdown").then_some(true)),
        _ => ui::run(false, None),
    }
}

fn headless(path: &str) {
    let req: pipeline::Request = serde_json::from_str(&std::fs::read_to_string(path).expect("read request")).expect("parse request");
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = proc::Cancel::default();
    std::thread::spawn(move || pipeline::run(req, tx, cancel, Box::new(|| {})));
    let mut last_pct = -1i32;
    for ev in rx {
        match ev {
            pipeline::Ev::Begin(s) => println!("\n## {}", s.label()),
            pipeline::Ev::Progress(f, t) => {
                let pct = (f * 100.0) as i32;
                if pct / 10 != last_pct / 10 || f == 0.0 {
                    println!("   {pct:>3}% {t}");
                }
                last_pct = pct;
            }
            pipeline::Ev::Done(s, t) => println!("   done: {} · {t}", s.label()),
            pipeline::Ev::Log(l) => println!("   | {l}"),
            pipeline::Ev::Warn(w) => println!("   WARNING: {w}"),
            pipeline::Ev::Step {
                step,
                total,
                loss,
                rate,
                eta,
            } => println!("   step {step}/{total} loss {loss:?} {rate} eta {eta}"),
            pipeline::Ev::Run(p) => println!("   run dir {}", p.display()),
            pipeline::Ev::Finished(r) => {
                match r {
                    Ok(m) => println!("\nOK: {m}"),
                    Err(e) => {
                        println!("\nFAILED: {e}");
                        std::process::exit(1);
                    }
                }
                break;
            }
        }
    }
}
