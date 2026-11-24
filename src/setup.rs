//! One-time training environment: a private Python (via uv), PyTorch built for
//! the GPU, and a pinned kohya sd-scripts. Nothing touches Stability Matrix.

use std::path::{Path, PathBuf};

use crate::paths;
use crate::proc::{self, Cancel};

/// kohya-ss/sd-scripts v0.12.3 (2026-10-26). Pinned so a working setup stays working.
const SD_SCRIPTS_ARCHIVE: &str = "https://codeload.github.com/kohya-ss/sd-scripts/tar.gz";
const SD_SCRIPTS_COMMIT: &str = "cb70b96858477e716a2096292ab8aab433277f38";
/// sd-scripts recommends PyTorch 2.8 + CUDA 12.8 for RTX 50 series; it also covers 20/30/40.
const TORCH: &[&str] = &["torch==2.8.0+cu128", "torchvision==0.23.0+cu128"];
const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cu128";
const PYTHON: &str = "3.10";
/// Bump when anything above changes so existing installs upgrade themselves.
const SETUP_VERSION: &str = "1";

fn marker() -> PathBuf {
    paths::env_dir().join("ready.txt")
}

pub fn ready() -> bool {
    std::fs::read_to_string(marker())
        .map(|s| s.trim() == format!("{SETUP_VERSION} {SD_SCRIPTS_COMMIT}"))
        .unwrap_or(false)
        && paths::venv_python().exists()
}

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

fn find_uv() -> Option<PathBuf> {
    which("uv.exe")
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .map(|h| PathBuf::from(h).join(".local").join("bin").join("uv.exe"))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            paths::stability_matrix()
                .map(|d| d.join("Assets").join("uv").join("uv.exe"))
                .filter(|p| p.is_file())
        })
        .or_else(|| Some(paths::env_dir().join("uv").join("uv.exe")).filter(|p| p.is_file()))
}

/// Runs a setup command, streaming its output to `log`; errors carry the tail.
fn step(cmd: std::process::Command, what: &str, cancel: &Cancel, log: &mut dyn FnMut(&str)) -> Result<(), String> {
    let mut tail: Vec<String> = Vec::new();
    let code = proc::run(cmd, cancel, |l| {
        log(l);
        tail.push(l.to_string());
        if tail.len() > 12 {
            tail.remove(0);
        }
    })
    .map_err(|e| format!("{what}: {e}"))?;
    match code {
        None => Err("cancelled".into()),
        Some(0) => Ok(()),
        Some(c) => Err(format!("{what} failed (exit {c}):\n{}", tail.join("\n"))),
    }
}

pub fn install(cancel: &Cancel, status: &mut dyn FnMut(&str), log: &mut dyn FnMut(&str)) -> Result<(), String> {
    let env = paths::env_dir();
    std::fs::create_dir_all(&env).map_err(|e| e.to_string())?;

    let uv = match find_uv() {
        Some(uv) => uv,
        None => {
            status("Installing uv (Python manager)");
            let dir = env.join("uv");
            let mut c = proc::command(Path::new("powershell"));
            c.args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                "irm https://astral.sh/uv/install.ps1 | iex",
            ])
            .env("UV_INSTALL_DIR", &dir)
            .env("UV_NO_MODIFY_PATH", "1");
            step(c, "Installing uv", cancel, log)?;
            find_uv().ok_or("uv installed but not found")?
        }
    };
    let repo = paths::sd_scripts();
    if installed_commit(&repo).as_deref() != Some(SD_SCRIPTS_COMMIT) {
        status("Downloading kohya sd-scripts");
        fetch_sd_scripts(&env, &repo, cancel, log)?;
    }

    let venv = env.join("venv");
    if !paths::venv_python().exists() {
        status("Creating Python environment");
        let mut c = proc::command(&uv);
        c.args(["venv", "--python", PYTHON, "--seed"])
            .arg(&venv)
            .env("UV_PYTHON_INSTALL_DIR", env.join("python"));
        step(c, "Creating venv", cancel, log)?;
    }

    status("Installing PyTorch + training libraries (several GB, first time only)");
    let mut c = proc::command(&uv);
    c.args(["pip", "install", "--python"])
        .arg(paths::venv_python())
        .args(TORCH)
        .args(["-r", "requirements.txt", "timm>=1.0.15"])
        .args(["--extra-index-url", TORCH_INDEX, "--index-strategy", "unsafe-best-match"])
        .env("UV_CACHE_DIR", paths::workspace().join("uv-cache"))
        .env("UV_LINK_MODE", "copy")
        .current_dir(&repo);
    step(c, "Installing packages", cancel, log)?;

    status("Checking the GPU from Python");
    let mut c = proc::command(&paths::venv_python());
    c.args([
        "-c",
        "import torch,sys;ok=torch.cuda.is_available();print('torch',torch.__version__,'cuda',ok,torch.cuda.get_device_name(0) if ok else '');\
         x=torch.randn(64,64,device='cuda',dtype=torch.bfloat16) if ok else None;print('matmul ok' if ok and (x@x).isfinite().all() else 'no gpu');sys.exit(0 if ok else 3)",
    ]);
    step(c, "PyTorch cannot see an NVIDIA GPU (update the driver?)", cancel, log)?;

    std::fs::write(marker(), format!("{SETUP_VERSION} {SD_SCRIPTS_COMMIT}")).map_err(|e| e.to_string())?;
    Ok(())
}

fn installed_commit(repo: &Path) -> Option<String> {
    let s = std::fs::read_to_string(repo.join(".kiln-commit")).ok()?;
    Some(s.trim().to_string())
}

/// Downloads the pinned sd-scripts snapshot from GitHub and unpacks it with the
/// tar.exe that ships with Windows 10 and 11, so Git is not needed.
fn fetch_sd_scripts(env: &Path, repo: &Path, cancel: &Cancel, log: &mut dyn FnMut(&str)) -> Result<(), String> {
    let url = format!("{SD_SCRIPTS_ARCHIVE}/{SD_SCRIPTS_COMMIT}");
    let archive = env.join("sd-scripts.tar.gz");
    log(&format!("GET {url}"));
    let resp = ureq::get(&url).call().map_err(|e| format!("Downloading sd-scripts: {e}"))?;
    let mut file = std::fs::File::create(&archive).map_err(|e| e.to_string())?;
    std::io::copy(&mut resp.into_body().into_reader(), &mut file).map_err(|e| format!("Downloading sd-scripts: {e}"))?;
    drop(file);
    if cancel.cancelled() {
        return Err("cancelled".into());
    }

    let staging = env.join("sd-scripts.new");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
    let tar = std::env::var_os("SystemRoot")
        .map(|r| PathBuf::from(r).join("System32").join("tar.exe"))
        .filter(|p| p.is_file());
    let mut c = proc::command(tar.as_deref().unwrap_or(Path::new("tar")));
    c.arg("-xzf")
        .arg(&archive)
        .arg("-C")
        .arg(&staging)
        .args(["--strip-components", "1"]);
    step(c, "Unpacking sd-scripts", cancel, log)?;
    std::fs::write(staging.join(".kiln-commit"), SD_SCRIPTS_COMMIT).map_err(|e| e.to_string())?;

    if repo.exists() {
        std::fs::remove_dir_all(repo).map_err(|e| format!("Removing old sd-scripts: {e}"))?;
    }
    std::fs::rename(&staging, repo).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&archive);
    Ok(())
}

/// Writes the VRAM-capping launcher into the env and returns its path.
pub fn launcher_script() -> std::io::Result<PathBuf> {
    let p = paths::env_dir().join("kiln_launch.py");
    std::fs::write(&p, include_str!("../python/launch.py"))?;
    std::fs::write(paths::env_dir().join("kiln_optim.py"), include_str!("../python/optim.py"))?;
    Ok(p)
}

/// Writes the bundled tagger script into the env and returns its path.
pub fn tagger_script() -> std::io::Result<PathBuf> {
    let p = paths::env_dir().join("kiln_tagger.py");
    std::fs::write(&p, include_str!("../python/tagger.py"))?;
    Ok(p)
}
