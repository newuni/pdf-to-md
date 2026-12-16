//! `pdf-to-md` Rust port: entry point orchestrating backends, OCR
//! enrichment and batch conversion.

mod cli;

use pdf_to_md::{engine, ir, md, util};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use cli::{normalize_argv_for_subcommands, Args, Command};

fn main() {
    std::process::exit(run());
}

/// Settings shared by every conversion (ported from `_convert_one`'s
/// parameter list).
#[derive(Clone)]
struct ConvertOptions {
    force: bool,
    image_ocr: bool,
    image_ocr_min_chars: usize,
    /// `Some` activa el serializador a disco; `None` deja los rasters en el
    /// ancla `#img-N` y no toca el disco.
    images_dir: Option<PathBuf>,
}

impl ConvertOptions {
    fn from_args(args: &Args) -> Self {
        Self {
            force: args.force,
            image_ocr: !args.no_image_ocr,
            image_ocr_min_chars: args.image_ocr_min_chars,
            images_dir: args.images_dir.as_deref().map(PathBuf::from),
        }
    }
}

/// Flags of the `batch` subcommand.
struct BatchOptions {
    inputs: Vec<String>,
    output_dir: String,
    recursive: bool,
    glob: String,
    exclude: Vec<String>,
    workers: i64,
    skip_existing: bool,
    skip_up_to_date: bool,
    dry_run: bool,
    verbose: bool,
}

fn run() -> i32 {
    let mut raw: Vec<String> = std::env::args().collect();
    let bin = raw.remove(0); // clap keeps argv[0] as the program name.
    let argv = normalize_argv_for_subcommands(raw);
    let args = Args::parse_from(std::iter::once(bin).chain(argv));

    let opts = ConvertOptions::from_args(&args);

    match args.command {
        Command::Convert {
            ref input_pdf,
            ref output_md,
        } => convert_single(&opts, input_pdf, output_md),
        Command::Ir {
            ref input_pdf,
            json: _,
        } => emit_ir(input_pdf),
        Command::Batch {
            inputs,
            output_dir,
            recursive,
            glob,
            exclude,
            workers,
            skip_existing,
            skip_up_to_date,
            dry_run,
            verbose,
        } => {
            let batch = BatchOptions {
                inputs,
                output_dir,
                recursive,
                glob,
                exclude,
                workers,
                skip_existing,
                skip_up_to_date,
                dry_run,
                verbose,
            };
            run_batch(&opts, &batch)
        }
    }
}

fn resolve_input_path(path_str: &str) -> Result<PathBuf> {
    let p = Path::new(path_str);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    let alt = Path::new("input").join(path_str);
    if alt.exists() {
        return Ok(alt);
    }
    bail!("input file '{path_str}' does not exist")
}

fn default_output_path(input_pdf: &Path) -> PathBuf {
    let stem = input_pdf.file_stem().unwrap_or_default();
    Path::new("output").join(format!("{}.md", stem.to_string_lossy()))
}

/// Port of `_convert_one` (single-file path).
fn convert_one(opts: &ConvertOptions, input_pdf: &Path, output_md: &Path) -> Result<()> {
    if output_md.exists() && !opts.force {
        bail!("output exists: {}", output_md.display());
    }

    // El PDF entra en el IR y el IR sale a Markdown. La OCR de imágenes viaja
    // dentro del propio IR.
    let doc = engine::bind(input_pdf)?;
    let ir = engine::extract_with_options(
        &doc,
        &engine::ExtractOptions {
            ocr_min_chars: opts.image_ocr_min_chars,
            enable_ocr: opts.image_ocr,
        },
    )?;
    // Cada PDF serializa sus imágenes en su propio subdirectorio, con el stem
    // del PDF: sin eso, dos documentos cuyos idempiecen en 0 se sobrescriben
    // los PNG entre sí.
    let images = opts
        .images_dir
        .as_deref()
        .map(|dir| dir.join(input_pdf.file_stem().unwrap_or_default()));
    let md = render_images(&ir, images.as_deref(), output_md)?;
    util::atomic_write_text(output_md, &md).context("writing output")?;
    Ok(())
}

/// Renderiza el IR con el serializador que corresponda: a disco si se pidió un
/// `--images-dir`, y con el ancla `#img-N` si no, para no dejar efectos
/// secundarios en el directorio actual.
fn render_images(ir: &ir::Document, images_dir: Option<&Path>, md: &Path) -> Result<String> {
    match images_dir {
        Some(dir) => md::render_with(ir, &mut md::DiskSerializer::new(dir, md))
            .map_err(anyhow::Error::msg)
            .context("serializando las imágenes"),
        None => Ok(md::render(ir)),
    }
}

/// Emite el IR de un PDF como JSON (subcomando `ir`).
fn emit_ir(input_pdf_str: &str) -> i32 {
    let input_pdf = match resolve_input_path(input_pdf_str) {
        Ok(p) => p,
        Err(e) => {
            util::warn(&format!("{e}"));
            return 1;
        }
    };
    let doc = match engine::bind(&Path::new(&input_pdf)) {
        Ok(d) => d,
        Err(e) => {
            util::warn(&format!("{e}"));
            return 1;
        }
    };
    let ir = match engine::extract(&doc) {
        Ok(ir) => ir,
        Err(e) => {
            util::warn(&format!("{e}"));
            return 1;
        }
    };
    match serde_json::to_string(&ir) {
        Ok(json) => {
            println!("{json}");
            0
        }
        Err(e) => {
            util::warn(&format!("IR a JSON: {e}"));
            1
        }
    }
}

fn convert_single(opts: &ConvertOptions, input_pdf_str: &str, output_md: &Option<String>) -> i32 {
    let input_pdf = match resolve_input_path(input_pdf_str) {
        Ok(p) => p,
        Err(_) => return util::die(&format!("input file '{input_pdf_str}' does not exist"), 2),
    };
    let output_md = match output_md {
        Some(o) => PathBuf::from(o),
        None => default_output_path(&input_pdf),
    };

    let res = convert_one(opts, &input_pdf, &output_md);
    match res {
        Ok(()) => {
            println!("Converted '{input_pdf_str}' -> '{}'", output_md.display());
            0
        }
        Err(e) => util::die(&e.to_string(), 2),
    }
}

fn run_batch(opts: &ConvertOptions, batch: &BatchOptions) -> i32 {
    let output_dir = Path::new(&batch.output_dir);
    if let Err(e) = std::fs::create_dir_all(output_dir) {
        return util::die(&format!("{}: {e}", output_dir.display()), 2);
    }

    let mut work_items: Vec<(PathBuf, PathBuf)> = Vec::new();
    for s in &batch.inputs {
        let p = Path::new(s);
        let inp = if p.exists() {
            p.to_path_buf()
        } else {
            Path::new("input").join(s)
        };
        if inp.is_file() {
            if inp
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("pdf"))
            {
                let out_name = format!("{}.md", stem_of(&inp));
                work_items.push((inp, output_dir.join(out_name)));
            } else {
                util::warn(&format!("skipping non-PDF file: {}", inp.display()));
            }
            continue;
        }
        if !inp.is_dir() {
            util::warn(&format!("skipping missing path: {}", inp.display()));
            continue;
        }
        let base = inp.canonicalize().unwrap_or_else(|_| inp.clone());
        for pdf in iter_pdfs_in_dir(
            &base,
            batch.recursive,
            &batch.glob,
            &batch.exclude,
            output_dir,
        ) {
            let rel = pdf.strip_prefix(&base).unwrap_or(&pdf);
            let out = output_dir.join(rel.with_extension("md"));
            work_items.push((pdf, out));
        }
    }

    if work_items.is_empty() {
        util::warn("no PDFs found");
        return 0;
    }
    work_items.sort_by(|a, b| a.0.to_string_lossy().cmp(&b.0.to_string_lossy()));

    let mut planned: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut results: Vec<(&'static str, PathBuf, PathBuf, String)> = Vec::new();

    for (pdf, out) in &work_items {
        if out.exists() {
            if opts.force {
                planned.push((pdf.clone(), out.clone()));
                continue;
            }
            if batch.skip_existing {
                results.push(("skipped", pdf.clone(), out.clone(), "exists".into()));
                continue;
            }
            if batch.skip_up_to_date {
                let ok = mtime(out).zip(mtime(pdf)).map(|(o, p)| o >= p);
                if ok == Some(true) {
                    results.push(("skipped", pdf.clone(), out.clone(), "up-to-date".into()));
                    continue;
                }
            }
            results.push((
                "failed",
                pdf.clone(),
                out.clone(),
                "output exists (use --force or --skip-existing)".into(),
            ));
            continue;
        }
        planned.push((pdf.clone(), out.clone()));
    }

    if batch.dry_run {
        for (status, pdf, out, msg) in &results {
            let extra = if msg.is_empty() {
                String::new()
            } else {
                format!(" ({msg})")
            };
            println!("{status}\t{}\t->\t{}{extra}", pdf.display(), out.display());
        }
        for (pdf, out) in &planned {
            println!("planned\t{}\t->\t{}", pdf.display(), out.display());
        }
        return 0;
    }

    let workers = batch.workers.max(1) as usize;
    // El contador arranca en 0: `fetch_add` devuelve el valor *anterior*, así
    // que inicializarlo en `planned.len()` haría que el primer hilo viera
    // inmediatamente un índice fuera de rango y no convertiera nada.
    let queue = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let planned = std::sync::Arc::new(planned);
    let results = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let opts = std::sync::Arc::new(opts.clone());
    let verbose = batch.verbose;

    let mut threads = Vec::new();
    for _ in 0..workers {
        let planned = planned.clone();
        let results = results.clone();
        let queue = queue.clone();
        let opts = opts.clone();
        threads.push(std::thread::spawn(move || loop {
            let idx = queue.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if idx >= planned.len() {
                break;
            }
            let (pdf, out) = &planned[idx];
            let res = convert_one(&opts, pdf, out);
            let (status, msg) = match &res {
                Ok(()) => ("converted", String::new()),
                Err(e) => ("failed", e.to_string()),
            };
            // Un hilo que panifique envenena el mutex; `map_err` recupera el
            // contador en vez de perder la cuenta.
            results.lock().unwrap_or_else(|e| e.into_inner()).push((
                status,
                pdf.clone(),
                out.clone(),
                msg.clone(),
            ));
            if verbose {
                let extra = if msg.is_empty() {
                    String::new()
                } else {
                    format!(" ({msg})")
                };
                println!("{status}\t{}\t->\t{}{extra}", pdf.display(), out.display());
            }
        }));
    }
    for t in threads {
        t.join().ok();
    }

    let results = results.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let converted = results.iter().filter(|r| r.0 == "converted").count();
    let failed = results.iter().filter(|r| r.0 == "failed").count();
    let skipped = results.iter().filter(|r| r.0 == "skipped").count();
    println!("Batch complete: converted={converted} skipped={skipped} failed={failed}");
    if failed > 0 {
        for (status, pdf, out, msg) in &results {
            if *status == "failed" {
                eprintln!("failed\t{}\t->\t{}\t({msg})", pdf.display(), out.display());
            }
        }
        return 1;
    }
    0
}

fn stem_of(p: &Path) -> String {
    p.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

fn mtime(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).ok()?.modified().ok()
}

/// Port of `_iter_pdfs_in_dir` (recursive walk, glob/exclude filters).
fn iter_pdfs_in_dir(
    root: &Path,
    recursive: bool,
    glob: &str,
    exclude: &[String],
    skip_under: &Path,
) -> Vec<PathBuf> {
    let mut pdfs = Vec::new();
    walk_dir(root, root, recursive, glob, exclude, skip_under, &mut pdfs);
    pdfs.sort();
    pdfs
}

#[allow(clippy::too_many_arguments)]
fn walk_dir(
    base: &Path,
    dir: &Path,
    recursive: bool,
    glob: &str,
    exclude: &[String],
    skip_under: &Path,
    out: &mut Vec<PathBuf>,
) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    let glob_l = glob.to_lowercase();
    let match_full = glob_l.contains('/') || glob_l.contains('\\');
    let skip_canon = skip_under
        .canonicalize()
        .unwrap_or_else(|_| skip_under.to_path_buf());
    let mut subdirs = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if recursive {
                subdirs.push(p);
            }
            continue;
        }
        if !p.is_file() {
            continue;
        }
        if p.starts_with(&skip_canon) {
            continue;
        }
        let rel = p.strip_prefix(base).unwrap_or(&p);
        let rel_posix = rel.to_string_lossy().to_lowercase();
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        if match_full {
            if !fnmatch(&glob_l, &rel_posix) {
                continue;
            }
        } else if !fnmatch(&glob_l, &name) {
            continue;
        }
        if exclude.iter().any(|pat| {
            let pat_l = pat.to_lowercase();
            if pat_l.contains('/') || pat_l.contains('\\') {
                fnmatch(&pat_l, &rel_posix)
            } else {
                fnmatch(&pat_l, &name)
            }
        }) {
            continue;
        }
        if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("pdf")) {
            out.push(p);
        }
    }
    if recursive {
        for sd in subdirs {
            walk_dir(base, &sd, recursive, glob, exclude, skip_under, out);
        }
    }
}

/// Minimal `fnmatch` port supporting `*` and `?` (the patterns this CLI
/// uses), matched without compiling a regex per call.
fn fnmatch(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    matches_at(&pat, 0, &txt, 0)
}

fn matches_at(pat: &[char], p: usize, txt: &[char], t: usize) -> bool {
    if p == pat.len() {
        return t == txt.len();
    }
    match pat[p] {
        '*' => (t..=txt.len()).any(|skip| matches_at(pat, p + 1, txt, skip)),
        '?' => t < txt.len() && matches_at(pat, p + 1, txt, t + 1),
        c => t < txt.len() && txt[t] == c && matches_at(pat, p + 1, txt, t + 1),
    }
}
