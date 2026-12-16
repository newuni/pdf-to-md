//! `pdf-to-md` Rust port: entry point orchestrating backends, OCR
//! enrichment and batch conversion.

mod cli;

use pdf_to_md::{docling, engine, extract, inject, md, p4l, poppler, util};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Parser;
use cli::{Args, Backend, Command, normalize_argv_for_subcommands};
use inject::ImageOcrBlock;

fn main() {
    std::process::exit(run());
}

/// Settings shared by every conversion (ported from `_convert_one`'s
/// parameter list).
#[derive(Clone)]
struct ConvertOptions {
    backend: Backend,
    force: bool,
    ocr: Option<bool>,
    text_sample_pages: i64,
    text_threshold: i64,
    image_ocr: bool,
    image_ocr_lang: String,
    image_ocr_min_chars: usize,
}

impl ConvertOptions {
    fn from_args(args: &Args, backend: Backend, ocr: Option<bool>) -> Self {
        Self {
            backend,
            force: args.force,
            ocr,
            text_sample_pages: args.text_sample_pages,
            text_threshold: args.text_threshold,
            image_ocr: !args.no_image_ocr,
            image_ocr_lang: args.image_ocr_lang.clone(),
            image_ocr_min_chars: args.image_ocr_min_chars,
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
    suffix_backend: bool,
    dry_run: bool,
    verbose: bool,
}

fn run() -> i32 {
    let mut raw: Vec<String> = std::env::args().collect();
    let bin = raw.remove(0); // clap keeps argv[0] as the program name.
    let argv = normalize_argv_for_subcommands(raw);
    let args = Args::parse_from(std::iter::once(bin).chain(argv));

    let backend = if args.backend == Backend::Auto {
        let chosen = choose_backend_auto();
        util::warn(&format!("auto selected backend '{}'", chosen.as_str()));
        chosen
    } else {
        args.backend
    };

    let ocr = match (args.docling_ocr, args.docling_no_ocr) {
        (true, _) => Some(true),
        (_, true) => Some(false),
        _ => None,
    };

    let opts = ConvertOptions::from_args(&args, backend, ocr);

    match args.command {
        Command::Convert {
            ref input_pdf,
            ref output_md,
        } => convert_single(&opts, input_pdf, output_md),
        Command::Ir {
            ref input_pdf,
            json: _,
        } => emit_ir(input_pdf),
        Command::Md {
            ref input_pdf,
            ref output_md,
        } => emit_md(input_pdf, output_md.as_deref().map(std::path::Path::new)),
        Command::Batch {
            inputs,
            output_dir,
            recursive,
            glob,
            exclude,
            workers,
            skip_existing,
            skip_up_to_date,
            suffix_backend,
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
                suffix_backend,
                dry_run,
                verbose,
            };
            run_batch(&opts, &batch)
        }
    }
}

fn choose_backend_auto() -> Backend {
    if util::which("docling").is_some() {
        return Backend::Docling;
    }
    // pymupdf4llm availability check (python import) pending the Rust port.
    Backend::Poppler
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
fn convert_one(
    opts: &ConvertOptions,
    input_pdf: &Path,
    output_md: &Path,
) -> Result<()> {
    if output_md.exists() && !opts.force {
        bail!("output exists: {}", output_md.display());
    }

    let input_str = input_pdf.to_string_lossy().to_string();
    let md = match opts.backend {
        Backend::Poppler => poppler::convert_with_poppler(&input_str)?,
        Backend::Docling => docling::convert_with_docling(
            &input_str,
            opts.ocr,
            opts.text_sample_pages,
            opts.text_threshold,
        )?,
        Backend::Pymupdf4llm | Backend::Auto => {
            p4l::rag::convert_with_pymupdf4llm(&input_str)?
        }
    };

    let md = apply_image_ocr_if_enabled(&input_str, &md, opts)?;
    util::atomic_write_text(output_md, &md).context("writing output")?;
    Ok(())
}

/// Port of `_apply_image_ocr_if_enabled`.
fn apply_image_ocr_if_enabled(
    input_pdf: &str,
    md: &str,
    opts: &ConvertOptions,
) -> Result<String> {
    if !opts.image_ocr {
        return Ok(md.to_string());
    }
    let blocks = extract_image_ocr_blocks(
        input_pdf,
        &opts.image_ocr_lang,
        opts.image_ocr_min_chars,
    )?;
    if blocks.is_empty() {
        return Ok(md.to_string());
    }
    let (merged, inserted) = inject::inject_image_ocr_into_markdown(
        md,
        &blocks,
        opts.backend.as_str(),
    );
    if inserted > 0 {
        util::warn(&format!("image OCR inserted {inserted} block(s)"));
    }
    Ok(merged)
}

fn extract_image_ocr_blocks(
    input_pdf: &str,
    lang: &str,
    min_chars: usize,
) -> Result<Vec<ImageOcrBlock>> {
    extract::extract_image_ocr_blocks(input_pdf, lang, min_chars)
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

/// Renderiza el IR a Markdown (subcomando `md`).
fn emit_md(input_pdf_str: &str, output: Option<&std::path::Path>) -> i32 {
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
    let md = md::render(&ir);
    match output {
        Some(path) => match util::atomic_write_text(path, &md) {
            Ok(()) => {
                println!("Converted '{input_pdf_str}' -> '{}'", path.display());
                0
            }
            Err(e) => {
                util::warn(&format!("escribiendo {}: {e}", path.display()));
                1
            }
        },
        None => {
            print!("{md}");
            0
        }
    }
}

fn convert_single(
    opts: &ConvertOptions,
    input_pdf_str: &str,
    output_md: &Option<String>,
) -> i32 {
    let input_pdf = match resolve_input_path(input_pdf_str) {
        Ok(p) => p,
        Err(_) => {
            return util::die(
                &format!("input file '{input_pdf_str}' does not exist"),
                2,
            )
        }
    };
    let output_md = match output_md {
        Some(o) => PathBuf::from(o),
        None => default_output_path(&input_pdf),
    };

    let res = convert_one(opts, &input_pdf, &output_md);
    match res {
        Ok(()) => {
            println!(
                "Converted '{input_pdf_str}' -> '{}'",
                output_md.display()
            );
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
            if inp.extension().is_some_and(|x| x.eq_ignore_ascii_case("pdf")) {
                let out_name = if batch.suffix_backend {
                    format!("{}.{}.md", stem_of(&inp), opts.backend.as_str())
                } else {
                    format!("{}.md", stem_of(&inp))
                };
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
            let out_rel = if batch.suffix_backend {
                Path::new(&format!(
                    "{}.{}.md",
                    stem_of(rel),
                    opts.backend.as_str()
                ))
                .to_path_buf()
            } else {
                rel.with_extension("md")
            };
            work_items.push((pdf, output_dir.join(out_rel)));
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
                    results.push((
                        "skipped",
                        pdf.clone(),
                        out.clone(),
                        "up-to-date".into(),
                    ));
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
    let queue =
        std::sync::Arc::new(std::sync::atomic::AtomicUsize::from(planned.len()));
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
            results
                .lock()
                .unwrap()
                .push((status, pdf.clone(), out.clone(), msg.clone()));
            if verbose {
                let extra = if msg.is_empty() {
                    String::new()
                } else {
                    format!(" ({msg})")
                };
                println!(
                    "{status}\t{}\t->\t{}{extra}",
                    pdf.display(),
                    out.display()
                );
            }
        }));
    }
    for t in threads {
        t.join().ok();
    }

    let results = results.lock().unwrap().clone();
    let converted = results.iter().filter(|r| r.0 == "converted").count();
    let failed = results.iter().filter(|r| r.0 == "failed").count();
    let skipped = results.iter().filter(|r| r.0 == "skipped").count();
    println!(
        "Batch complete: converted={converted} skipped={skipped} failed={failed}"
    );
    if failed > 0 {
        for (status, pdf, out, msg) in &results {
            if *status == "failed" {
                eprintln!(
                    "failed\t{}\t->\t{}\t({msg})",
                    pdf.display(),
                    out.display()
                );
            }
        }
        return 1;
    }
    0
}

fn stem_of(p: &Path) -> String {
    p.file_stem().unwrap_or_default().to_string_lossy().to_string()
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
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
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
        '*' => (t..=txt.len())
            .any(|skip| matches_at(pat, p + 1, txt, skip)),
        '?' => t < txt.len() && matches_at(pat, p + 1, txt, t + 1),
        c => t < txt.len() && txt[t] == c && matches_at(pat, p + 1, txt, t + 1),
    }
}