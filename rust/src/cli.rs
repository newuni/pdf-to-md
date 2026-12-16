//! CLI surface ported from `build_parser` / `_normalize_argv_for_subcommands`.

use clap::{Parser, Subcommand, ValueEnum};

/// Backend choices, mirroring the Python `--backend` options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    Auto,
    Poppler,
    Pymupdf4llm,
    Docling,
}

impl Backend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::Poppler => "poppler",
            Backend::Pymupdf4llm => "pymupdf4llm",
            Backend::Docling => "docling",
        }
    }
}

#[derive(Parser)]
#[command(
    name = "pdf-to-md",
    version,
    about = "Convert PDF to Markdown using poppler / pymupdf4llm / docling (Rust port)"
)]
pub struct Args {
    #[arg(
        long,
        value_enum,
        env = "PDF_TO_MD_BACKEND",
        default_value = "pymupdf4llm",
        help = "Backend to use. auto: docling > pymupdf4llm > poppler."
    )]
    pub backend: Backend,

    #[arg(long, help = "Overwrite output if it already exists.")]
    pub force: bool,

    #[arg(long, help = "Force OCR on for docling.")]
    pub docling_ocr: bool,

    #[arg(long, help = "Force OCR off for docling.")]
    pub docling_no_ocr: bool,

    #[arg(
        long,
        env = "PDF_TO_MD_TEXT_SAMPLE_PAGES",
        default_value_t = 2,
        help = "Pages sampled when detecting scanned PDFs."
    )]
    pub text_sample_pages: i64,

    #[arg(
        long,
        env = "PDF_TO_MD_TEXT_THRESHOLD",
        default_value_t = 30,
        help = "Non-whitespace char threshold below which a PDF is scanned."
    )]
    pub text_threshold: i64,

    #[arg(
        long,
        help = "Disable image OCR enrichment (ON by default)."
    )]
    pub no_image_ocr: bool,

    #[arg(
        long,
        env = "PDF_TO_MD_IMAGE_OCR_LANG",
        default_value = "spa+eng",
        help = "Language passed to tesseract for image OCR."
    )]
    pub image_ocr_lang: String,

    #[arg(
        long,
        env = "PDF_TO_MD_IMAGE_OCR_MIN_CHARS",
        default_value_t = 80,
        help = "Minimum alnum chars for an image OCR block to be kept."
    )]
    pub image_ocr_min_chars: usize,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Convert a single PDF to Markdown (default command).
    Convert {
        /// Input PDF path (or filename under ./input/).
        input_pdf: String,
        /// Output Markdown path (default: ./output/<input_stem>.md).
        output_md: Option<String>,
    },
    /// Emit the document IR as JSON (debugging).
    Ir {
        /// Input PDF path.
        input_pdf: String,
        /// Print the IR as JSON (default).
        #[arg(long, default_value_t = true)]
        json: bool,
    },
    /// Render Markdown from the IR (the path `convert` will take).
    Md {
        /// Input PDF path.
        input_pdf: String,
        /// Output Markdown path (default: stdout).
        output_md: Option<String>,
    },
    /// Convert all PDFs found under one or more directories.
    Batch {
        /// Input directories (or individual PDF files).
        inputs: Vec<String>,
        /// Output directory (default: ./output).
        #[arg(long, default_value = "output")]
        output_dir: String,
        /// Recurse into subdirectories.
        #[arg(long)]
        recursive: bool,
        /// Glob pattern (case-insensitive) for PDFs.
        #[arg(long, default_value = "*.pdf")]
        glob: String,
        /// Exclude pattern (repeatable).
        #[arg(long)]
        exclude: Vec<String>,
        /// Max parallel workers.
        #[arg(long, env = "PDF_TO_MD_WORKERS", default_value_t = 4)]
        workers: i64,
        /// Skip PDFs whose output already exists.
        #[arg(long)]
        skip_existing: bool,
        /// Skip when output exists and is newer than the input PDF.
        #[arg(long)]
        skip_up_to_date: bool,
        /// Write outputs as <name>.<backend>.md.
        #[arg(long)]
        suffix_backend: bool,
        /// Print the conversion plan without writing outputs.
        #[arg(long)]
        dry_run: bool,
        /// Print one line per file.
        #[arg(long)]
        verbose: bool,
    },
}

/// Options that consume the next token as value (for legacy normalization).
const OPTS_WITH_VALUE: &[&str] = &[
    "--backend",
    "--text-sample-pages",
    "--text-threshold",
    "--image-ocr-lang",
    "--image-ocr-min-chars",
];

/// Port of `_normalize_argv_for_subcommands`: insert `convert` when the
/// first positional token is not already a subcommand.
pub fn normalize_argv_for_subcommands(argv: Vec<String>) -> Vec<String> {
    if argv.is_empty() {
        return vec!["--help".to_string()];
    }
    if argv.iter().any(|a| a == "-h" || a == "--help") {
        return argv;
    }

    let mut first_pos: Option<usize> = None;
    let mut i = 0;
    while i < argv.len() {
        let tok = &argv[i];
        if tok == "--" {
            if i + 1 < argv.len() {
                first_pos = Some(i + 1);
            }
            break;
        }
        if OPTS_WITH_VALUE.iter().any(|o| tok.starts_with(&format!("{o}="))) {
            i += 1;
            continue;
        }
        if OPTS_WITH_VALUE.contains(&tok.as_str()) {
            i += 2;
            continue;
        }
        if !tok.starts_with('-') {
            first_pos = Some(i);
            break;
        }
        i += 1;
    }

    let first_pos = match first_pos {
        Some(p) => p,
        None => return argv,
    };

    if matches!(
        argv[first_pos].as_str(),
        "convert" | "batch" | "ir" | "md"
    ) {
        return argv;
    }

    let mut out = argv[..first_pos].to_vec();
    out.push("convert".to_string());
    out.extend(argv[first_pos..].iter().cloned());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_form_gets_convert_inserted() {
        let argv = vec![
            "--backend".to_string(),
            "poppler".to_string(),
            "Doc.pdf".to_string(),
        ];
        let out = normalize_argv_for_subcommands(argv);
        assert_eq!(
            out,
            vec![
                "--backend", "poppler", "convert", "Doc.pdf"
            ]
        );
    }

    #[test]
    fn value_taking_option_keeps_its_value_positional() {
        // `--image-ocr-lang eng`: `eng` is the option's value, not the first
        // positional, so `convert` must land after it.
        let argv = vec![
            "--image-ocr-lang".to_string(),
            "eng".to_string(),
            "Doc.pdf".to_string(),
        ];
        let out = normalize_argv_for_subcommands(argv);
        assert_eq!(
            out,
            vec![
                "--image-ocr-lang", "eng", "convert", "Doc.pdf"
            ]
        );
    }

    #[test]
    fn explicit_subcommand_is_kept() {
        let argv = vec!["batch".to_string(), "input".to_string()];
        let out = normalize_argv_for_subcommands(argv);
        assert_eq!(out, vec!["batch", "input"]);
    }

    #[test]
    fn the_ir_subcommand_is_kept() {
        let argv = vec!["ir".to_string(), "Doc.pdf".to_string()];
        let out = normalize_argv_for_subcommands(argv);
        assert_eq!(out, vec!["ir", "Doc.pdf"]);
    }

    #[test]
    fn help_is_kept() {
        let argv = vec!["--help".to_string()];
        assert_eq!(normalize_argv_for_subcommands(argv), vec!["--help"]);
    }
}