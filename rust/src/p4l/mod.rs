//! Port of the pymupdf4llm "rag" path: pure-Rust PDF to Markdown.
//!
//! The Python library reaches MuPDF for text extraction and table hunting.
//! This module reproduces the same pipeline from the PDF objects directly, so
//! the binary stays free of a Python (or C) dependency. Each stage mirrors a
//! Python helper and is unit-testable on its own.

pub mod actualtext;
pub mod bgcolor;
pub mod columns;
pub mod drawings;
pub mod edges;
pub mod finder;
pub mod font;
pub mod headers;
pub mod lines;
pub mod links;
pub mod markdown;
pub mod page;
pub mod rag;
pub mod styles;
pub mod rect;
pub mod span;
pub mod table;
pub mod text;
pub mod utils;
pub mod words;
