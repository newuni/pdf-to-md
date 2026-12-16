//! `pdf-to-md` Rust port: conversion pipeline library.
//!
//! Modules mirror the private helpers of `pdf_to_md/cli.py`, one module per
//! responsibility, so each piece stays unit-testable in isolation.

pub mod cleanup;
pub mod docling;
pub mod engine;
pub mod extract;
pub mod inject;
pub mod ir;
pub mod md;
pub mod ocr;
pub mod ocrs;
pub mod p4l;
pub mod poppler;
pub mod scanned;
pub mod util;