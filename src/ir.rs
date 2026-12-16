//! IR interno (spec [002](../../../wiki/specs/002-ir.md)).
//!
//! Contrato entre la capa de extracción y la de Markdown: ninguna capa
//! consume la salida cruda de otra.

use std::collections::BTreeMap;

/// Rectángulo en puntos PDF, origen arriba-izquierda (REQ-IR-2).
#[derive(Clone, Copy, Debug, PartialEq, Default, serde::Serialize)]
pub struct Rect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Rect {
    pub fn area(&self) -> f32 {
        let w = (self.x1 - self.x0).max(0.0);
        let h = (self.y1 - self.y0).max(0.0);
        w * h
    }

    /// Fracción de `self` cubierta por `other` (REQ-EXT-8).
    pub fn covered_by(&self, other: &Rect) -> f32 {
        let ix = self.x1.min(other.x1) - self.x0.max(other.x0);
        let iy = self.y1.min(other.y1) - self.y0.max(other.y0);
        let area = self.area();
        if area <= 0.0 {
            0.0
        } else {
            (ix.max(0.0) * iy.max(0.0)) / area
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum BlockKind {
    Text,
    Image,
    Table,
    Drawing,
}

/// Bloque de una página, en orden de lectura (REQ-IR-1).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Block {
    pub kind: BlockKind,
    pub bbox: Rect,
    /// Texto plano: la concatenación de `spans`, la que usan el recuento de
    /// caracteres y el harness.
    pub text: Option<String>,
    /// La misma información con estilo y estructura (REQ-IR-7).
    pub spans: Vec<Span>,
    /// Verdadero si el bloque se repite en otras páginas (REQ-MD-9): una
    /// cabecera o un pie, no contenido.
    pub repeated: bool,
    pub image: Option<Image>,
    pub table: Option<Table>,
    /// Orden de lectura dentro de la página.
    pub z: i32,
}

/// Un trozo de texto con estilo uniforme.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Span {
    pub text: String,
    pub bbox: Rect,
    pub font: String,
    /// Bits de `flags` de pymupdf: negrita, cursiva, monoespaciada…
    pub flags: u32,
    /// Bits de `char_flags` de MuPDF: tachado, subrayado, resaltado…
    pub char_flags: u32,
    /// Índice de línea dentro del bloque, para conservar los saltos blandos
    /// (REQ-MD-8).
    pub line: u32,
    /// Tamaño en puntos.
    pub size: f32,
    /// Nivel de encabezado (`#`*n*), `None` en texto de cuerpo.
    pub header: Option<u8>,
    /// URI del `/Annots` que cubre el trozo, si lo hay.
    pub href: Option<String>,
}

/// Raster original de una imagen, sin reescalar (REQ-IR-3).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    pub channel: Channel,
    pub data: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Channel {
    Gray,
    Rgb,
    Cmyk,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct OcrResult {
    pub text: String,
    pub words: Vec<Word>,
    pub confidence: f32,
    /// Identifica de forma exacta el modelo (REQ-IR-4).
    pub engine: String,
    pub model: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Word {
    pub text: String,
    /// Bbox en píxeles del raster.
    pub bbox: Rect,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Image {
    pub id: u32,
    pub bbox: Rect,
    pub raster: Raster,
    pub ocr: Option<OcrResult>,
    /// Marcada cuando la imagen ya apareció en otra página (REQ-EXT-9).
    pub duplicate: bool,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Table {
    pub rows: Vec<Vec<Cell>>,
    pub header: Option<usize>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Cell {
    pub text: String,
    pub bbox: Rect,
    pub colspan: u16,
    pub rowspan: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Rotation {
    Degrees0,
    Degrees90,
    Degrees180,
    Degrees270,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Page {
    pub index: usize,
    pub size: Rect,
    pub rotation: Rotation,
    pub blocks: Vec<Block>,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Meta {
    pub title: String,
    pub author: String,
    pub pages: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Document {
    pub pages: Vec<Page>,
    pub meta: Meta,
}

impl Document {
    pub fn page(&self, index: usize) -> Option<&Page> {
        self.pages.get(index)
    }

    /// Bloques de una página ordenados por `z` (REQ-IR-1).
    pub fn blocks(&self, page: usize) -> Vec<&Block> {
        let mut v: Vec<&Block> = self
            .pages
            .get(page)
            .map(|p| p.blocks.iter().collect())
            .unwrap_or_default();
        v.sort_by_key(|b| b.z);
        v
    }

    /// Imágenes de todo el documento, con su página.
    pub fn images(&self) -> Vec<(usize, &Image)> {
        let mut out = vec![];
        for (pi, page) in self.pages.iter().enumerate() {
            for b in &page.blocks {
                if let Some(img) = &b.image {
                    out.push((pi, img));
                }
            }
        }
        out
    }

    /// Conteo de caracteres alfanuméricos por página (REQ-EXT-5).
    pub fn alnum_count(&self, page: usize) -> usize {
        self.pages
            .get(page)
            .map(|p| {
                p.blocks
                    .iter()
                    .filter_map(|b| b.text.as_deref())
                    .map(|t| t.chars().filter(|c| c.is_alphanumeric()).count())
                    .sum()
            })
            .unwrap_or(0)
    }

    /// Metadatos serializados con claves en orden alfabético (REQ-IR-5).
    pub fn meta_json(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        m.insert("author".into(), self.meta.author.clone());
        m.insert("pages".into(), self.meta.pages.to_string());
        m.insert("title".into(), self.meta.title.clone());
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(kind: BlockKind, z: i32) -> Block {
        Block {
            kind,
            bbox: Rect::default(),
            text: None,
            spans: vec![],
            repeated: false,
            image: None,
            table: None,
            z,
        }
    }

    #[test]
    fn blocks_are_sorted_by_reading_order() {
        let doc = Document {
            pages: vec![Page {
                index: 0,
                size: Rect::default(),
                rotation: Rotation::Degrees0,
                blocks: vec![
                    block(BlockKind::Text, 2),
                    block(BlockKind::Image, 0),
                    block(BlockKind::Text, 1),
                ],
            }],
            meta: Meta::default(),
        };
        let zs: Vec<i32> = doc.blocks(0).iter().map(|b| b.z).collect();
        assert_eq!(zs, vec![0, 1, 2]);
    }

    #[test]
    fn coverage_of_a_full_page_background_is_one() {
        let page = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
        let full = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
        assert_eq!(page.covered_by(&full), 1.0);
    }

    #[test]
    fn a_corner_covers_a_fraction_of_the_page() {
        let page = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
        let corner = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 10.0,
            y1: 10.0,
        };
        assert!((page.covered_by(&corner) - 0.01).abs() < 1e-6);
    }

    #[test]
    fn alnum_count_ignores_punctuation() {
        let doc = Document {
            pages: vec![Page {
                index: 0,
                size: Rect::default(),
                rotation: Rotation::Degrees0,
                blocks: vec![Block {
                    kind: BlockKind::Text,
                    bbox: Rect::default(),
                    text: Some("a b, 12!".to_string()),
                    spans: vec![],
                    repeated: false,
                    image: None,
                    table: None,
                    z: 0,
                }],
            }],
            meta: Meta::default(),
        };
        assert_eq!(doc.alnum_count(0), 4);
    }

    #[test]
    fn meta_json_keys_are_sorted() {
        let doc = Document {
            pages: vec![],
            meta: Meta {
                title: "t".into(),
                author: "a".into(),
                pages: 3,
            },
        };
        let json = doc.meta_json();
        let keys: Vec<&str> = json.keys().map(|s| s.as_str()).collect();
        assert_eq!(keys, vec!["author", "pages", "title"]);
    }
}
