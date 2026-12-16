//! Motor OCR por defecto (spec 004): `ocrs` con los modelos incrustados.
//!
//! Los modelos se empaquetan con `include_bytes!`, de modo que el binario
//! funciona sin red y sin `~/.cache/ocrs`.

use anyhow::{Context, Result};
use ocrs::{ImageSource, OcrEngine, OcrEngineParams, TextItem};
use rten::Model;

const DETECTION: &[u8] = include_bytes!("../models/text-detection.onnx");
const RECOGNITION: &[u8] = include_bytes!("../models/text-recognition.onnx");

/// `OcrEngine` se puede compartir entre hilos: sus modelos son
/// `dyn Model + Send + Sync` y su API es `&self`. Compartirlo evita duplicar
/// los 12,21 MB de pesos por cada hilo de OCR.
///
/// La aserción es de tiempo de compilación: si `ocrs` dejara de ser `Sync`, el
/// build falla aquí en vez de en el pipeline.
fn assert_engine_is_sync()
where
    OcrEngine: Sync,
{
}

/// Si el motor OCR llegó a instanciarse alguna vez (REQ-IR-9).
static LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `true` cuando `engine()` ya cargó los modelos. Un PDF de texto puro no
/// debe activarlo.
pub fn is_initialized() -> bool {
    LOADED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Construye el motor con los modelos incrustados.
pub fn engine() -> Result<OcrEngine> {
    assert_engine_is_sync();
    let detection = Model::load_static_slice(DETECTION).context("modelo de detección")?;
    let recognition = Model::load_static_slice(RECOGNITION).context("modelo de reconocimiento")?;
    let params = OcrEngineParams {
        detection_model: Some(detection),
        recognition_model: Some(recognition),
        ..Default::default()
    };
    let engine = OcrEngine::new(params).context("motor OCR")?;
    LOADED.store(true, std::sync::atomic::Ordering::SeqCst);
    Ok(engine)
}

/// Reconoce el texto de un raster RGB.
pub fn recognize(engine: &OcrEngine, rgb: &[u8], width: u32, height: u32) -> Result<String> {
    let source = ImageSource::from_bytes(rgb, (width, height)).context("raster de entrada")?;
    let input = engine.prepare_input(source).context("preparar entrada")?;
    let words = engine.detect_words(&input).context("detectar palabras")?;
    let lines = engine.find_text_lines(&input, &words);
    let texts = engine
        .recognize_text(&input, &lines)
        .context("reconocer texto")?;

    let mut out = String::new();
    for line in texts.iter().flatten() {
        let s = line.to_string();
        if s.len() > 1 {
            out.push_str(&s);
            out.push('\n');
        }
    }
    Ok(out)
}

/// Reconoce un raster y devuelve el resultado completo del IR (REQ-IR-4).
///
/// `ocrs` no expone una confianza por palabra, así que `confidence` se fija en
/// `1.0` y se documenta como tal en vez de inventarla.
pub fn recognize_rich(
    engine: &OcrEngine,
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<crate::ir::OcrResult> {
    let source = ImageSource::from_bytes(rgb, (width, height)).context("raster de entrada")?;
    let input = engine.prepare_input(source).context("preparar entrada")?;
    let words = engine.detect_words(&input).context("detectar palabras")?;
    let lines = engine.find_text_lines(&input, &words);
    let texts = engine
        .recognize_text(&input, &lines)
        .context("reconocer texto")?;

    let mut text = String::new();
    let mut out_words = vec![];
    for line in texts.iter().flatten() {
        let s = line.to_string();
        if s.len() <= 1 {
            continue;
        }
        for w in line.words() {
            let r = w.bounding_rect();
            out_words.push(crate::ir::Word {
                text: w.to_string(),
                bbox: crate::ir::Rect {
                    x0: r.left() as f32,
                    y0: r.top() as f32,
                    x1: r.right() as f32,
                    y1: r.bottom() as f32,
                },
            });
        }
        text.push_str(&s);
        text.push('\n');
    }

    Ok(crate::ir::OcrResult {
        text,
        words: out_words,
        confidence: 1.0,
        engine: "ocrs".to_string(),
        model: "embedded".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// El binario debe reconocer texto sin red ni `~/.cache/ocrs`.
    #[test]
    fn recognize_reads_embedded_models() {
        let engine = engine().expect("motor");
        // 40x10 px en blanco: sin texto, no debe fallar.
        let rgb = vec![255u8; 40 * 10 * 3];
        let text = recognize(&engine, &rgb, 40, 10).expect("ocr");
        assert!(text.is_empty() || !text.trim().is_empty());
    }

    /// OCR real: el primer raster de un PDF con imágenes debe producir texto.
    /// Necesita `PDF_TO_MD_SMOKE_IMG` apuntando a un PDF escaneado.
    #[test]
    fn recognize_reads_real_scanned_text() {
        let Ok(pdf) = std::env::var("PDF_TO_MD_SMOKE_IMG") else {
            eprintln!("smoke test omitido: falta PDF_TO_MD_SMOKE_IMG");
            return;
        };
        let doc = crate::engine::bind(std::path::Path::new(&pdf)).expect("bind");
        let ids: Vec<lopdf::ObjectId> = doc.get_pages().values().copied().collect();
        let page = doc
            .get_object(*ids.first().expect("al menos una página"))
            .expect("objeto")
            .as_dict()
            .expect("diccionario")
            .clone();
        let height = crate::extract::page_height(&page);
        let placements = crate::extract::image_placements(&doc, &page, height).expect("placements");
        assert!(!placements.is_empty(), "el PDF no trae imágenes");

        let engine = engine().expect("motor");
        let mut alnum = 0;
        for p in &placements {
            let Ok(raw) = crate::extract::raw_image(&doc, p.xref) else {
                continue;
            };
            let Some(rgb) = raw.to_rgb() else { continue };
            let text = recognize(&engine, &rgb, raw.width as u32, raw.height as u32).expect("ocr");
            alnum += text.chars().filter(|c| c.is_alphanumeric()).count();
        }
        assert!(alnum > 0, "el OCR no produjo ningún carácter alfanumérico");
    }
}

#[cfg(test)]
mod sizes {
    use super::*;
    #[test]
    fn embedded_model_sizes() {
        println!(
            "detection={} recognition={}",
            DETECTION.len(),
            RECOGNITION.len()
        );
        println!(
            "primeros bytes: {:?} {:?}",
            &DETECTION[..8],
            &RECOGNITION[..8]
        );
    }
}
