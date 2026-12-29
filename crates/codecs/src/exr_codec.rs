//! OpenEXR encoder (16-bit half-float and 32-bit float, linear RGB with chromaticities).

use std::io::Cursor;

use exr::meta::attribute::Chromaticities;
use exr::prelude::{Blocks, Compression, Encoding, Image, Layer, LayerAttributes, LineOrder, SpecificChannels, Vec2, WritableImage, f16};
use serde::{Deserialize, Serialize};

use crate::{Error, NamedSpace, Result};

/// OpenEXR scanline compression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExrCompression {
    /// Lossless wavelet compression — best ratio for photographic/sensor float data.
    #[default]
    Piz,
    /// Lossless zlib scanline compression (16-line blocks).
    Zip,
    /// Uncompressed scanlines (fastest write, largest files).
    None,
}

impl ExrCompression {
    fn to_exr(self) -> Compression {
        match self {
            Self::Piz => Compression::PIZ,
            Self::Zip => Compression::ZIP16,
            Self::None => Compression::Uncompressed,
        }
    }
}

/// Encode linear-light interleaved RGB `f32` samples as a single-part OpenEXR file.
///
/// Writes the colour space's CIE xy primaries and white point into the standard `chromaticities`
/// header attribute so downstream tools (`vkdt`, DaVinci Resolve, Blender, Nuke, …) know the
/// exact primaries without guessing.
pub fn encode_exr(width: u32, height: u32, rgb: &[f32], space: NamedSpace, half_float: bool, compression: ExrCompression) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(Error::Encode("EXR image has zero dimension".into()));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w.checked_mul(h).and_then(|n| n.checked_mul(3)).ok_or_else(|| Error::Encode("EXR dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(Error::Encode(format!("EXR expected {expected} samples for {width}×{height} RGB, got {}", rgb.len())));
    }

    let s = space.rgb_space();
    let chromaticities = Chromaticities {
        red: Vec2(s.r.x as f32, s.r.y as f32),
        green: Vec2(s.g.x as f32, s.g.y as f32),
        blue: Vec2(s.b.x as f32, s.b.y as f32),
        white: Vec2(s.white.x as f32, s.white.y as f32),
    };
    let encoding = Encoding { compression: compression.to_exr(), blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
    let attrs = LayerAttributes::named("main");

    let mut out = Cursor::new(Vec::new());
    if half_float {
        let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
            let base = (y * w + x) * 3;
            let r = rgb.get(base).copied().unwrap_or(0.0);
            let g = rgb.get(base + 1).copied().unwrap_or(0.0);
            let b = rgb.get(base + 2).copied().unwrap_or(0.0);
            (f16::from_f32(r), f16::from_f32(g), f16::from_f32(b))
        });
        let mut image = Image::from_layer(Layer::new((w, h), attrs, encoding, channels));
        image.attributes.chromaticities = Some(chromaticities);
        image.write().to_buffered(&mut out).map_err(|e| Error::Encode(e.to_string()))?;
    } else {
        let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
            let base = (y * w + x) * 3;
            let r = rgb.get(base).copied().unwrap_or(0.0);
            let g = rgb.get(base + 1).copied().unwrap_or(0.0);
            let b = rgb.get(base + 2).copied().unwrap_or(0.0);
            (r, g, b)
        });
        let mut image = Image::from_layer(Layer::new((w, h), attrs, encoding, channels));
        image.attributes.chromaticities = Some(chromaticities);
        image.write().to_buffered(&mut out).map_err(|e| Error::Encode(e.to_string()))?;
    }

    Ok(out.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::*;

    #[test]
    fn encodes_half_and_full_float_exr_with_chromaticities() {
        let rgb = vec![0.0_f32, 0.18, 1.5, 2.25, 0.5, 0.25, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        for (half, comp) in [(true, ExrCompression::Piz), (true, ExrCompression::Zip), (false, ExrCompression::None)] {
            let bytes = encode_exr(2, 2, &rgb, NamedSpace::Rec2020, half, comp).unwrap_or_else(|e| panic!("encode failed: {e}"));
            // OpenEXR magic number: 0x76, 0x2f, 0x31, 0x01
            assert_eq!(&bytes[..4], &[0x76, 0x2f, 0x31, 0x01]);
            // Round-trip via exr reader
            let read = exr::prelude::read()
                .no_deep_data()
                .largest_resolution_level()
                .all_channels()
                .first_valid_layer()
                .all_attributes()
                .from_buffered(Cursor::new(&bytes))
                .unwrap_or_else(|e| panic!("read failed: {e}"));
            assert_eq!(read.layer_data.size, Vec2(2, 2));
            let c = read.attributes.chromaticities.unwrap_or_else(|| panic!("missing chromaticities"));
            assert!((c.red.0 - 0.708).abs() < 1e-4);
            assert!((c.green.1 - 0.797).abs() < 1e-4);
        }
    }
}
