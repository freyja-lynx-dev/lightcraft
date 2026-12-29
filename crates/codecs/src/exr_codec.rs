//! OpenEXR codec: encode (16-bit half-float / 32-bit float) and decode (flat RGB / grayscale / RGBA)
//! with linear light and `chromaticities` colour-space metadata.

use std::io::Cursor;

use exr::meta::MetaData;
use exr::meta::attribute::Chromaticities;
use exr::prelude::{
    Blocks, Compression, Encoding, FlatSamples, Image, Layer, LayerAttributes, LineOrder, ReadChannels, ReadLayers, SpecificChannels, Vec2,
    WritableImage, f16,
};
use lightcraft_color::{RgbSpace, Xy};
use lightcraft_raster::resample::{Filter, fit_size};
use lightcraft_raster::{Plane, Rgb32f};
use serde::{Deserialize, Serialize};

use crate::space::{NamedSpace, SourceSpace, SpaceOrigin, Trc, rgb_to_xyz_d50};
use crate::{DecodeOptions, Decoded, Error, Format, Result};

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

/// Read dimensions from an OpenEXR header without decoding pixels.
pub(crate) fn header(bytes: &[u8]) -> Result<(u32, u32, u16)> {
    let meta = MetaData::read_from_buffered(Cursor::new(bytes), false).map_err(|e| Error::Malformed(Format::Exr, e.to_string()))?;
    let h = meta.headers.first().ok_or_else(|| Error::Malformed(Format::Exr, "no layers in EXR".into()))?;
    if h.deep {
        return Err(Error::Unsupported(Format::Exr, "deep EXR images are not supported"));
    }
    let w = u32::try_from(h.layer_size.0).map_err(|_| Error::Malformed(Format::Exr, "width out of range".into()))?;
    let ht = u32::try_from(h.layer_size.1).map_err(|_| Error::Malformed(Format::Exr, "height out of range".into()))?;
    if w == 0 || ht == 0 {
        return Err(Error::Malformed(Format::Exr, "EXR has zero dimension".into()));
    }
    Ok((w, ht, 1))
}

#[inline]
fn sanitize_sample(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_sign_positive() && v.is_infinite() {
        65504.0
    } else {
        0.0
    }
}

fn channel_as_f32(samples: &FlatSamples, idx: usize) -> f32 {
    match samples {
        FlatSamples::F16(v) => v.get(idx).map_or(0.0, |x| sanitize_sample(x.to_f32())),
        FlatSamples::F32(v) => v.get(idx).map_or(0.0, |&x| sanitize_sample(x)),
        FlatSamples::U32(v) => v.get(idx).map_or(0.0, |&x| x as f32 / u32::MAX as f32),
    }
}

fn sample_bit_depth(samples: &FlatSamples) -> u8 {
    match samples {
        FlatSamples::F16(_) => 16,
        FlatSamples::F32(_) | FlatSamples::U32(_) => 32,
    }
}

fn source_space_from_chromaticities(chroma: Option<Chromaticities>) -> SourceSpace {
    let linear_trc = Some([Trc::Linear, Trc::Linear, Trc::Linear]);
    let Some(c) = chroma else {
        let mut s = SourceSpace::named(NamedSpace::Srgb, SpaceOrigin::Untagged);
        s.trc = linear_trc;
        return s;
    };
    let coords = [c.red.0, c.red.1, c.green.0, c.green.1, c.blue.0, c.blue.1, c.white.0, c.white.1];
    if !coords.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 1.0) {
        let mut s = SourceSpace::named(NamedSpace::Srgb, SpaceOrigin::Untagged);
        s.trc = linear_trc;
        return s;
    }
    let rgb_space = RgbSpace {
        name: "EXR",
        r: Xy::new(f64::from(c.red.0), f64::from(c.red.1)),
        g: Xy::new(f64::from(c.green.0), f64::from(c.green.1)),
        b: Xy::new(f64::from(c.blue.0), f64::from(c.blue.1)),
        white: Xy::new(f64::from(c.white.0), f64::from(c.white.1)),
    };
    let to_xyz_d50 = rgb_to_xyz_d50(&rgb_space);
    let named = NamedSpace::recognize(&to_xyz_d50);
    SourceSpace { named, to_xyz_d50, trc: linear_trc, origin: SpaceOrigin::Container }
}

/// Decode a flat OpenEXR image (RGB, RGBA, or grayscale Y/YA) into linear [`Rgb32f`].
pub(crate) fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<Decoded> {
    let (sw, sh, _) = header(bytes)?;
    let pixels = u64::from(sw).saturating_mul(u64::from(sh));
    if pixels > opts.max_pixels {
        return Err(Error::TooLarge(pixels, opts.max_pixels));
    }

    let img = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))
        .map_err(|e| Error::Malformed(Format::Exr, e.to_string()))?;

    let w = img.layer_data.size.0;
    let h = img.layer_data.size.1;
    let n = w.checked_mul(h).ok_or_else(|| Error::Malformed(Format::Exr, "dimensions overflow".into()))?;
    if n == 0 {
        return Err(Error::Malformed(Format::Exr, "EXR layer has zero pixels".into()));
    }

    let channels = &img.layer_data.channel_data.list;
    let find = |name: &str| channels.iter().find(|c| c.name.eq_case_insensitive(name));
    let (r_ch, g_ch, b_ch, y_ch, a_ch) = (find("R"), find("G"), find("B"), find("Y"), find("A"));

    let (rgb, bit_depth, grayscale) = match (r_ch, g_ch, b_ch) {
        (Some(r), Some(g), Some(b)) => {
            let mut data = Vec::with_capacity(n);
            for i in 0..n {
                data.push([channel_as_f32(&r.sample_data, i), channel_as_f32(&g.sample_data, i), channel_as_f32(&b.sample_data, i)]);
            }
            (Rgb32f { width: w, height: h, data }, sample_bit_depth(&r.sample_data), false)
        }
        _ => {
            let y = y_ch.ok_or_else(|| Error::Unsupported(Format::Exr, "EXR layer has neither RGB nor Y channels"))?;
            let mut data = Vec::with_capacity(n);
            for i in 0..n {
                let v = channel_as_f32(&y.sample_data, i);
                data.push([v, v, v]);
            }
            (Rgb32f { width: w, height: h, data }, sample_bit_depth(&y.sample_data), true)
        }
    };

    let (alpha, has_alpha) = match a_ch {
        Some(a) => {
            let mut data = Vec::with_capacity(n);
            let mut any_transparent = false;
            for i in 0..n {
                let av = channel_as_f32(&a.sample_data, i).clamp(0.0, 1.0);
                if av < 1.0 - 1e-4 {
                    any_transparent = true;
                }
                data.push(av);
            }
            if any_transparent { (Some(Plane { width: w, height: h, data }), true) } else { (None, false) }
        }
        None => (None, false),
    };

    let (rgb, alpha) = match opts.max_size {
        Some((mw, mh)) if mw > 0 && mh > 0 && (w > mw as usize || h > mh as usize) => {
            let factor = (w as f64 / f64::from(mw)).max(h as f64 / f64::from(mh));
            let filter = if factor >= 2.0 { Filter::Lanczos3 } else { Filter::Mitchell };
            let (tw, th) = fit_size(w, h, mw as usize, mh as usize);
            let (tw, th) = (tw.min(w), th.min(h));
            if (tw, th) != (w, h) { crate::convert::resize_decoded(rgb, alpha, tw, th, filter) } else { (rgb, alpha) }
        }
        _ => (rgb, alpha),
    };

    let space = source_space_from_chromaticities(img.attributes.chromaticities);
    let out_w = rgb.width as u32;
    let out_h = rgb.height as u32;

    Ok(Decoded {
        format: Format::Exr,
        image: rgb,
        alpha,
        space,
        bit_depth,
        float: true,
        has_alpha,
        grayscale,
        cmyk: false,
        orientation: 1,
        exif: None,
        xmp: None,
        icc: None,
        width: out_w,
        height: out_h,
        source_width: sw,
        source_height: sh,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_half_and_full_float_exr_with_chromaticities() {
        let rgb = vec![0.0_f32, 0.18, 1.5, 2.25, 0.5, 0.25, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        for (half, comp, expected_bd) in [(true, ExrCompression::Piz, 16), (true, ExrCompression::Zip, 16), (false, ExrCompression::None, 32)] {
            let bytes = encode_exr(2, 2, &rgb, NamedSpace::Rec2020, half, comp).unwrap_or_else(|e| panic!("encode failed: {e}"));
            assert_eq!(&bytes[..4], &[0x76, 0x2f, 0x31, 0x01]);
            assert_eq!(crate::sniff(&bytes), Some(Format::Exr));

            let hdr = crate::read_header(&bytes).unwrap_or_else(|e| panic!("header failed: {e}"));
            assert_eq!((hdr.format, hdr.width, hdr.height, hdr.orientation), (Format::Exr, 2, 2, 1));

            let dec = crate::decode(&bytes, DecodeOptions::default()).unwrap_or_else(|e| panic!("decode failed: {e}"));
            assert_eq!((dec.width, dec.height, dec.bit_depth, dec.float), (2, 2, expected_bd, true));
            assert_eq!(dec.space.named, Some(NamedSpace::Rec2020));
            assert!(dec.space.is_working());
            assert!((dec.image.data[0][1] - 0.18).abs() < 1e-3);
            assert!((dec.image.data[0][2] - 1.5).abs() < 1e-2);
            assert!((dec.image.data[1][0] - 2.25).abs() < 1e-2);
        }
    }
}
