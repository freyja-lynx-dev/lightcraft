//! OpenEXR codec: encode (16-bit half-float / 32-bit float) and decode (flat RGB / RGBA / grayscale)
//! via `craft-image-codecs`, with linear light, unpremultiplied alpha, and `chromaticities` support.

use craft_image_codecs::{
    ChannelLayout, CodecError, DecodeOptions as CraftDecodeOptions, EncodeOptions as CraftEncodeOptions, ExrCompression as CraftExrCompression,
    Format as CraftFormat, Image as CraftImage, Limits as CraftLimits, SampleType as CraftSampleType,
};
use lightcraft_color::{RgbSpace, Xy};
use lightcraft_raster::resample::{Filter, fit_size};
use lightcraft_raster::{Plane, Rgb32f};
use serde::{Deserialize, Serialize};

use crate::space::{NamedSpace, SourceSpace, SpaceOrigin, Trc, rgb_to_xyz_d50};
use crate::{DecodeOptions, Decoded, Error, Format, Result};

/// Maximum finite magnitude representable by IEEE 754 binary16 (`f16::MAX`).
const F16_MAX: f32 = 65_504.0;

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
    fn to_craft(self) -> CraftExrCompression {
        match self {
            Self::Piz => CraftExrCompression::Piz,
            Self::Zip => CraftExrCompression::Zip16,
            Self::None => CraftExrCompression::None,
        }
    }
}

/// Sanitize a float sample before encoding (no NaN/Inf; clamp to `f16` finite range when half-float).
#[inline]
fn sanitize_for_encode(v: f32, half_float: bool) -> f32 {
    if !v.is_finite() {
        return if v.is_sign_positive() && v.is_infinite() {
            if half_float { F16_MAX } else { 1.0 }
        } else {
            0.0
        };
    }
    if half_float { v.clamp(-F16_MAX, F16_MAX) } else { v }
}

/// Sanitize a decoded float sample (`+Inf -> 1.0`, `NaN / -Inf -> 0.0`, preserving finite HDR > 1.0)
/// so a single corrupt `+Inf` cannot explode into ringing blocks during resampling.
#[inline]
fn sanitize_decoded(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_sign_positive() && v.is_infinite() {
        1.0
    } else {
        0.0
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
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Encode("EXR dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(Error::Encode(format!("EXR expected {expected} samples for {width}×{height} RGB, got {}", rgb.len())));
    }

    let cleaned: Vec<f32> = rgb.iter().map(|&v| sanitize_for_encode(v, half_float)).collect();
    let img = CraftImage::from_f32(width, height, ChannelLayout::Rgb, &cleaned).map_err(|e| Error::Encode(e.to_string()))?;
    let img = if half_float { img.converted(ChannelLayout::Rgb, CraftSampleType::F16) } else { std::borrow::Cow::Borrowed(&img) };

    let s = space.rgb_space();
    let opts = CraftEncodeOptions {
        exr_compression: compression.to_craft(),
        exr_chromaticities: Some([
            [s.r.x as f32, s.r.y as f32],
            [s.g.x as f32, s.g.y as f32],
            [s.b.x as f32, s.b.y as f32],
            [s.white.x as f32, s.white.y as f32],
        ]),
        ..CraftEncodeOptions::default()
    };

    craft_image_codecs::encode(&img, CraftFormat::OpenExr, &opts).map_err(|e| Error::Encode(e.to_string()))
}

fn map_craft_err(e: CodecError, dims: Option<(u32, u32)>) -> Error {
    match e {
        CodecError::Unsupported { .. } => Error::Unsupported(Format::Exr, "unsupported OpenEXR feature"),
        CodecError::LimitExceeded(msg) => match dims {
            Some((w, h)) => Error::TooLarge(u64::from(w), u64::from(h)),
            None => Error::Malformed(Format::Exr, msg),
        },
        other => Error::Malformed(Format::Exr, other.to_string()),
    }
}

/// Cheaply read dimensions from an OpenEXR header without decoding pixels (uncapped by `max_pixels`).
pub(crate) fn size(bytes: &[u8]) -> Result<(u32, u32)> {
    let (w, h) = craft_image_codecs::probe_size(bytes).map_err(|e| map_craft_err(e, None))?;
    if w == 0 || h == 0 {
        return Err(Error::Malformed(Format::Exr, "EXR has zero dimension".into()));
    }
    Ok((w, h))
}

/// Read dimensions from an OpenEXR header and validate against default `max_pixels`.
pub(crate) fn header(bytes: &[u8]) -> Result<(u32, u32, u16)> {
    let (w, h) = size(bytes)?;
    let pixels = u64::from(w).saturating_mul(u64::from(h));
    if pixels > DecodeOptions::default().max_pixels {
        return Err(Error::TooLarge(u64::from(w), u64::from(h)));
    }
    Ok((w, h, 1))
}

/// Scan the first EXR header's raw attributes for the standard 32-byte `chromaticities` attribute
/// (`[rx, ry, gx, gy, bx, by, wx, wy]` little-endian `f32`) without allocating.
fn read_chromaticities(b: &[u8]) -> Option<[[f32; 2]; 4]> {
    if b.get(..4) != Some(&[0x76, 0x2f, 0x31, 0x01][..]) {
        return None;
    }
    let cstr = |at: usize| -> Option<(&[u8], usize)> {
        let rest = b.get(at..)?;
        let n = rest.iter().position(|&c| c == 0)?;
        Some((rest.get(..n)?, at + n + 1))
    };
    let u32_at = |at: usize| b.get(at..at.checked_add(4)?).and_then(|v| <[u8; 4]>::try_from(v).ok()).map(u32::from_le_bytes);
    let f32_at = |at: usize| u32_at(at).map(f32::from_bits);

    let mut at = 8;
    loop {
        let (name, next) = cstr(at)?;
        at = next;
        if name.is_empty() {
            return None;
        }
        let (kind, next) = cstr(at)?;
        let size = usize::try_from(i32::try_from(u32_at(next)?).ok()?).ok()?;
        let value = next.checked_add(4)?;
        let end = value.checked_add(size)?;
        if end > b.len() {
            return None;
        }
        if name == b"chromaticities" && kind == b"chromaticities" && size == 32 {
            return Some([
                [f32_at(value)?, f32_at(value + 4)?],
                [f32_at(value + 8)?, f32_at(value + 12)?],
                [f32_at(value + 16)?, f32_at(value + 20)?],
                [f32_at(value + 24)?, f32_at(value + 28)?],
            ]);
        }
        at = end;
    }
}

fn source_space_from_chromaticities(chroma: Option<[[f32; 2]; 4]>) -> SourceSpace {
    let linear_trc = Some([Trc::Linear, Trc::Linear, Trc::Linear]);
    let default_linear_srgb = || {
        let mut s = SourceSpace::named(NamedSpace::Srgb, SpaceOrigin::Untagged);
        s.trc = linear_trc.clone();
        s
    };
    let Some([r, g, b, w]) = chroma else {
        return default_linear_srgb();
    };
    let coords = [r[0], r[1], g[0], g[1], b[0], b[1], w[0], w[1]];
    // Allow imaginary primaries (e.g. ACES2065-1 AP0 has g=(0,1), b=(0.0001,-0.077)),
    // while guarding divisors and rejecting wildly out-of-range or non-finite values.
    if !coords.iter().all(|v| v.is_finite() && (-2.0..=2.0).contains(v)) {
        return default_linear_srgb();
    }
    if w[1] <= 1e-4 || r[1].abs() <= 1e-6 || g[1].abs() <= 1e-6 || b[1].abs() <= 1e-6 {
        return default_linear_srgb();
    }
    // Reject collinear / degenerate primary triangles before building XYZ matrices.
    let area2 = (r[0] - b[0]) * (g[1] - b[1]) - (g[0] - b[0]) * (r[1] - b[1]);
    if !area2.is_finite() || area2.abs() < 1e-5 {
        return default_linear_srgb();
    }

    let rgb_space = RgbSpace {
        name: "EXR",
        r: Xy::new(f64::from(r[0]), f64::from(r[1])),
        g: Xy::new(f64::from(g[0]), f64::from(g[1])),
        b: Xy::new(f64::from(b[0]), f64::from(b[1])),
        white: Xy::new(f64::from(w[0]), f64::from(w[1])),
    };
    let to_xyz_d50 = rgb_to_xyz_d50(&rgb_space);
    let all_finite = to_xyz_d50.0.iter().flatten().all(|v| v.is_finite());
    let white_y = to_xyz_d50.0[1][0] + to_xyz_d50.0[1][1] + to_xyz_d50.0[1][2];
    if !all_finite || !white_y.is_finite() || white_y <= 1e-3 {
        return default_linear_srgb();
    }
    let named = NamedSpace::recognize(&to_xyz_d50);
    SourceSpace { named, to_xyz_d50, trc: linear_trc, origin: SpaceOrigin::Container }
}

/// Decode a flat OpenEXR image (RGB, RGBA, or grayscale Y/YA) into straight linear [`Rgb32f`].
pub(crate) fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<Decoded> {
    let (sw, sh) = size(bytes)?;
    let pixels = u64::from(sw).saturating_mul(u64::from(sh));
    if pixels > opts.max_pixels {
        return Err(Error::TooLarge(u64::from(sw), u64::from(sh)));
    }

    let mut limits = CraftLimits::default();
    limits.max_pixels = opts.max_pixels;
    let dopts = CraftDecodeOptions { limits, ..CraftDecodeOptions::default() };
    let img = craft_image_codecs::decode_as_with(CraftFormat::OpenExr, bytes, &dopts).map_err(|e| map_craft_err(e, Some((sw, sh))))?;

    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w.checked_mul(h).ok_or_else(|| Error::Malformed(Format::Exr, "dimensions overflow".into()))?;
    if n == 0 {
        return Err(Error::Malformed(Format::Exr, "EXR image has zero pixels".into()));
    }

    let bit_depth = match img.sample_type() {
        CraftSampleType::F16 => 16,
        _ => 32,
    };
    let layout = img.layout();
    let f32_img = img.converted(layout, CraftSampleType::F32);
    let samples = f32_img.to_f32_samples().ok_or_else(|| Error::Malformed(Format::Exr, "failed to read EXR float samples".into()))?;

    let mut rgb_data = Vec::with_capacity(n);
    let mut alpha_data: Option<Vec<f32>> = None;
    let mut any_transparent = false;
    let grayscale = matches!(layout, ChannelLayout::Gray | ChannelLayout::GrayA);

    match layout {
        ChannelLayout::Rgb => {
            for px in samples.chunks_exact(3) {
                rgb_data.push([sanitize_decoded(px[0]), sanitize_decoded(px[1]), sanitize_decoded(px[2])]);
            }
        }
        ChannelLayout::Rgba => {
            let mut a_vec = Vec::with_capacity(n);
            for px in samples.chunks_exact(4) {
                let av = sanitize_decoded(px[3]).clamp(0.0, 1.0);
                if av < 1.0 - 1e-4 {
                    any_transparent = true;
                }
                // OpenEXR stores premultiplied (associated) colour; unpremultiply to straight RGB
                // as `Decoded` expects, preserving HDR values > 1.0.
                let (r, g, b) = if av > 1e-6 {
                    (sanitize_decoded(px[0]) / av, sanitize_decoded(px[1]) / av, sanitize_decoded(px[2]) / av)
                } else {
                    (0.0, 0.0, 0.0)
                };
                rgb_data.push([r, g, b]);
                a_vec.push(av);
            }
            if any_transparent {
                alpha_data = Some(a_vec);
            }
        }
        ChannelLayout::Gray => {
            for &y in &samples {
                let v = sanitize_decoded(y);
                rgb_data.push([v, v, v]);
            }
        }
        ChannelLayout::GrayA => {
            let mut a_vec = Vec::with_capacity(n);
            for px in samples.chunks_exact(2) {
                let av = sanitize_decoded(px[1]).clamp(0.0, 1.0);
                if av < 1.0 - 1e-4 {
                    any_transparent = true;
                }
                let v = if av > 1e-6 { sanitize_decoded(px[0]) / av } else { 0.0 };
                rgb_data.push([v, v, v]);
                a_vec.push(av);
            }
            if any_transparent {
                alpha_data = Some(a_vec);
            }
        }
        _ => return Err(Error::Unsupported(Format::Exr, "unsupported OpenEXR channel layout")),
    }

    let rgb = Rgb32f { width: w, height: h, data: rgb_data };
    let alpha = alpha_data.map(|data| Plane { width: w, height: h, data });
    let has_alpha = alpha.is_some();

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

    let space = source_space_from_chromaticities(read_chromaticities(bytes));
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

    #[test]
    fn half_float_encode_clamps_hdr_overflow_and_sanitizes_nan() {
        let rgb = vec![100_000.0_f32, f32::NAN, f32::INFINITY, -100_000.0, f32::NEG_INFINITY, 0.5];
        let bytes = encode_exr(2, 1, &rgb, NamedSpace::Rec2020, true, ExrCompression::Piz).unwrap_or_else(|e| panic!("encode failed: {e}"));
        let dec = crate::decode(&bytes, DecodeOptions::default()).unwrap_or_else(|e| panic!("decode failed: {e}"));
        assert!(dec.image.data.iter().flatten().all(|v| v.is_finite()), "all decoded samples must be finite");
        assert!((dec.image.data[0][0] - F16_MAX).abs() < 64.0);
        assert_eq!(dec.image.data[0][1], 0.0);
    }

    #[test]
    fn aces_ap0_chromaticities_accepted_and_collinear_rejected() {
        // SMPTE ST 2065-1 ACES AP0 has imaginary green (0,1) and blue (0.0001,-0.077)
        let ap0 = [[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.0770], [0.32168, 0.33767]];
        let s = source_space_from_chromaticities(Some(ap0));
        assert_eq!(s.origin, SpaceOrigin::Container);
        assert!(s.to_xyz_d50.0.iter().flatten().all(|v| v.is_finite()));

        // Degenerate collinear primaries fall back to untagged linear sRGB
        let bad = [[0.3, 0.3], [0.3, 0.3], [0.3, 0.3], [0.3127, 0.329]];
        let s_bad = source_space_from_chromaticities(Some(bad));
        assert_eq!(s_bad.origin, SpaceOrigin::Untagged);
        assert_eq!(s_bad.named, Some(NamedSpace::Srgb));
    }

    #[test]
    fn premultiplied_rgba_exr_unpremultiplies_cleanly() {
        // 50% opaque white stored premultiplied in EXR as (0.5, 0.5, 0.5, 0.5)
        let img = CraftImage::from_f32(1, 1, ChannelLayout::Rgba, &[0.5, 0.5, 0.5, 0.5]).unwrap_or_else(|e| panic!("{e}"));
        let bytes = craft_image_codecs::encode(&img, CraftFormat::OpenExr, &CraftEncodeOptions::default()).unwrap_or_else(|e| panic!("{e}"));
        let dec = crate::decode(&bytes, DecodeOptions::default()).unwrap_or_else(|e| panic!("{e}"));
        assert!(dec.has_alpha);
        assert!((dec.image.data[0][0] - 1.0).abs() < 1e-3);
        let a = dec.alpha.as_ref().unwrap_or_else(|| panic!("missing alpha"));
        assert!((a.data[0] - 0.5).abs() < 1e-3);
    }
}
