//! KMS plane color pipelines (`drm_colorop`).
//!
//! A client that sets [`DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE`] sees a `COLOR_PIPELINE` enum on
//! planes that can transform colors before blending. Each enum value is the id of the first
//! colorop of one pipeline; colorops are KMS objects of a single type (1D curve, 1D LUT, 3x4
//! matrix, multiplier, 3D LUT) linked through their `NEXT` property, and each either applies its
//! operation or, when it has a `BYPASS` property, can be skipped.
//!
//! This module discovers those chains and maps a [`PlaneColorTransform`], a fixed sequence of
//! "pre-matrix, decoding curve, matrix" that covers YCbCr conversion, range expansion, transfer
//! function decoding, gamut conversion and luminance scaling, onto the shortest pipeline of a
//! plane that can express it. Every colorop of the chosen pipeline is programmed on each commit
//! (unused ones bypassed), so no state leaks from a previous configuration.
//!
//! Setting the client cap makes the kernel reject `COLOR_ENCODING` / `COLOR_RANGE`, so YCbCr
//! framebuffers are converted through the pipeline's first matrix instead.

use std::{
    collections::HashMap,
    num::NonZeroU32,
    os::fd::AsFd as _,
    sync::{Arc, Mutex, Weak},
};

use drm::control::{Device as ControlDevice, RawResourceHandle, ResourceHandle, plane, property};
use tracing::{debug, trace, warn};

use super::DrmDeviceFd;
use crate::backend::allocator::dmabuf::{YuvColorSpace, YuvConversionHints, YuvRange};
pub use crate::backend::renderer::element::scanout_color::{IDENTITY_MATRIX, PlaneColorTransform, PlaneEotf};

fn eotf_curve(eotf: PlaneEotf) -> Option<ColorOpCurve> {
    match eotf {
        PlaneEotf::Srgb => Some(ColorOpCurve::SrgbEotf),
        PlaneEotf::Power(p) if (p - 2.2).abs() < 1e-4 => Some(ColorOpCurve::Gamma22),
        PlaneEotf::Pq125 => Some(ColorOpCurve::Pq125Eotf),
        _ => None,
    }
}

/// `DRM_MODE_OBJECT_COLOROP`
pub const DRM_MODE_OBJECT_COLOROP: u32 = 0xfafa_fafa;
/// `DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE`
pub const DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE: u64 = 7;

/// Most entries a 1D LUT is sampled with, whatever size the driver asks for.
const MAX_LUT1D_SIZE: u32 = 4096;
/// Bound of the plane color cache before it is cleared.
const MAX_CACHED_PLANE_COLORS: usize = 64;

/// Handle of a KMS colorop object
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColorOpHandle(RawResourceHandle);

impl From<RawResourceHandle> for ColorOpHandle {
    fn from(raw: RawResourceHandle) -> Self {
        Self(raw)
    }
}

impl From<ColorOpHandle> for RawResourceHandle {
    fn from(handle: ColorOpHandle) -> Self {
        handle.0
    }
}

impl From<ColorOpHandle> for u32 {
    fn from(handle: ColorOpHandle) -> Self {
        handle.0.get()
    }
}

impl ResourceHandle for ColorOpHandle {
    const FFI_TYPE: u32 = DRM_MODE_OBJECT_COLOROP;
}

/// Named 1D curve a `1D Curve` colorop may apply (`CURVE_1D_TYPE`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorOpCurve {
    /// "sRGB EOTF"
    SrgbEotf,
    /// "sRGB Inverse EOTF"
    SrgbInvEotf,
    /// "PQ 125 EOTF": ST 2084 decoded so that 10 000 cd/m² is 125.0
    Pq125Eotf,
    /// "PQ 125 Inverse EOTF"
    Pq125InvEotf,
    /// "BT.2020 Inverse OETF"
    Bt2020InvOetf,
    /// "BT.2020 OETF"
    Bt2020Oetf,
    /// "Gamma 2.2"
    Gamma22,
    /// "Gamma 2.2 Inverse"
    Gamma22Inv,
}

impl ColorOpCurve {
    fn from_name(name: &[u8]) -> Option<Self> {
        Some(match name {
            b"sRGB EOTF" => Self::SrgbEotf,
            b"sRGB Inverse EOTF" => Self::SrgbInvEotf,
            b"PQ 125 EOTF" => Self::Pq125Eotf,
            b"PQ 125 Inverse EOTF" => Self::Pq125InvEotf,
            b"BT.2020 Inverse OETF" => Self::Bt2020InvOetf,
            b"BT.2020 OETF" => Self::Bt2020Oetf,
            b"Gamma 2.2" => Self::Gamma22,
            b"Gamma 2.2 Inverse" | b"Gamma 2.2 Inverse EOTF" => Self::Gamma22Inv,
            _ => return None,
        })
    }
}

/// Operation a colorop performs (`TYPE`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorOpKind {
    /// "1D Curve": one of the named curves in `CURVE_1D_TYPE`
    Curve1d,
    /// "1D LUT" of `size` uniformly spaced entries
    Lut1d {
        /// Number of entries the driver expects (`SIZE`)
        size: u32,
    },
    /// "3x4 Matrix"
    Ctm3x4,
    /// "Multiplier"
    Multiplier,
    /// "3D LUT" of `size`³ entries
    Lut3d {
        /// Entries per dimension (`SIZE`)
        size: u32,
    },
    /// A type this implementation does not know
    Unknown,
}

/// One colorop of a pipeline
#[derive(Debug, Clone)]
pub struct ColorOp {
    /// The colorop object
    pub handle: ColorOpHandle,
    /// What it does
    pub kind: ColorOpKind,
    bypass: Option<property::Handle>,
    curve: Option<(property::Handle, Vec<(ColorOpCurve, u64)>)>,
    data: Option<property::Handle>,
    multiplier: Option<property::Handle>,
}

impl ColorOp {
    /// Whether the colorop can be skipped (has a `BYPASS` property)
    pub fn can_bypass(&self) -> bool {
        self.bypass.is_some()
    }

    fn curve_value(&self, curve: ColorOpCurve) -> Option<u64> {
        let (_, values) = self.curve.as_ref()?;
        values.iter().find(|(c, _)| *c == curve).map(|(_, v)| *v)
    }
}

/// A plane color pipeline, as offered by the plane's `COLOR_PIPELINE` property
#[derive(Debug, Clone)]
pub struct ColorPipeline {
    /// Value selecting this pipeline in `COLOR_PIPELINE` (the id of its first colorop)
    pub id: u64,
    /// Driver-provided name
    pub name: String,
    /// The colorops, in processing order
    pub ops: Vec<ColorOp>,
}

/// Raw value used for "no pipeline" in `COLOR_PIPELINE`
pub(crate) const COLOR_PIPELINE_BYPASS: u64 = 0;

fn enum_name(info: &property::Info, value: u64) -> Option<Vec<u8>> {
    let property::ValueType::Enum(values) = info.value_type() else {
        return None;
    };
    let (_, values) = values.values();
    values
        .iter()
        .find(|v| v.value() == value)
        .map(|v| v.name().to_bytes().to_vec())
}

/// Reads the pipelines a plane offers through its `COLOR_PIPELINE` property.
pub(crate) fn discover_plane_pipelines<D: ControlDevice>(
    fd: &D,
    plane: plane::Handle,
    pipeline_prop: property::Handle,
) -> Vec<ColorPipeline> {
    let Ok(info) = fd.get_property(pipeline_prop) else {
        return Vec::new();
    };
    let property::ValueType::Enum(values) = info.value_type() else {
        return Vec::new();
    };
    let (_, values) = values.values();

    let mut pipelines = Vec::new();
    for value in values {
        let id = value.value();
        if id == COLOR_PIPELINE_BYPASS {
            continue;
        }
        let name = value.name().to_string_lossy().into_owned();
        match walk_chain(fd, id) {
            Some(ops) => pipelines.push(ColorPipeline { id, name, ops }),
            None => debug!(?plane, %name, "skipping unreadable color pipeline"),
        }
    }
    pipelines
}

fn walk_chain<D: ControlDevice>(fd: &D, first: u64) -> Option<Vec<ColorOp>> {
    let mut ops = Vec::new();
    let mut next = first;
    while next != 0 {
        // Guard against malformed (cyclic) chains.
        if ops.len() >= 32 {
            return None;
        }
        let handle = ColorOpHandle(NonZeroU32::new(u32::try_from(next).ok()?)?);
        let props = fd.get_properties(handle).ok()?;
        let (ids, vals) = props.as_props_and_values();

        let mut kind_name = None;
        let mut size = 0u32;
        let mut op = ColorOp {
            handle,
            kind: ColorOpKind::Unknown,
            bypass: None,
            curve: None,
            data: None,
            multiplier: None,
        };
        next = 0;
        for (&id, &val) in ids.iter().zip(vals.iter()) {
            let Ok(info) = fd.get_property(id) else {
                continue;
            };
            match info.name().to_bytes() {
                b"TYPE" => kind_name = enum_name(&info, val),
                b"NEXT" => next = val,
                b"BYPASS" => op.bypass = Some(id),
                b"SIZE" => size = u32::try_from(val).unwrap_or(0),
                b"DATA" => op.data = Some(id),
                b"MULTIPLIER" => op.multiplier = Some(id),
                b"CURVE_1D_TYPE" => {
                    let curves = match info.value_type() {
                        property::ValueType::Enum(values) => {
                            let (_, values) = values.values();
                            values
                                .iter()
                                .filter_map(|v| {
                                    ColorOpCurve::from_name(v.name().to_bytes()).map(|c| (c, v.value()))
                                })
                                .collect()
                        }
                        _ => Vec::new(),
                    };
                    op.curve = Some((id, curves));
                }
                _ => {}
            }
        }
        op.kind = match kind_name.as_deref() {
            Some(b"1D Curve") => ColorOpKind::Curve1d,
            Some(b"1D LUT") => ColorOpKind::Lut1d { size },
            Some(b"3x4 Matrix") => ColorOpKind::Ctm3x4,
            Some(b"Multiplier") => ColorOpKind::Multiplier,
            Some(b"3D LUT") => ColorOpKind::Lut3d { size },
            _ => ColorOpKind::Unknown,
        };
        ops.push(op);
    }
    Some(ops)
}

/// The YCbCr → RGB matrix for a framebuffer with `hints`, taking `(Cr, Y, Cb)`.
///
/// Values are normalized the way NVIDIA's display engine feeds its format conversion stage
/// (8-bit code / 256), so the result matches the matrices nvkms programs for
/// `COLOR_ENCODING` / `COLOR_RANGE`. Unset hints mean BT.601 limited range, like EGL import.
pub fn yuv_to_rgb_matrix(hints: YuvConversionHints) -> [f64; 12] {
    let (kr, kb) = match hints.color_space.unwrap_or(YuvColorSpace::Bt601) {
        YuvColorSpace::Bt601 => (0.299, 0.114),
        YuvColorSpace::Bt709 => (0.2126, 0.0722),
        YuvColorSpace::Bt2020 => (0.2627, 0.0593),
    };
    let kg = 1.0 - kr - kb;
    let (y_scale, y_offset, c_scale) = match hints.range.unwrap_or(YuvRange::Limited) {
        YuvRange::Limited => (256.0 / 219.0, 16.0 / 256.0, 256.0 / 224.0),
        YuvRange::Full => (256.0 / 255.0, 0.0, 256.0 / 255.0),
    };
    let c_offset = 0.5;

    let cr_r = 2.0 * (1.0 - kr) * c_scale;
    let cb_b = 2.0 * (1.0 - kb) * c_scale;
    let cr_g = -2.0 * kr * (1.0 - kr) / kg * c_scale;
    let cb_g = -2.0 * kb * (1.0 - kb) / kg * c_scale;
    let y_base = -y_scale * y_offset;

    [
        cr_r,
        y_scale,
        0.0,
        y_base - cr_r * c_offset,
        cr_g,
        y_scale,
        cb_g,
        y_base - (cr_g + cb_g) * c_offset,
        0.0,
        y_scale,
        cb_b,
        y_base - cb_b * c_offset,
    ]
}

/// Converts to the S31.32 sign-magnitude fixed point KMS color properties use.
pub fn to_s31_32(v: f64) -> u64 {
    let mag = (v.abs() * 4_294_967_296.0).round();
    let mag = if mag.is_finite() {
        mag.min(((1u64 << 63) - 1) as f64) as u64
    } else {
        (1u64 << 63) - 1
    };
    if v < 0.0 && mag != 0 { mag | (1 << 63) } else { mag }
}

fn scale_matrix(m: [f64; 12], s: f64) -> [f64; 12] {
    // Scale the input: columns 0..3 only, offsets are output-side.
    let mut out = m;
    for row in 0..3 {
        for col in 0..3 {
            out[row * 4 + col] *= s;
        }
    }
    out
}

fn uniform_scale(m: &[f64; 12]) -> Option<f64> {
    let s = m[0];
    let expect = [s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0];
    m.iter()
        .zip(expect.iter())
        .all(|(a, b)| (a - b).abs() < 1e-9)
        .then_some(s)
}

#[derive(Debug, Clone, PartialEq)]
enum OpSetting {
    Bypass,
    Curve(u64),
    /// Normalized samples (same for all channels)
    Lut1d(Vec<f64>),
    Ctm([f64; 12]),
    Multiplier(f64),
}

fn is_decode_op(op: &ColorOp) -> bool {
    matches!(op.kind, ColorOpKind::Curve1d | ColorOpKind::Lut1d { .. })
}

/// Maps `t` onto `pipeline`, returning one setting per colorop.
fn plan_pipeline(pipeline: &ColorPipeline, t: &PlaneColorTransform) -> Option<Vec<OpSetting>> {
    let ops = &pipeline.ops;
    let mut settings = vec![OpSetting::Bypass; ops.len()];
    let mut pos = 0usize;

    // The pre-matrix works on encoded values, so it needs a matrix ahead of the stage that
    // decodes. (That keeps YCbCr conversion out of matrices that run after a degamma stage.)
    if let Some(pre) = t.pre_matrix {
        let idx = (pos..ops.len()).find(|&i| {
            ops[i].kind == ColorOpKind::Ctm3x4
                && ops[i].data.is_some()
                && ops[i + 1..].iter().any(is_decode_op)
        })?;
        settings[idx] = OpSetting::Ctm(pre);
        pos = idx + 1;
    }

    let mut post_scale = 1.0;
    if let Some(eotf) = t.eotf {
        let idx = (pos..ops.len()).find(|&i| match ops[i].kind {
            ColorOpKind::Curve1d => eotf_curve(eotf).and_then(|c| ops[i].curve_value(c)).is_some(),
            ColorOpKind::Lut1d { size } => size >= 2 && ops[i].data.is_some(),
            _ => false,
        })?;
        settings[idx] = match ops[idx].kind {
            ColorOpKind::Curve1d => OpSetting::Curve(ops[idx].curve_value(eotf_curve(eotf)?)?),
            ColorOpKind::Lut1d { size } => {
                let n = size.min(MAX_LUT1D_SIZE) as usize;
                if n != size as usize {
                    // The blob must have exactly SIZE entries.
                    return None;
                }
                let mut scale = 1.0;
                let samples = (0..n)
                    .map(|i| {
                        let (v, s) = eotf.eval_normalized(i as f64 / (n - 1) as f64);
                        scale = s;
                        v
                    })
                    .collect();
                post_scale = scale;
                OpSetting::Lut1d(samples)
            }
            _ => unreachable!(),
        };
        pos = idx + 1;
    }

    let matrix = match (t.matrix, post_scale) {
        (Some(m), s) => Some(scale_matrix(m, s)),
        (None, s) if s != 1.0 => Some(scale_matrix(IDENTITY_MATRIX, s)),
        (None, _) => None,
    };
    if let Some(m) = matrix {
        if let Some(idx) =
            (pos..ops.len()).find(|&i| ops[i].kind == ColorOpKind::Ctm3x4 && ops[i].data.is_some())
        {
            settings[idx] = OpSetting::Ctm(m);
        } else {
            let s = uniform_scale(&m)?;
            let idx = (pos..ops.len())
                .find(|&i| ops[i].kind == ColorOpKind::Multiplier && ops[i].multiplier.is_some())?;
            settings[idx] = OpSetting::Multiplier(s);
        }
    }

    // Whatever the transform does not use must be skippable.
    ops.iter()
        .zip(settings.iter())
        .all(|(op, s)| *s != OpSetting::Bypass || op.can_bypass())
        .then_some(settings)
}

/// Whether `pipeline` executes all of its colorops on a framebuffer of the given sample kind.
///
/// On NVIDIA display engines, hardware ILUT (`DEGAMMA_TF` / `DEGAMMA_LUT`) and input format CTM
/// are silently bypassed for FP16 surfaces (`AB4H`/`XB4H`), even though `nvidia-drm` accepts the
/// integer pipelines (`"NVIDIA Full"` / `"NVIDIA Lite"`) in `atomic_check`. Only the FP pipelines
/// (`"NVIDIA FP Full"` / `"NVIDIA FP Lite"`) match what the hardware actually runs on FP16.
fn pipeline_supports_format(pipeline: &ColorPipeline, is_float: bool) -> bool {
    !(is_float && pipeline.name.starts_with("NVIDIA ") && !pipeline.name.starts_with("NVIDIA FP"))
}

/// Picks the shortest pipeline expressing `t` for the framebuffer's sample kind.
fn choose_pipeline<'a>(
    pipelines: &'a [ColorPipeline],
    t: &PlaneColorTransform,
    is_float: bool,
) -> Option<(&'a ColorPipeline, Vec<OpSetting>)> {
    pipelines
        .iter()
        .filter(|p| pipeline_supports_format(p, is_float))
        .filter_map(|p| plan_pipeline(p, t).map(|s| (p, s)))
        .min_by_key(|(p, _)| p.ops.len())
}

/// A property blob owned by smithay, destroyed when the last user drops it
#[derive(Debug)]
pub(crate) struct ColorBlob {
    id: u64,
    fd: DrmDeviceFd,
}

impl ColorBlob {
    pub(crate) fn create(fd: &DrmDeviceFd, mut data: Vec<u8>) -> std::io::Result<Self> {
        let blob = drm_ffi::mode::create_property_blob(fd.as_fd(), &mut data)?;
        Ok(Self {
            id: u64::from(blob.blob_id),
            fd: fd.clone(),
        })
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for ColorBlob {
    fn drop(&mut self) {
        if let Err(err) = self.fd.destroy_property_blob(self.id) {
            trace!("failed to destroy color property blob {}: {}", self.id, err);
        }
    }
}

/// Colorop programming of one plane, ready to be added to atomic requests
#[derive(Debug)]
pub struct PlaneColor {
    pub(crate) pipeline: u64,
    pub(crate) pipeline_name: String,
    pub(crate) props: Vec<(ColorOpHandle, property::Handle, u64)>,
    _blobs: Vec<Arc<ColorBlob>>,
}

impl PlaneColor {
    /// Name of the selected pipeline
    pub fn pipeline_name(&self) -> &str {
        &self.pipeline_name
    }
}

fn ctm_bytes(m: &[f64; 12]) -> Vec<u8> {
    m.iter().flat_map(|v| to_s31_32(*v).to_ne_bytes()).collect()
}

fn lut1d_bytes(samples: &[f64]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|v| {
            let x = (v.clamp(0.0, 1.0) * f64::from(u32::MAX)).round() as u32;
            [x, x, x, 0]
        })
        .flat_map(u32::to_ne_bytes)
        .collect()
}

/// Per-surface cache of resolved plane colors and their blobs
#[derive(Debug, Default)]
pub(crate) struct PlaneColorCache {
    entries: HashMap<(plane::Handle, bool, Vec<u64>), Option<Arc<PlaneColor>>>,
    blobs: HashMap<Vec<u8>, Weak<ColorBlob>>,
}

impl PlaneColorCache {
    fn blob(&mut self, fd: &DrmDeviceFd, data: Vec<u8>) -> std::io::Result<Arc<ColorBlob>> {
        if let Some(blob) = self.blobs.get(&data).and_then(Weak::upgrade) {
            return Ok(blob);
        }
        self.blobs.retain(|_, b| b.strong_count() > 0);
        let blob = Arc::new(ColorBlob::create(fd, data.clone())?);
        self.blobs.insert(data, Arc::downgrade(&blob));
        Ok(blob)
    }

    /// Resolves `t` for `plane`, `None` meaning no pipeline of the plane can express it.
    pub(crate) fn resolve(
        &mut self,
        fd: &DrmDeviceFd,
        plane: plane::Handle,
        pipelines: &[ColorPipeline],
        t: &PlaneColorTransform,
        is_float: bool,
    ) -> Option<Arc<PlaneColor>> {
        let key = (plane, is_float, t.key());
        if let Some(entry) = self.entries.get(&key) {
            return entry.clone();
        }
        if self.entries.len() >= MAX_CACHED_PLANE_COLORS {
            // Entries still referenced by queued frames keep their blobs alive.
            self.entries.clear();
        }

        let resolved = self.build(fd, plane, pipelines, t, is_float);
        self.entries.insert(key, resolved.clone());
        resolved
    }

    fn build(
        &mut self,
        fd: &DrmDeviceFd,
        plane: plane::Handle,
        pipelines: &[ColorPipeline],
        t: &PlaneColorTransform,
        is_float: bool,
    ) -> Option<Arc<PlaneColor>> {
        let Some((pipeline, settings)) = choose_pipeline(pipelines, t, is_float) else {
            debug!(
                ?plane,
                ?t,
                is_float,
                "no color pipeline can express the plane color transform"
            );
            return None;
        };

        let mut props = Vec::new();
        let mut blobs = Vec::new();
        for (op, setting) in pipeline.ops.iter().zip(settings) {
            let enable = |props: &mut Vec<_>| {
                if let Some(bypass) = op.bypass {
                    props.push((op.handle, bypass, 0));
                }
            };
            match setting {
                OpSetting::Bypass => {
                    props.push((
                        op.handle,
                        op.bypass.expect("planned bypass of a mandatory colorop"),
                        1,
                    ));
                }
                OpSetting::Curve(value) => {
                    enable(&mut props);
                    props.push((op.handle, op.curve.as_ref()?.0, value));
                }
                OpSetting::Multiplier(s) => {
                    enable(&mut props);
                    props.push((op.handle, op.multiplier?, to_s31_32(s)));
                }
                OpSetting::Ctm(m) => {
                    let blob = match self.blob(fd, ctm_bytes(&m)) {
                        Ok(blob) => blob,
                        Err(err) => {
                            warn!("failed to create color matrix blob: {}", err);
                            return None;
                        }
                    };
                    enable(&mut props);
                    props.push((op.handle, op.data?, blob.id()));
                    blobs.push(blob);
                }
                OpSetting::Lut1d(samples) => {
                    let blob = match self.blob(fd, lut1d_bytes(&samples)) {
                        Ok(blob) => blob,
                        Err(err) => {
                            warn!("failed to create 1D LUT blob: {}", err);
                            return None;
                        }
                    };
                    enable(&mut props);
                    props.push((op.handle, op.data?, blob.id()));
                    blobs.push(blob);
                }
            }
        }

        trace!(?plane, pipeline = %pipeline.name, "resolved plane color transform");
        Some(Arc::new(PlaneColor {
            pipeline: pipeline.id,
            pipeline_name: pipeline.name.clone(),
            props,
            _blobs: blobs,
        }))
    }
}

/// Thread-safe [`PlaneColorCache`]
pub(crate) type SharedPlaneColorCache = Mutex<PlaneColorCache>;

#[cfg(test)]
mod tests {
    use super::*;

    fn handle(id: u32) -> ColorOpHandle {
        ColorOpHandle(NonZeroU32::new(id).unwrap())
    }

    fn prop(id: u32) -> property::Handle {
        property::Handle::from(NonZeroU32::new(id).unwrap())
    }

    fn op(id: u32, kind: ColorOpKind, bypass: bool) -> ColorOp {
        ColorOp {
            handle: handle(id),
            kind,
            bypass: bypass.then(|| prop(1000 + id)),
            curve: (kind == ColorOpKind::Curve1d).then(|| {
                (
                    prop(2000 + id),
                    vec![(ColorOpCurve::Pq125Eotf, 2), (ColorOpCurve::Pq125InvEotf, 3)],
                )
            }),
            data: matches!(kind, ColorOpKind::Ctm3x4 | ColorOpKind::Lut1d { .. }).then(|| prop(3000 + id)),
            multiplier: (kind == ColorOpKind::Multiplier).then(|| prop(4000 + id)),
        }
    }

    /// The pipelines nvidia-drm 620 offers on a primary plane.
    fn nvidia_primary() -> Vec<ColorPipeline> {
        use ColorOpKind::*;
        let lut = Lut1d { size: 1024 };
        let full = vec![
            op(69, Ctm3x4, true),
            op(74, Curve1d, true),
            op(79, lut, true),
            op(86, Multiplier, true),
            op(91, Ctm3x4, true),
            op(96, Curve1d, false),
            op(100, Ctm3x4, true),
            op(105, lut, true),
            op(112, Ctm3x4, true),
            op(117, Curve1d, false),
            op(121, Ctm3x4, true),
        ];
        let lite = vec![
            op(126, Ctm3x4, true),
            op(131, Curve1d, true),
            op(136, lut, true),
            op(143, Multiplier, true),
            op(148, Ctm3x4, true),
        ];
        let fp_full = vec![
            op(153, Ctm3x4, true),
            op(158, Curve1d, false),
            op(162, Ctm3x4, true),
            op(167, lut, true),
            op(174, Ctm3x4, true),
            op(179, Curve1d, false),
            op(183, Ctm3x4, true),
        ];
        let fp_lite = vec![op(188, Ctm3x4, true)];
        vec![
            ColorPipeline {
                id: 69,
                name: "NVIDIA Full".into(),
                ops: full,
            },
            ColorPipeline {
                id: 126,
                name: "NVIDIA Lite".into(),
                ops: lite,
            },
            ColorPipeline {
                id: 153,
                name: "NVIDIA FP Full".into(),
                ops: fp_full,
            },
            ColorPipeline {
                id: 188,
                name: "NVIDIA FP Lite".into(),
                ops: fp_lite,
            },
        ]
    }

    #[test]
    fn sdr_decode_uses_lite_lut_and_blend_matrix() {
        let pipelines = nvidia_primary();
        let t = PlaneColorTransform {
            pre_matrix: None,
            eotf: Some(PlaneEotf::Power(2.4)),
            matrix: Some(IDENTITY_MATRIX),
        };
        let (p, s) = choose_pipeline(&pipelines, &t, false).unwrap();
        assert_eq!(p.name, "NVIDIA Lite");
        assert_eq!(s[0], OpSetting::Bypass);
        assert_eq!(s[1], OpSetting::Bypass);
        assert!(matches!(&s[2], OpSetting::Lut1d(v) if v.len() == 1024));
        assert_eq!(s[3], OpSetting::Bypass);
        assert_eq!(s[4], OpSetting::Ctm(IDENTITY_MATRIX));
    }

    #[test]
    fn pq_uses_named_curve() {
        let pipelines = nvidia_primary();
        let m = scale_matrix(IDENTITY_MATRIX, 0.4);
        let t = PlaneColorTransform {
            pre_matrix: None,
            eotf: Some(PlaneEotf::Pq125),
            matrix: Some(m),
        };
        let (p, s) = choose_pipeline(&pipelines, &t, false).unwrap();
        assert_eq!(p.name, "NVIDIA Lite");
        assert_eq!(s[1], OpSetting::Curve(2));
        assert_eq!(s[4], OpSetting::Ctm(m));
    }

    #[test]
    fn fp16_rejects_nvidia_integer_pipelines_for_nonlinear_transforms() {
        let pipelines = nvidia_primary();
        let pq = PlaneColorTransform {
            pre_matrix: None,
            eotf: Some(PlaneEotf::Pq125),
            matrix: Some(scale_matrix(IDENTITY_MATRIX, 80.0 / 60.0)),
        };
        // Integer PQ (e.g. AB30) uses NVIDIA Lite; FP16 PQ (e.g. mpv AB4H) must fall back to GPU
        // compositing because nvidia-modeset silently disables ILUT on FP16 surfaces.
        assert_eq!(choose_pipeline(&pipelines, &pq, false).unwrap().0.name, "NVIDIA Lite");
        assert!(choose_pipeline(&pipelines, &pq, true).is_none());

        let sdr = PlaneColorTransform {
            pre_matrix: None,
            eotf: Some(PlaneEotf::Power(2.2)),
            matrix: Some(IDENTITY_MATRIX),
        };
        assert!(choose_pipeline(&pipelines, &sdr, true).is_none());

        // Linear FP16 (scRGB) only needs BLEND_CTM and still scans out via NVIDIA FP Lite.
        let scrgb = PlaneColorTransform {
            pre_matrix: None,
            eotf: None,
            matrix: Some(scale_matrix(IDENTITY_MATRIX, 80.0 / 60.0)),
        };
        let (p, s) = choose_pipeline(&pipelines, &scrgb, true).unwrap();
        assert_eq!(p.name, "NVIDIA FP Lite");
        assert_eq!(s, vec![OpSetting::Ctm(scale_matrix(IDENTITY_MATRIX, 80.0 / 60.0))]);
    }

    #[test]
    fn pq_lut_fallback_restores_scale() {
        let mut pipelines = nvidia_primary();
        // Without a PQ curve the LUT carries PQ normalized to 10 000 cd/m².
        for p in &mut pipelines {
            for op in &mut p.ops {
                if let Some((_, curves)) = op.curve.as_mut() {
                    curves.clear();
                }
            }
        }
        let t = PlaneColorTransform {
            pre_matrix: None,
            eotf: Some(PlaneEotf::Pq125),
            matrix: None,
        };
        let (_, s) = choose_pipeline(&pipelines, &t, false).unwrap();
        let OpSetting::Lut1d(lut) = &s[2] else { panic!() };
        assert!((lut[1023] - 1.0).abs() < 1e-9);
        assert_eq!(s[4], OpSetting::Ctm(scale_matrix(IDENTITY_MATRIX, 125.0)));
    }

    #[test]
    fn linear_matrix_prefers_fp_lite() {
        let pipelines = nvidia_primary();
        let t = PlaneColorTransform {
            pre_matrix: None,
            eotf: None,
            matrix: Some(scale_matrix(IDENTITY_MATRIX, 0.5)),
        };
        let (p, _) = choose_pipeline(&pipelines, &t, true).unwrap();
        assert_eq!(p.name, "NVIDIA FP Lite");
    }

    #[test]
    fn yuv_needs_matrix_ahead_of_decode() {
        let pipelines = nvidia_primary();
        let yuv = yuv_to_rgb_matrix(YuvConversionHints {
            color_space: Some(YuvColorSpace::Bt709),
            range: Some(YuvRange::Limited),
            ..Default::default()
        });
        let t = PlaneColorTransform {
            pre_matrix: Some(yuv),
            eotf: None,
            matrix: None,
        };
        // FP Lite's only matrix runs after blending setup, never for YCbCr.
        let (p, s) = choose_pipeline(&pipelines, &t, false).unwrap();
        assert_eq!(p.name, "NVIDIA Lite");
        assert_eq!(s[0], OpSetting::Ctm(yuv));
    }

    #[test]
    fn mandatory_ops_reject_pipeline() {
        let pipelines = nvidia_primary();
        assert!(plan_pipeline(&pipelines[0], &PlaneColorTransform::default()).is_none());
        assert!(plan_pipeline(&pipelines[1], &PlaneColorTransform::default()).is_some());
    }

    #[test]
    fn multiplier_fallback_for_pure_scale() {
        use ColorOpKind::*;
        let pipelines = vec![ColorPipeline {
            id: 1,
            name: "curve+mult".into(),
            ops: vec![op(1, Curve1d, true), op(2, Multiplier, true)],
        }];
        let t = PlaneColorTransform {
            pre_matrix: None,
            eotf: Some(PlaneEotf::Pq125),
            matrix: Some(scale_matrix(IDENTITY_MATRIX, 0.25)),
        };
        let (_, s) = choose_pipeline(&pipelines, &t, false).unwrap();
        assert_eq!(s[1], OpSetting::Multiplier(0.25));

        // A gamut matrix cannot become a multiplier.
        let mut m = IDENTITY_MATRIX;
        m[1] = 0.1;
        let t = PlaneColorTransform { matrix: Some(m), ..t };
        assert!(choose_pipeline(&pipelines, &t, false).is_none());
    }

    #[test]
    fn yuv_matrix_matches_nvkms() {
        // nvkms FMT_COEFF_TYPE_REC709_YUV_8BPC_LTD_TO_RGB_16BPC_FULL, S15.16 with 21-bit
        // two's complement.
        let nv = |v: i64| (if v >= 0x10_0000 { v - 0x20_0000 } else { v }) as f64 / 65536.0;
        let expect = [
            nv(0x1CCB7),
            nv(0x12B3C),
            0.0,
            nv(0x1F06F1),
            nv(0x1F770C),
            nv(0x12B3C),
            nv(0x1FC933),
            nv(0x4D2D),
            0.0,
            nv(0x12B3C),
            nv(0x21EDD),
            nv(0x1EDDDE),
        ];
        let m = yuv_to_rgb_matrix(YuvConversionHints {
            color_space: Some(YuvColorSpace::Bt709),
            range: Some(YuvRange::Limited),
            ..Default::default()
        });
        for (a, b) in m.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 2e-3, "{m:?} vs {expect:?}");
        }
    }

    /// Reads the pipelines of the first DRM device and resolves typical transforms on them.
    ///
    /// Needs a GPU exposing color pipelines; run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn resolve_on_real_hardware() {
        use crate::backend::drm::DrmDeviceFd;
        use crate::utils::DeviceFd;
        use drm::{ClientCapability, Device as _};
        use std::os::fd::OwnedFd;

        let path = std::env::var("COLOROP_TEST_CARD").unwrap_or_else(|_| "/dev/dri/card0".into());
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let fd = DrmDeviceFd::new(DeviceFd::from(OwnedFd::from(file)));
        fd.set_client_capability(ClientCapability::UniversalPlanes, true)
            .unwrap();
        fd.set_client_capability(ClientCapability::Atomic, true).unwrap();
        drm_ffi::set_capability(fd.as_fd(), DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE, true).unwrap();

        let transforms = [
            (
                "SDR gamma 2.2 -> BT.2020 scene",
                PlaneColorTransform {
                    pre_matrix: None,
                    eotf: Some(PlaneEotf::Power(2.2)),
                    matrix: Some(IDENTITY_MATRIX),
                },
            ),
            (
                "PQ -> scene",
                PlaneColorTransform {
                    pre_matrix: None,
                    eotf: Some(PlaneEotf::Pq125),
                    matrix: Some(scale_matrix(IDENTITY_MATRIX, 80.0 / 203.0)),
                },
            ),
            (
                "scRGB -> scene",
                PlaneColorTransform {
                    pre_matrix: None,
                    eotf: None,
                    matrix: Some(scale_matrix(IDENTITY_MATRIX, 80.0 / 203.0)),
                },
            ),
            (
                "YCbCr BT.709 video",
                PlaneColorTransform {
                    pre_matrix: Some(yuv_to_rgb_matrix(YuvConversionHints {
                        color_space: Some(YuvColorSpace::Bt709),
                        range: Some(YuvRange::Limited),
                        ..Default::default()
                    })),
                    eotf: Some(PlaneEotf::Power(2.2)),
                    matrix: Some(IDENTITY_MATRIX),
                },
            ),
        ];

        let mut cache = PlaneColorCache::default();
        let mut resolved_any = false;
        for plane in fd.plane_handles().unwrap() {
            let props = fd.get_properties(plane).unwrap();
            let (ids, _) = props.as_props_and_values();
            let Some(prop) = ids.iter().copied().find(|id| {
                fd.get_property(*id)
                    .is_ok_and(|info| info.name().to_bytes() == b"COLOR_PIPELINE")
            }) else {
                continue;
            };
            let pipelines = discover_plane_pipelines(&fd, plane, prop);
            println!("plane {plane:?}:");
            for p in &pipelines {
                println!(
                    "  {} ({}): {:?}",
                    p.name,
                    p.id,
                    p.ops
                        .iter()
                        .map(|op| (op.kind, op.can_bypass()))
                        .collect::<Vec<_>>()
                );
            }
            for (name, t, is_float) in [
                (&transforms[0].0, &transforms[0].1, false),
                (&transforms[1].0, &transforms[1].1, false),
                (&transforms[2].0, &transforms[2].1, true),
                (&transforms[3].0, &transforms[3].1, false),
            ] {
                match cache.resolve(&fd, plane, &pipelines, t, is_float) {
                    Some(color) => {
                        resolved_any = true;
                        println!(
                            "  {name}: {} with {} colorop properties",
                            color.pipeline_name(),
                            color.props.len()
                        );
                    }
                    None => println!("  {name}: no pipeline"),
                }
            }
        }
        assert!(resolved_any, "no plane could resolve any transform");
    }

    #[test]
    fn s31_32_is_sign_magnitude() {
        assert_eq!(to_s31_32(1.0), 1 << 32);
        assert_eq!(to_s31_32(-1.0), (1 << 63) | (1 << 32));
        assert_eq!(to_s31_32(0.5), 1 << 31);
        assert_eq!(to_s31_32(-0.0), 0);
    }

    #[test]
    fn eotf_endpoints() {
        for eotf in [
            PlaneEotf::Srgb,
            PlaneEotf::Power(2.2),
            PlaneEotf::Bt1886 { black: 0.0001 },
            PlaneEotf::Pq125,
        ] {
            let (lo, _) = eotf.eval_normalized(0.0);
            let (hi, _) = eotf.eval_normalized(1.0);
            assert!(lo < 1e-3, "{eotf:?}");
            assert!((hi - 1.0).abs() < 1e-6, "{eotf:?}");
        }
        // PQ code 0.508 is ~100 cd/m².
        let (v, s) = PlaneEotf::Pq125.eval_normalized(0.508);
        assert!((v * 10000.0 - 100.0).abs() < 1.5, "{}", v * 10000.0);
        assert_eq!(s, 125.0);
    }
}
