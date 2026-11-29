//! Color transforms KMS planes may apply to scanned-out buffers.
//!
//! A [`PlaneColorTransform`] describes how a plane has to process an element's buffer so the
//! result matches what composition would produce. Elements report it through
//! [`Element::scanout_color_transform`](super::Element::scanout_color_transform); the DRM
//! compositor maps it onto a plane color pipeline (see `backend::drm::colorop`) and composites the
//! element when no plane can express it.

/// Decoding function of a [`PlaneColorTransform`]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaneEotf {
    /// IEC 61966-2-1 two-piece sRGB EOTF, `[0, 1] → [0, 1]`
    Srgb,
    /// Pure power function `x^p`, `[0, 1] → [0, 1]`
    Power(f32),
    /// ITU-R BT.1886 for a display whose black is `black` times its white, `[0, 1] → [black, 1]`
    Bt1886 {
        /// Black luminance relative to white (`L_B / L_W`)
        black: f32,
    },
    /// SMPTE ST 2084 PQ, decoded so that `1.0` is 80 cd/m² (10 000 cd/m² is `125.0`), like the KMS
    /// `PQ 125 EOTF` curve
    Pq125,
}

impl PlaneEotf {
    /// Evaluates the function normalized to `[0, 1]`, returning the value and the factor that
    /// restores the real scale.
    pub(crate) fn eval_normalized(self, x: f64) -> (f64, f64) {
        let x = x.clamp(0.0, 1.0);
        match self {
            Self::Srgb => {
                let v = if x <= 0.04045 {
                    x / 12.92
                } else {
                    ((x + 0.055) / 1.055).powf(2.4)
                };
                (v, 1.0)
            }
            Self::Power(p) => (x.powf(f64::from(p)), 1.0),
            Self::Bt1886 { black } => {
                let lb = f64::from(black).clamp(0.0, 0.999).powf(1.0 / 2.4);
                let lw = 1.0f64;
                let a = (lw - lb).powf(2.4);
                let b = lb / (lw - lb);
                ((a * (x + b).max(0.0).powf(2.4)).clamp(0.0, 1.0), 1.0)
            }
            Self::Pq125 => {
                const M1: f64 = 2610.0 / 16384.0;
                const M2: f64 = 2523.0 / 4096.0 * 128.0;
                const C1: f64 = 3424.0 / 4096.0;
                const C2: f64 = 2413.0 / 4096.0 * 32.0;
                const C3: f64 = 2392.0 / 4096.0 * 32.0;
                let p = x.powf(1.0 / M2);
                let v = ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1);
                (v.clamp(0.0, 1.0), 125.0)
            }
        }
    }
}

/// Color transform a plane applies to its framebuffer before blending
///
/// The stages run in order: `pre_matrix` on the encoded values, `eotf`, then `matrix` on the
/// decoded values. Matrices are row-major 3x4: `out = M[.., 0..3] · in + M[.., 3]`.
///
/// For YCbCr framebuffers the pre-matrix is derived from the dmabuf's
/// `YuvConversionHints` instead; channels enter it as `(Cr, Y, Cb)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlaneColorTransform {
    /// Affine transform of the encoded values (e.g. limited-range expansion of RGB)
    pub pre_matrix: Option<[f64; 12]>,
    /// Decoding function
    pub eotf: Option<PlaneEotf>,
    /// Affine transform of the decoded values (gamut conversion, luminance scaling, offsets)
    pub matrix: Option<[f64; 12]>,
}

impl PlaneColorTransform {
    /// Whether the transform leaves values untouched
    pub fn is_identity(&self) -> bool {
        self.pre_matrix.is_none() && self.eotf.is_none() && self.matrix.is_none()
    }

    /// Whether the transform decodes non-linearly.
    ///
    /// Planes blend after their pipeline, so translucent pixels of a premultiplied buffer only
    /// come out right when the transform is linear.
    pub fn is_nonlinear(&self) -> bool {
        self.eotf.is_some()
    }

    pub(crate) fn key(&self) -> Vec<u64> {
        let mut key = Vec::with_capacity(28);
        let push_matrix = |key: &mut Vec<u64>, m: &Option<[f64; 12]>| match m {
            Some(m) => {
                key.push(1);
                key.extend(m.iter().map(|v| v.to_bits()));
            }
            None => key.push(0),
        };
        push_matrix(&mut key, &self.pre_matrix);
        match self.eotf {
            None => key.push(0),
            Some(PlaneEotf::Srgb) => key.push(1),
            Some(PlaneEotf::Power(p)) => key.extend([2, u64::from(p.to_bits())]),
            Some(PlaneEotf::Bt1886 { black }) => key.extend([3, u64::from(black.to_bits())]),
            Some(PlaneEotf::Pq125) => key.push(4),
        }
        push_matrix(&mut key, &self.matrix);
        key
    }
}

/// Identity 3x4 matrix
pub const IDENTITY_MATRIX: [f64; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
