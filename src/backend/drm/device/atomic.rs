use std::collections::HashMap;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicBool, Ordering},
};

use drm::control::atomic::AtomicModeReq;
use drm::control::{
    AtomicCommitFlags, Device as ControlDevice, PropertyValueSet, ResourceHandle, connector, crtc,
    framebuffer, plane, property,
};

use super::DrmDeviceFd;
use crate::backend::drm::colorop::{ColorPipeline, discover_plane_pipelines};
use crate::backend::drm::error::AccessError;
use crate::{backend::drm::error::Error, utils::DevPath};

use tracing::{debug, error, info_span, trace};

type OldState = (
    Vec<(connector::Handle, PropertyValueSet)>,
    Vec<(crtc::Handle, PropertyValueSet)>,
    Vec<(framebuffer::Handle, PropertyValueSet)>,
    Vec<(plane::Handle, PropertyValueSet)>,
);

#[derive(Clone, Debug, Default)]
pub struct PropMapping {
    pub connectors: HashMap<connector::Handle, HashMap<String, property::Handle>>,
    pub crtcs: HashMap<crtc::Handle, HashMap<String, property::Handle>>,
    pub planes: HashMap<plane::Handle, HashMap<String, property::Handle>>,
    /// Raw values of the planes' `COLOR_ENCODING` / `COLOR_RANGE` enums, for planes having them
    pub plane_yuv: HashMap<plane::Handle, PlaneYuvEnums>,
    /// Color pipelines of planes exposing `COLOR_PIPELINE` (needs the plane color pipeline cap)
    pub plane_pipelines: HashMap<plane::Handle, Arc<[ColorPipeline]>>,
    /// Post-blending color properties of the CRTCs
    pub crtc_color: HashMap<crtc::Handle, CrtcColorEnums>,
}

/// Raw values of a CRTC's post-blending color properties
#[derive(Clone, Debug, Default)]
pub struct CrtcColorEnums {
    /// NVIDIA `NV_CRTC_REGAMMA_TF` = "Default"
    pub regamma_default: Option<u64>,
    /// NVIDIA `NV_CRTC_REGAMMA_TF` = "PQ (Perceptual Quantizer)"
    pub regamma_pq: Option<u64>,
    /// NVIDIA `NV_CRTC_REGAMMA_DIVISOR` exists
    pub regamma_divisor: bool,
    /// NVIDIA `NV_CRTC_REGAMMA_LUT` exists
    pub regamma_lut: bool,
    /// Immutable `NV_CRTC_REGAMMA_LUT_SIZE` value (`0` if absent)
    pub regamma_lut_size: u32,
    /// The CRTC has a `CTM` property
    pub ctm: bool,
}

/// Raw enum values a plane accepts for its YCbCr `COLOR_ENCODING` and `COLOR_RANGE` properties
#[derive(Clone, Debug, Default)]
pub struct PlaneYuvEnums {
    /// `COLOR_ENCODING` = "ITU-R BT.601 YCbCr"
    pub bt601: Option<u64>,
    /// `COLOR_ENCODING` = "ITU-R BT.709 YCbCr"
    pub bt709: Option<u64>,
    /// `COLOR_ENCODING` = "ITU-R BT.2020 YCbCr"
    pub bt2020: Option<u64>,
    /// `COLOR_RANGE` = "YCbCr limited range"
    pub limited: Option<u64>,
    /// `COLOR_RANGE` = "YCbCr full range"
    pub full: Option<u64>,
}

impl PropMapping {
    pub(crate) fn conn_prop_handle(
        &self,
        handle: connector::Handle,
        name: &'static str,
    ) -> Result<property::Handle, Error> {
        self.connectors
            .get(&handle)
            .ok_or(Error::UnknownConnector(handle))?
            .get(name)
            .ok_or_else(|| Error::UnknownProperty {
                handle: handle.into(),
                name,
            })
            .copied()
    }

    pub(crate) fn crtc_prop_handle(
        &self,
        handle: crtc::Handle,
        name: &'static str,
    ) -> Result<property::Handle, Error> {
        self.crtcs
            .get(&handle)
            .ok_or(Error::UnknownCrtc(handle))?
            .get(name)
            .ok_or_else(|| Error::UnknownProperty {
                handle: handle.into(),
                name,
            })
            .copied()
    }

    pub(crate) fn plane_prop_handle(
        &self,
        handle: plane::Handle,
        name: &'static str,
    ) -> Result<property::Handle, Error> {
        self.planes
            .get(&handle)
            .ok_or(Error::UnknownPlane(handle))?
            .get(name)
            .ok_or_else(|| Error::UnknownProperty {
                handle: handle.into(),
                name,
            })
            .copied()
    }
}

#[derive(Debug)]
pub struct AtomicDrmDevice {
    pub(crate) fd: DrmDeviceFd,
    pub(crate) active: Arc<AtomicBool>,
    old_state: OldState,
    pub(crate) prop_mapping: Arc<RwLock<PropMapping>>,
    pub(super) span: tracing::Span,
}

impl AtomicDrmDevice {
    pub fn new(fd: DrmDeviceFd, active: Arc<AtomicBool>, disable_connectors: bool) -> Result<Self, Error> {
        let span = info_span!("drm_atomic");
        let mut dev = AtomicDrmDevice {
            fd,
            active,
            old_state: (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            prop_mapping: Default::default(),
            span,
        };
        let _guard = dev.span.enter();

        // Enumerate (and save) the current device state.
        let res_handles = dev.fd.resource_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm resources",
                dev: dev.fd.dev_path(),
                source,
            })
        })?;

        let planes = dev.fd.plane_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading planes",
                dev: dev.fd.dev_path(),
                source,
            })
        })?;

        let mut old_state = dev.old_state.clone();
        let mut mapping = dev.prop_mapping.write().unwrap();

        // This helper function takes a snapshot of the current device properties.
        // (everything in the atomic api is set via properties.)
        add_props(&dev.fd, res_handles.connectors(), &mut old_state.0)?;
        add_props(&dev.fd, res_handles.crtcs(), &mut old_state.1)?;
        add_props(&dev.fd, res_handles.framebuffers(), &mut old_state.2)?;
        add_props(&dev.fd, &planes, &mut old_state.3)?;

        // And because the mapping is not consistent across devices,
        // we also need to lookup the handle for a property name.
        // And we do this a fair bit, so lets cache that mapping.
        map_props(&dev.fd, res_handles.connectors(), &mut mapping.connectors)?;
        map_props(&dev.fd, res_handles.crtcs(), &mut mapping.crtcs)?;
        map_props(&dev.fd, &planes, &mut mapping.planes)?;
        let plane_yuv = map_plane_yuv_enums(&dev.fd, &mapping.planes);
        mapping.plane_yuv = plane_yuv;
        mapping.plane_pipelines = mapping
            .planes
            .iter()
            .filter_map(|(plane, props)| {
                let prop = props.get("COLOR_PIPELINE")?;
                let pipelines = discover_plane_pipelines(&dev.fd, *plane, *prop);
                for pipeline in &pipelines {
                    debug!(
                        ?plane,
                        "color pipeline {:?} ({}): {:?}",
                        pipeline.name,
                        pipeline.id,
                        pipeline
                            .ops
                            .iter()
                            .map(|op| (op.kind, op.can_bypass()))
                            .collect::<Vec<_>>()
                    );
                }
                Some((*plane, Arc::from(pipelines)))
            })
            .collect();
        mapping.crtc_color = map_crtc_color_enums(&dev.fd, &mapping.crtcs);

        dev.old_state = old_state;
        trace!("Mapping: {:#?}", mapping);

        drop(mapping);

        // If the user does not explicitly requests us to skip this,
        // we clear out the complete connector<->crtc mapping on device creation.
        //
        // The reason is, that certain operations may be racy otherwise. Surfaces can
        // exist on different threads: as a result, we cannot really enumerate the current state
        // (it might be changed on another thread during the enumeration). And commits can fail,
        // if e.g. a connector is already bound to another surface, which is difficult to analyse at runtime.
        //
        // An easy workaround is to set a known state on device creation, so we can only
        // run into these errors on our own and not because previous compositors left the device
        // in a funny state.
        if disable_connectors {
            debug!("Resetting drm device to known state");
            dev.reset_state()?;
        }

        drop(_guard);
        Ok(dev)
    }

    pub(super) fn reset_state(&self) -> Result<(), Error> {
        // reset state sets the connectors into a known state (all disabled),
        // for the same reasons we do this on device creation.
        //
        // We might end up with conflicting commit requirements, if we want to restore our state,
        // on top of the state the previous compositor left the device in.
        // This is because we do commits per surface and not per device, so we do a global
        // commit here, to fix any conflicts.
        let res_handles = self.fd.resource_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm resources",
                dev: self.fd.dev_path(),
                source,
            })
        })?;
        let plane_handles = self.fd.plane_handles().map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error loading drm plane resources",
                dev: self.fd.dev_path(),
                source,
            })
        })?;

        let mut prop_mapping = self.prop_mapping.write().unwrap();

        // Make sure the mapping is up to date
        prop_mapping.connectors.clear();
        map_props(&self.fd, res_handles.connectors(), &mut prop_mapping.connectors)?;

        // Disable all connectors (otherwise we might run into conflicting commits when restarting the rendering loop)
        let mut req = AtomicModeReq::new();
        for conn in res_handles.connectors() {
            let prop = prop_mapping
                .conn_prop_handle(*conn, "CRTC_ID")
                .expect("Unknown property CRTC_ID");
            req.add_property(*conn, prop, property::Value::CRTC(None));
        }
        // Disable all planes
        for plane in plane_handles {
            let prop = prop_mapping
                .plane_prop_handle(plane, "CRTC_ID")
                .expect("Unknown property CRTC_ID");
            req.add_property(plane, prop, property::Value::CRTC(None));

            let prop = prop_mapping
                .plane_prop_handle(plane, "FB_ID")
                .expect("Unknown property FB_ID");
            req.add_property(plane, prop, property::Value::Framebuffer(None));
        }
        // A crtc without a connector has no mode, we also need to reset that.
        // Otherwise the commit will not be accepted.
        for crtc in res_handles.crtcs() {
            let mode_prop = prop_mapping
                .crtc_prop_handle(*crtc, "MODE_ID")
                .expect("Unknown property MODE_ID");
            let active_prop = prop_mapping
                .crtc_prop_handle(*crtc, "ACTIVE")
                .expect("Unknown property ACTIVE");
            req.add_property(*crtc, active_prop, property::Value::Boolean(false));
            req.add_property(*crtc, mode_prop, property::Value::Unknown(0));
        }
        self.fd
            .atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req)
            .map_err(|source| {
                Error::Access(AccessError {
                    errmsg: "Failed to disable connectors",
                    dev: self.fd.dev_path(),
                    source,
                })
            })?;

        Ok(())
    }
}

impl Drop for AtomicDrmDevice {
    fn drop(&mut self) {
        if self.active.load(Ordering::SeqCst) {
            let _guard = self.span.enter();

            // Here we restore the card/tty's to it's previous state.
            // In case e.g. getty was running on the tty sets the correct framebuffer again,
            // so that getty will be visible.
            // We do exit correctly if this fails, but the user will be presented with
            // a black screen if no display handler takes control again.

            // create an atomic mode request consisting of all properties we captured on creation.
            // TODO, check current connector status and remove deactivated connectors from this req.

            debug!("Device still active, trying to restore previous state");
            let mut req = AtomicModeReq::new();
            fn add_multiple_props<T: ResourceHandle>(
                req: &mut AtomicModeReq,
                old_state: &[(T, PropertyValueSet)],
            ) {
                for (handle, set) in old_state {
                    let (prop_handles, values) = set.as_props_and_values();
                    for (&prop_handle, &val) in prop_handles.iter().zip(values.iter()) {
                        req.add_raw_property((*handle).into(), prop_handle, val);
                    }
                }
            }

            add_multiple_props(&mut req, &self.old_state.0);
            add_multiple_props(&mut req, &self.old_state.1);
            add_multiple_props(&mut req, &self.old_state.2);
            add_multiple_props(&mut req, &self.old_state.3);

            trace!("Previous state: {:?}", req);
            if let Err(err) = self.fd.atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req) {
                error!("Failed to restore previous state. Error: {}", err);
            }
        }
    }
}

// Add all properties of given handles to a given drm resource type to state.
// You may use this to snapshot the current state of the drm device (fully or partially).
fn add_props<D, T>(fd: &D, handles: &[T], state: &mut Vec<(T, PropertyValueSet)>) -> Result<(), Error>
where
    D: DevPath + ControlDevice,
    T: ResourceHandle,
{
    let iter = handles.iter().map(|x| (x, fd.get_properties(*x)));
    if let Some(len) = iter.size_hint().1 {
        state.reserve_exact(len)
    }

    iter.map(|(x, y)| (*x, y))
        .try_for_each(|(x, y)| match y {
            Ok(y) => {
                state.push((x, y));
                Ok(())
            }
            Err(err) => Err(err),
        })
        .map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error reading properties",
                dev: fd.dev_path(),
                source,
            })
        })
}

fn enum_value<D: ControlDevice>(fd: &D, prop: Option<&property::Handle>, name: &str) -> Option<u64> {
    let info = fd.get_property(*prop?).ok()?;
    let property::ValueType::Enum(values) = info.value_type() else {
        return None;
    };
    let (_, values) = values.values();
    values
        .iter()
        .find(|value| value.name().to_bytes() == name.as_bytes())
        .map(|value| value.value())
}

fn crtc_prop_value<D: ControlDevice>(
    fd: &D,
    crtc: crtc::Handle,
    prop: Option<&property::Handle>,
) -> Option<u64> {
    let target = *prop?;
    let props = fd.get_properties(crtc).ok()?;
    let (ids, vals) = props.as_props_and_values();
    ids.iter()
        .zip(vals.iter())
        .find(|(id, _)| **id == target)
        .map(|(_, val)| *val)
}

/// Looks up the CRTCs' post-blending color properties.
fn map_crtc_color_enums<D: ControlDevice>(
    fd: &D,
    crtcs: &HashMap<crtc::Handle, HashMap<String, property::Handle>>,
) -> HashMap<crtc::Handle, CrtcColorEnums> {
    crtcs
        .iter()
        .map(|(crtc, props)| {
            let regamma = props.get("NV_CRTC_REGAMMA_TF");
            let regamma_lut = props.contains_key("NV_CRTC_REGAMMA_LUT");
            let regamma_lut_size = if regamma_lut {
                crtc_prop_value(fd, *crtc, props.get("NV_CRTC_REGAMMA_LUT_SIZE"))
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0)
            } else {
                0
            };
            let enums = CrtcColorEnums {
                regamma_default: enum_value(fd, regamma, "Default"),
                regamma_pq: enum_value(fd, regamma, "PQ (Perceptual Quantizer)"),
                regamma_divisor: props.contains_key("NV_CRTC_REGAMMA_DIVISOR"),
                regamma_lut,
                regamma_lut_size,
                ctm: props.contains_key("CTM"),
            };
            (*crtc, enums)
        })
        .collect()
}

/// Looks up the raw values of the YCbCr `COLOR_ENCODING` / `COLOR_RANGE` plane enums.
fn map_plane_yuv_enums<D: ControlDevice>(
    fd: &D,
    planes: &HashMap<plane::Handle, HashMap<String, property::Handle>>,
) -> HashMap<plane::Handle, PlaneYuvEnums> {
    let enum_value = |prop: Option<&property::Handle>, name: &str| -> Option<u64> {
        let info = fd.get_property(*prop?).ok()?;
        let property::ValueType::Enum(values) = info.value_type() else {
            return None;
        };
        let (_, values) = values.values();
        values
            .iter()
            .find(|value| value.name().to_bytes() == name.as_bytes())
            .map(|value| value.value())
    };

    planes
        .iter()
        .filter_map(|(plane, props)| {
            let encoding = props.get("COLOR_ENCODING");
            let range = props.get("COLOR_RANGE");
            if encoding.is_none() && range.is_none() {
                return None;
            }
            let enums = PlaneYuvEnums {
                bt601: enum_value(encoding, "ITU-R BT.601 YCbCr"),
                bt709: enum_value(encoding, "ITU-R BT.709 YCbCr"),
                bt2020: enum_value(encoding, "ITU-R BT.2020 YCbCr"),
                limited: enum_value(range, "YCbCr limited range"),
                full: enum_value(range, "YCbCr full range"),
            };
            Some((*plane, enums))
        })
        .collect()
}

/// Create a mapping of property names and handles for given handles of a given drm resource type.
/// You may use this to easily lookup properties by name instead of going through this procedure manually.
pub(in crate::backend::drm) fn map_props<D, T>(
    fd: &D,
    handles: &[T],
    mapping: &mut HashMap<T, HashMap<String, property::Handle>>,
) -> Result<(), Error>
where
    D: DevPath + ControlDevice,
    T: ResourceHandle + Eq + std::hash::Hash,
{
    handles
        .iter()
        .map(|x| (x, fd.get_properties(*x)))
        .try_for_each(|(handle, props)| {
            let mut map = HashMap::new();
            match props {
                Ok(props) => {
                    let (prop_handles, _) = props.as_props_and_values();
                    for prop in prop_handles {
                        if let Ok(info) = fd.get_property(*prop) {
                            let name = info.name().to_string_lossy().into_owned();
                            map.insert(name, *prop);
                        }
                    }
                    mapping.insert(*handle, map);
                    Ok(())
                }
                Err(err) => Err(err),
            }
        })
        .map_err(|source| {
            Error::Access(AccessError {
                errmsg: "Error reading properties",
                dev: fd.dev_path(),
                source,
            })
        })
}
