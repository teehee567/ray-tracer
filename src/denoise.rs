//! Intel Open Image Denoise (OIDN 2.x) via runtime dynamic loading.
//!
//! The library is loaded lazily from `oidn/`, the executable directory, or the
//! system (`OpenImageDenoise.dll` / `libOpenImageDenoise.so`) so the build never links against it; if it is
//! not installed, `denoise_hdr` returns an error and the caller saves the
//! frame undenoised. The RT filter runs in HDR mode with albedo + normal
//! auxiliary images (all packed float3, world-space unit normals).

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

use anyhow::{Result, anyhow, bail};
use libloading::Library;

// oidn.h constants
const OIDN_DEVICE_TYPE_DEFAULT: i32 = 0;
const OIDN_FORMAT_FLOAT3: i32 = 3;
const OIDN_ERROR_NONE: i32 = 0;

type NewDeviceFn = unsafe extern "C" fn(i32) -> *mut c_void;
type CommitDeviceFn = unsafe extern "C" fn(*mut c_void);
type ReleaseDeviceFn = unsafe extern "C" fn(*mut c_void);
type GetDeviceErrorFn = unsafe extern "C" fn(*mut c_void, *mut *const c_char) -> i32;
type NewFilterFn = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
type NewBufferFn = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
type WriteBufferFn = unsafe extern "C" fn(*mut c_void, usize, usize, *const c_void);
type ReadBufferFn = unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void);
type ReleaseBufferFn = unsafe extern "C" fn(*mut c_void);
type SetFilterImageFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *mut c_void, // OIDNBuffer
    i32,         // OIDNFormat
    usize,       // width
    usize,       // height
    usize,       // byteOffset
    usize,       // pixelByteStride
    usize,       // rowByteStride
);
type SetFilterBoolFn = unsafe extern "C" fn(*mut c_void, *const c_char, bool);
type CommitFilterFn = unsafe extern "C" fn(*mut c_void);
type ExecuteFilterFn = unsafe extern "C" fn(*mut c_void);
type ReleaseFilterFn = unsafe extern "C" fn(*mut c_void);

struct OidnApi {
    new_device: NewDeviceFn,
    commit_device: CommitDeviceFn,
    release_device: ReleaseDeviceFn,
    get_device_error: GetDeviceErrorFn,
    new_filter: NewFilterFn,
    new_buffer: NewBufferFn,
    write_buffer: WriteBufferFn,
    read_buffer: ReadBufferFn,
    release_buffer: ReleaseBufferFn,
    set_filter_image: SetFilterImageFn,
    set_filter_bool: SetFilterBoolFn,
    commit_filter: CommitFilterFn,
    execute_filter: ExecuteFilterFn,
    release_filter: ReleaseFilterFn,
}

static OIDN: OnceLock<Option<OidnApi>> = OnceLock::new();

#[cfg(target_os = "windows")]
const LIB_NAMES: &[&str] = &["OpenImageDenoise.dll"];
#[cfg(target_os = "linux")]
const LIB_NAMES: &[&str] = &["libOpenImageDenoise.so.2", "libOpenImageDenoise.so"];
#[cfg(target_os = "macos")]
const LIB_NAMES: &[&str] = &["libOpenImageDenoise.dylib"];

fn load() -> Option<OidnApi> {
    // Explicit locations first (exe dir, oidn/ beside exe, cwd, then cwd/oidn —
    // a path with separators
    // also makes Windows resolve OIDN's companion DLLs from that directory),
    // then the plain name for the system search path.
    let mut candidates = Vec::new();
    for name in LIB_NAMES {
        if let Some(dir) = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        {
            candidates.push(dir.join(name));
            candidates.push(dir.join("oidn").join(name));
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join(name));
            candidates.push(cwd.join("oidn").join(name));
        }
        candidates.push(std::path::PathBuf::from(name));
    }
    let lib = candidates.iter().find_map(|path| unsafe {
        if path.is_absolute() && !path.exists() {
            return None;
        }
        Library::new(path).ok()
    })?;

    // Copy the raw fn pointers out of the loaded library, then leak it so
    // they stay valid for the process lifetime (never unloaded).
    let api = unsafe {
        // any missing symbol means an incompatible (pre-2.x) OIDN
        macro_rules! get {
            ($name:literal) => {
                match lib.get($name) {
                    Ok(s) => *s,
                    Err(e) => {
                        log::error!(
                            "OIDN symbol {} missing (need OIDN >= 2.0): {e}",
                            String::from_utf8_lossy($name)
                        );
                        return None;
                    }
                }
            };
        }
        OidnApi {
            new_device: get!(b"oidnNewDevice"),
            commit_device: get!(b"oidnCommitDevice"),
            release_device: get!(b"oidnReleaseDevice"),
            get_device_error: get!(b"oidnGetDeviceError"),
            new_filter: get!(b"oidnNewFilter"),
            new_buffer: get!(b"oidnNewBuffer"),
            write_buffer: get!(b"oidnWriteBuffer"),
            read_buffer: get!(b"oidnReadBuffer"),
            release_buffer: get!(b"oidnReleaseBuffer"),
            set_filter_image: get!(b"oidnSetFilterImage"),
            set_filter_bool: get!(b"oidnSetFilterBool"),
            commit_filter: get!(b"oidnCommitFilter"),
            execute_filter: get!(b"oidnExecuteFilter"),
            release_filter: get!(b"oidnReleaseFilter"),
        }
    };
    std::mem::forget(lib);
    Some(api)
}

fn api() -> Option<&'static OidnApi> {
    OIDN.get_or_init(load).as_ref()
}

unsafe fn device_error(api: &OidnApi, device: *mut c_void) -> Option<String> {
    let mut msg: *const c_char = std::ptr::null();
    let code = (api.get_device_error)(device, &mut msg);
    if code == OIDN_ERROR_NONE {
        return None;
    }
    let text = if msg.is_null() {
        format!("OIDN error {code}")
    } else {
        CStr::from_ptr(msg).to_string_lossy().into_owned()
    };
    Some(text)
}

/// Denoise a packed-float3 HDR image in place-shape: `color`, `albedo` and
/// `normal` are `width * height` RGB pixels; returns the denoised color.
pub fn denoise_hdr(
    width: u32,
    height: u32,
    color: &[f32],
    albedo: &[f32],
    normal: &[f32],
) -> Result<Vec<f32>> {
    let pixels = width as usize * height as usize;
    if color.len() != pixels * 3 || albedo.len() != pixels * 3 || normal.len() != pixels * 3 {
        bail!("denoise input size mismatch");
    }
    let api = api().ok_or_else(|| {
        anyhow!(
            "Open Image Denoise not found — install OIDN 2.x and make sure \
             OpenImageDenoise.dll is in oidn/ or on PATH"
        )
    })?;

    let mut output = vec![0.0f32; pixels * 3];

    unsafe {
        let device = (api.new_device)(OIDN_DEVICE_TYPE_DEFAULT);
        if device.is_null() {
            bail!("oidnNewDevice failed");
        }
        (api.commit_device)(device);
        if let Some(err) = device_error(api, device) {
            (api.release_device)(device);
            bail!("OIDN device error: {err}");
        }

        let filter = (api.new_filter)(device, c"RT".as_ptr());
        if filter.is_null() {
            let err = device_error(api, device).unwrap_or_default();
            (api.release_device)(device);
            bail!("oidnNewFilter failed: {err}");
        }

        // Device-side buffers: shared host pointers are not accessible to the
        // GPU backends (CUDA/HIP/SYCL), buffers work everywhere.
        let byte_size = pixels * 3 * std::mem::size_of::<f32>();
        let stride = 3 * std::mem::size_of::<f32>();
        let row = stride * width as usize;

        let mut buffers = Vec::with_capacity(4);
        let mut failed = false;
        for (name, data) in [
            (c"color", Some(color)),
            (c"albedo", Some(albedo)),
            (c"normal", Some(normal)),
            (c"output", None),
        ] {
            let buffer = (api.new_buffer)(device, byte_size);
            if buffer.is_null() {
                failed = true;
                break;
            }
            if let Some(data) = data {
                (api.write_buffer)(buffer, 0, byte_size, data.as_ptr().cast());
            }
            (api.set_filter_image)(
                filter,
                name.as_ptr(),
                buffer,
                OIDN_FORMAT_FLOAT3,
                width as usize,
                height as usize,
                0,
                stride,
                row,
            );
            buffers.push(buffer);
        }

        let err = if failed {
            Some(
                device_error(api, device)
                    .unwrap_or_else(|| "oidnNewBuffer failed (out of memory?)".into()),
            )
        } else {
            (api.set_filter_bool)(filter, c"hdr".as_ptr(), true);
            (api.commit_filter)(filter);
            (api.execute_filter)(filter);
            let err = device_error(api, device);
            if err.is_none() {
                (api.read_buffer)(buffers[3], 0, byte_size, output.as_mut_ptr().cast());
            }
            err
        };

        for buffer in buffers {
            (api.release_buffer)(buffer);
        }
        (api.release_filter)(filter);
        (api.release_device)(device);

        if let Some(err) = err {
            bail!("OIDN filter error: {err}");
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    // Needs the OIDN runtime installed; run explicitly with
    // `cargo test denoise -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn denoise_smoke() {
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize;
        // noisy flat gray + clean aux
        let color: Vec<f32> = (0..n * 3)
            .map(|i| 0.5 + 0.2 * ((i * 2654435761) as f32 / u32::MAX as f32 - 0.5))
            .collect();
        let albedo = vec![0.7f32; n * 3];
        let normal: Vec<f32> = (0..n).flat_map(|_| [0.0, 0.0, 1.0]).collect();

        let out = super::denoise_hdr(w, h, &color, &albedo, &normal).expect("denoise failed");
        assert_eq!(out.len(), n * 3);
        assert!(out.iter().all(|v| v.is_finite()));
        // denoising a noisy constant field should reduce variance
        let var = |data: &[f32]| {
            let mean = data.iter().sum::<f32>() / data.len() as f32;
            data.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / data.len() as f32
        };
        assert!(var(&out) < var(&color));
    }
}
