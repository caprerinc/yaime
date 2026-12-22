#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use yaime_core::{
    build_mini_test_dict, Dictionary, EngineResponse, IdleRerankJob, SurroundingContext,
    YaimeEngine, YaimeSession,
};

pub struct YaimeEngineHandle {
    inner: Arc<YaimeEngine>,
}

pub struct YaimeSessionHandle {
    inner: YaimeSession,
}

pub struct YaimeRerankJobHandle {
    inner: IdleRerankJob,
}

fn to_c_string(s: String) -> *mut c_char {
    let sanitized = if s.as_bytes().contains(&0) {
        s.replace('\0', "")
    } else {
        s
    };
    CString::new(sanitized)
        .map(|cs| cs.into_raw())
        .unwrap_or_else(|_| ptr::null_mut())
}

unsafe fn cstr_to_opt_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        None
    } else {
        CStr::from_ptr(ptr).to_str().ok()
    }
}

fn make_surrounding(left_ptr: *const c_char, right_ptr: *const c_char) -> SurroundingContext {
    unsafe {
        SurroundingContext {
            left: cstr_to_opt_str(left_ptr).map(|s| s.to_string()),
            right: cstr_to_opt_str(right_ptr).map(|s| s.to_string()),
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_new(
    dict_path_utf8: *const c_char,
    data_dir_utf8: *const c_char,
) -> *mut YaimeEngineHandle {
    catch_unwind(|| {
        let dict_str = cstr_to_opt_str(dict_path_utf8).unwrap_or("").trim();
        let dict = if !dict_str.is_empty() {
            match Dictionary::open(Path::new(dict_str)) {
                Ok(d) => d,
                Err(_) => return ptr::null_mut(),
            }
        } else {
            match Dictionary::from_bytes(build_mini_test_dict()) {
                Ok(d) => d,
                Err(_) => return ptr::null_mut(),
            }
        };

        let dir_str = cstr_to_opt_str(data_dir_utf8).unwrap_or("").trim();
        let data_dir = if dir_str.is_empty() {
            None
        } else {
            Some(PathBuf::from(dir_str))
        };

        Box::into_raw(Box::new(YaimeEngineHandle {
            inner: YaimeEngine::new(dict, data_dir),
        }))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_free(engine: *mut YaimeEngineHandle) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let boxed = Box::from_raw(engine);
        boxed.inner.flush_now();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_new(
    engine: *const YaimeEngineHandle,
) -> *mut YaimeSessionHandle {
    if engine.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let session = (*engine).inner.new_session();
        Box::into_raw(Box::new(YaimeSessionHandle { inner: session }))
    }))
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_free(session: *mut YaimeSessionHandle) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(session));
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_will_consume_macos_key(
    session: *const YaimeSessionHandle,
    mac_keycode: u16,
    chars_utf8: *const c_char,
    modifiers: u32,
) -> bool {
    if session.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let chars = cstr_to_opt_str(chars_utf8).unwrap_or("");
        (*session)
            .inner
            .will_consume_macos_key(mac_keycode, chars, modifiers)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_has_preedit(session: *const YaimeSessionHandle) -> bool {
    if session.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| (*session).inner.has_preedit())).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_set_code_safe(
    session: *mut YaimeSessionHandle,
    code_safe: bool,
) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*session).inner.set_code_safe(code_safe);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_set_autosuggest_allowed(
    session: *mut YaimeSessionHandle,
    allowed: bool,
) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*session).inner.set_autosuggest_allowed(allowed);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_arm_ghost(
    session: *mut YaimeSessionHandle,
    ghost_id: u32,
) -> bool {
    if session.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        (*session).inner.arm_ghost(ghost_id)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_dismiss_ghost(session: *mut YaimeSessionHandle) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*session).inner.dismiss_ghost();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_process_key(
    session: *mut YaimeSessionHandle,
    mac_keycode: u16,
    chars_utf8: *const c_char,
    modifiers: u32,
    left_ctx_utf8: *const c_char,
    right_ctx_utf8: *const c_char,
) -> *mut c_char {
    if session.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let chars = cstr_to_opt_str(chars_utf8).unwrap_or("");
        let ctx = make_surrounding(left_ctx_utf8, right_ctx_utf8);
        let resp = (*session)
            .inner
            .process_macos_key(mac_keycode, chars, modifiers, ctx);
        to_c_string(resp.to_json())
    })) {
        Ok(ptr) => ptr,
        Err(_) => {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                (*session).inner.clear_preedit();
            }));
            to_c_string(EngineResponse::unhandled().to_json())
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_will_consume_win32_key(
    session: *const YaimeSessionHandle,
    win32_vk: u16,
    chars_utf8: *const c_char,
    modifiers: u32,
) -> bool {
    if session.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let chars = cstr_to_opt_str(chars_utf8).unwrap_or("");
        (*session)
            .inner
            .will_consume_win32_key(win32_vk, chars, modifiers)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_process_win32_key(
    session: *mut YaimeSessionHandle,
    win32_vk: u16,
    chars_utf8: *const c_char,
    modifiers: u32,
    left_ctx_utf8: *const c_char,
    right_ctx_utf8: *const c_char,
) -> *mut c_char {
    if session.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    catch_unwind(AssertUnwindSafe(|| {
        let chars = cstr_to_opt_str(chars_utf8).unwrap_or("");
        let ctx = make_surrounding(left_ctx_utf8, right_ctx_utf8);
        let resp = (*session)
            .inner
            .process_win32_key(win32_vk, chars, modifiers, ctx);
        to_c_string(resp.to_json())
    }))
    .unwrap_or_else(|_| to_c_string(EngineResponse::unhandled().to_json()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_select_candidate(
    session: *mut YaimeSessionHandle,
    page_local_index: u32,
    left_ctx_utf8: *const c_char,
    right_ctx_utf8: *const c_char,
) -> *mut c_char {
    if session.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = make_surrounding(left_ctx_utf8, right_ctx_utf8);
        let resp = (*session)
            .inner
            .select_candidate_at(page_local_index as usize, ctx);
        to_c_string(resp.to_json())
    }))
    .unwrap_or_else(|_| to_c_string(EngineResponse::unhandled().to_json()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_force_commit(
    session: *mut YaimeSessionHandle,
    left_ctx_utf8: *const c_char,
    right_ctx_utf8: *const c_char,
) -> *mut c_char {
    if session.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = make_surrounding(left_ctx_utf8, right_ctx_utf8);
        let resp = (*session).inner.force_commit(ctx);
        to_c_string(resp.to_json())
    }))
    .unwrap_or_else(|_| to_c_string(EngineResponse::unhandled().to_json()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_apply_idle_rerank(
    session: *mut YaimeSessionHandle,
    left_ctx_utf8: *const c_char,
    right_ctx_utf8: *const c_char,
) -> *mut c_char {
    if session.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = make_surrounding(left_ctx_utf8, right_ctx_utf8);
        let resp = (*session).inner.apply_idle_rerank(ctx);
        to_c_string(resp.to_json())
    }))
    .unwrap_or_else(|_| to_c_string(EngineResponse::unhandled().to_json()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_prepare_idle_rerank(
    session: *const YaimeSessionHandle,
    left_ctx_utf8: *const c_char,
    right_ctx_utf8: *const c_char,
) -> *mut YaimeRerankJobHandle {
    if session.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = make_surrounding(left_ctx_utf8, right_ctx_utf8);
        match (*session).inner.prepare_idle_rerank(ctx) {
            Some(job) => Box::into_raw(Box::new(YaimeRerankJobHandle { inner: job })),
            None => ptr::null_mut(),
        }
    }))
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn yaime_rerank_job_run(job: *mut YaimeRerankJobHandle) {
    if job.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*job).inner.run();
    }));
}

/// Consumes and frees `job` unconditionally (do not pass `job` to `yaime_rerank_job_free` afterward).
#[no_mangle]
pub unsafe extern "C" fn yaime_session_finish_idle_rerank(
    session: *mut YaimeSessionHandle,
    job: *mut YaimeRerankJobHandle,
) -> *mut c_char {
    if job.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    let boxed_job = Box::from_raw(job);
    if session.is_null() {
        drop(boxed_job);
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    catch_unwind(AssertUnwindSafe(move || {
        let resp = (*session).inner.finish_idle_rerank(boxed_job.inner);
        to_c_string(resp.to_json())
    }))
    .unwrap_or_else(|_| to_c_string(EngineResponse::unhandled().to_json()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_rerank_job_free(job: *mut YaimeRerankJobHandle) {
    if !job.is_null() {
        drop(Box::from_raw(job));
    }
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_reset_context(session: *mut YaimeSessionHandle) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*session).inner.reset_context();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_session_set_direct_english(
    session: *mut YaimeSessionHandle,
    direct: bool,
) -> *mut c_char {
    if session.is_null() {
        return to_c_string(EngineResponse::unhandled().to_json());
    }
    catch_unwind(AssertUnwindSafe(|| {
        let resp = (*session)
            .inner
            .set_direct_english(direct, SurroundingContext::default());
        to_c_string(resp.to_json())
    }))
    .unwrap_or_else(|_| to_c_string(EngineResponse::unhandled().to_json()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_get_config(engine: *const YaimeEngineHandle) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("{}".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.get_config().to_json())
    }))
    .unwrap_or_else(|_| to_c_string("{}".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_update_config(
    engine: *mut YaimeEngineHandle,
    json_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let raw = cstr_to_opt_str(json_utf8).unwrap_or("");
        (*engine).inner.update_config_json(raw)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_reload_user_dict(engine: *mut YaimeEngineHandle) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*engine).inner.reload_user_dict();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_reload_base_dict(
    engine: *mut YaimeEngineHandle,
    dict_path_utf8: *const c_char,
    version_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(path_str) = cstr_to_opt_str(dict_path_utf8) else {
            return false;
        };
        let path_trimmed = path_str.trim();
        if path_trimmed.is_empty() {
            return false;
        }
        let ver_opt = cstr_to_opt_str(version_utf8)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        (*engine)
            .inner
            .reload_base_dict(Path::new(path_trimmed), ver_opt)
            .is_ok()
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_reload_overlay_dict(
    engine: *mut YaimeEngineHandle,
    overlay_path_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(path_str) = cstr_to_opt_str(overlay_path_utf8) else {
            return false;
        };
        let path_trimmed = path_str.trim();
        if path_trimmed.is_empty() {
            return false;
        }
        (*engine)
            .inner
            .reload_overlay_dict(Path::new(path_trimmed))
            .is_ok()
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_clear_overlay_dict(engine: *mut YaimeEngineHandle) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*engine).inner.clear_overlay_dict();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_reload_packs_bundle(
    engine: *mut YaimeEngineHandle,
    bundle_path_utf8: *const c_char,
    revoked_csv_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(path_str) = cstr_to_opt_str(bundle_path_utf8) else {
            return false;
        };
        let path_trimmed = path_str.trim();
        if path_trimmed.is_empty() {
            return false;
        }
        let revoked: Vec<String> = cstr_to_opt_str(revoked_csv_utf8)
            .unwrap_or("")
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        (*engine)
            .inner
            .reload_packs_bundle(Path::new(path_trimmed), &revoked)
            .is_ok()
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_clear_packs_bundle(engine: *mut YaimeEngineHandle) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*engine).inner.clear_packs_bundle();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_list_packs_json(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("[]".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.list_packs_json())
    }))
    .unwrap_or_else(|_| to_c_string("[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_purge_pack_learning(
    engine: *mut YaimeEngineHandle,
    slug_utf8: *const c_char,
) -> i32 {
    if engine.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(slug) = cstr_to_opt_str(slug_utf8) else {
            return 0;
        };
        (*engine).inner.purge_pack_learning(slug) as i32
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_get_dict_info(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("{}".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.dict_info_json())
    }))
    .unwrap_or_else(|_| to_c_string("{}".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_clear_learning(engine: *mut YaimeEngineHandle) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| (*engine).inner.clear_learning())).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_list_user_dict(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("[]".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.list_user_dict_json())
    }))
    .unwrap_or_else(|_| to_c_string("[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_add_user_dict_entry(
    engine: *mut YaimeEngineHandle,
    reading_utf8: *const c_char,
    surface_utf8: *const c_char,
    note_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(r) = cstr_to_opt_str(reading_utf8) else {
            return false;
        };
        let Some(s) = cstr_to_opt_str(surface_utf8) else {
            return false;
        };
        let note = cstr_to_opt_str(note_utf8).filter(|n| !n.trim().is_empty());
        (*engine).inner.add_user_dict_entry(r, s, note)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_remove_user_dict_entry(
    engine: *mut YaimeEngineHandle,
    reading_utf8: *const c_char,
    surface_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(r) = cstr_to_opt_str(reading_utf8) else {
            return false;
        };
        let Some(s) = cstr_to_opt_str(surface_utf8) else {
            return false;
        };
        (*engine).inner.remove_user_dict_entry(r, s)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_update_user_dict_entry(
    engine: *mut YaimeEngineHandle,
    old_reading_utf8: *const c_char,
    old_surface_utf8: *const c_char,
    new_reading_utf8: *const c_char,
    new_surface_utf8: *const c_char,
    new_note_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(old_r) = cstr_to_opt_str(old_reading_utf8) else {
            return false;
        };
        let Some(old_s) = cstr_to_opt_str(old_surface_utf8) else {
            return false;
        };
        let Some(new_r) = cstr_to_opt_str(new_reading_utf8) else {
            return false;
        };
        let Some(new_s) = cstr_to_opt_str(new_surface_utf8) else {
            return false;
        };
        let new_note = cstr_to_opt_str(new_note_utf8).filter(|n| !n.trim().is_empty());
        (*engine)
            .inner
            .update_user_dict_entry(old_r, old_s, new_r, new_s, new_note)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_list_learning(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("[]".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.list_learning_json())
    }))
    .unwrap_or_else(|_| to_c_string("[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_remove_learning_entry(
    engine: *mut YaimeEngineHandle,
    reading_utf8: *const c_char,
    surface_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(r) = cstr_to_opt_str(reading_utf8) else {
            return false;
        };
        let Some(s) = cstr_to_opt_str(surface_utf8) else {
            return false;
        };
        (*engine).inner.remove_learning_entry(r, s)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_import_user_dict_tsv(
    engine: *mut YaimeEngineHandle,
    tsv_utf8: *const c_char,
) -> i32 {
    if engine.is_null() {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(tsv) = cstr_to_opt_str(tsv_utf8) else {
            return -1;
        };
        (*engine).inner.import_user_dict_tsv(tsv) as i32
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_load_reranker(
    engine: *mut YaimeEngineHandle,
    model_path_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(path_str) = cstr_to_opt_str(model_path_utf8) else {
            return false;
        };
        let trimmed = path_str.trim();
        if trimmed.is_empty() {
            return false;
        }
        (*engine).inner.load_reranker(Path::new(trimmed))
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_unload_reranker(engine: *mut YaimeEngineHandle) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*engine).inner.unload_reranker();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_get_reranker_info(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("{\"ready\":false}".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.reranker_info_json())
    }))
    .unwrap_or_else(|_| to_c_string("{\"ready\":false}".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_list_recent_conversions_json(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("[]".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.recent_conversions_json())
    }))
    .unwrap_or_else(|_| to_c_string("[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_clear_recent_conversions(
    engine: *mut YaimeEngineHandle,
) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        (*engine).inner.clear_recent_conversions();
    }));
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_get_profile(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("{}".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.get_profile_json())
    }))
    .unwrap_or_else(|_| to_c_string("{}".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_update_profile(
    engine: *mut YaimeEngineHandle,
    json_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(json_str) = cstr_to_opt_str(json_utf8) else {
            return false;
        };
        (*engine).inner.update_profile_json(json_str).is_ok()
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_clear_phrases(engine: *mut YaimeEngineHandle) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| (*engine).inner.clear_phrases())).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_list_phrases_json(
    engine: *const YaimeEngineHandle,
) -> *mut c_char {
    if engine.is_null() {
        return to_c_string("[]".to_string());
    }
    catch_unwind(AssertUnwindSafe(|| {
        to_c_string((*engine).inner.list_phrases_json())
    }))
    .unwrap_or_else(|_| to_c_string("[]".to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn yaime_engine_remove_phrase(
    engine: *mut YaimeEngineHandle,
    reading_utf8: *const c_char,
    surface_utf8: *const c_char,
) -> bool {
    if engine.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(r) = cstr_to_opt_str(reading_utf8) else {
            return false;
        };
        let Some(s) = cstr_to_opt_str(surface_utf8) else {
            return false;
        };
        (*engine).inner.remove_phrase(r, s)
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn yaime_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_roundtrip_and_session_lifecycle() {
        unsafe {
            let empty = CString::new("").unwrap();
            let engine = yaime_engine_new(empty.as_ptr(), empty.as_ptr());
            assert!(!engine.is_null());

            let sess = yaime_session_new(engine);
            assert!(!sess.is_null());

            // Win32 dry run: Space while empty is NOT consumed
            let space_ch = CString::new(" ").unwrap();
            assert!(!yaime_session_will_consume_win32_key(sess, 0x20, space_ch.as_ptr(), 0));

            // Type 'k' via macOS keycode 0x28 ('k') + chars "k"
            let k_ch = CString::new("k").unwrap();
            let resp_ptr = yaime_session_process_key(sess, 0x28, k_ch.as_ptr(), 0, ptr::null(), ptr::null());
            assert!(!resp_ptr.is_null());
            let resp_str = CStr::from_ptr(resp_ptr).to_str().unwrap().to_string();
            yaime_string_free(resp_ptr);
            assert!(resp_str.contains("\"handled\":true"));

            // Now Space IS consumed
            assert!(yaime_session_will_consume_win32_key(sess, 0x20, space_ch.as_ptr(), 0));

            // Force commit and check config get/set
            let fc_ptr = yaime_session_force_commit(sess, ptr::null(), ptr::null());
            yaime_string_free(fc_ptr);

            let cfg_ptr = yaime_engine_get_config(engine);
            let cfg_str = CStr::from_ptr(cfg_ptr).to_str().unwrap().to_string();
            yaime_string_free(cfg_ptr);
            assert!(cfg_str.contains("\"live_conversion\":true"));

            // Dict info + overlay hot-swap via FFI
            let tmp_ov = std::env::temp_dir().join(format!(
                "yaime_ffi_overlay_{}.json",
                std::process::id()
            ));
            std::fs::write(
                &tmp_ov,
                r#"{"schema_version":1,"version":"2026.12.16-ffi","ja_entries":[{"reading":"やいめ","surface":"YAIME","cost":1500}]}"#,
            )
            .unwrap();
            let c_ov = CString::new(tmp_ov.to_str().unwrap()).unwrap();
            assert!(yaime_engine_reload_overlay_dict(engine, c_ov.as_ptr()));
            let info_ptr = yaime_engine_get_dict_info(engine);
            let info_str = CStr::from_ptr(info_ptr).to_str().unwrap().to_string();
            yaime_string_free(info_ptr);
            assert!(info_str.contains("\"overlay_version\":\"2026.12.16-ffi\""));
            let _ = std::fs::remove_file(&tmp_ov);

            // Non-existent explicit dict path must return null (no silent 60-word mini fallback)
            let bad_path = CString::new("/nonexistent/path/to/yaime.dict").unwrap();
            assert!(yaime_engine_new(bad_path.as_ptr(), ptr::null()).is_null());

            // Test macOS pre-check & user dict / learning FFI
            assert!(!yaime_session_will_consume_macos_key(sess, 0x31, space_ch.as_ptr(), 0));
            yaime_session_set_code_safe(sess, true);
            assert!(yaime_engine_clear_learning(engine));

            let r1 = CString::new("てすと").unwrap();
            let s1 = CString::new("テスト").unwrap();
            let n1 = CString::new("note1").unwrap();
            let r2 = CString::new("てすと2").unwrap();
            let s2 = CString::new("テスト2").unwrap();
            let n2 = CString::new("note2").unwrap();
            assert!(yaime_engine_add_user_dict_entry(
                engine,
                r1.as_ptr(),
                s1.as_ptr(),
                n1.as_ptr()
            ));
            assert!(yaime_engine_update_user_dict_entry(
                engine,
                r1.as_ptr(),
                s1.as_ptr(),
                r2.as_ptr(),
                s2.as_ptr(),
                n2.as_ptr()
            ));
            let ud_ptr = yaime_engine_list_user_dict(engine);
            let ud_str = CStr::from_ptr(ud_ptr).to_str().unwrap().to_string();
            yaime_string_free(ud_ptr);
            assert!(ud_str.contains("テスト2"));
            assert!(!ud_str.contains("\"テスト\""));

            let learn_ptr = yaime_engine_list_learning(engine);
            let learn_str = CStr::from_ptr(learn_ptr).to_str().unwrap().to_string();
            yaime_string_free(learn_ptr);
            assert_eq!(learn_str, "[]");
            assert!(!yaime_engine_remove_learning_entry(engine, r2.as_ptr(), s2.as_ptr()));

            // Neural reranker FFI roundtrip (unloaded -> missing fails cleanly -> unload safe)
            let rr_ptr = yaime_engine_get_reranker_info(engine);
            let rr_str = CStr::from_ptr(rr_ptr).to_str().unwrap().to_string();
            yaime_string_free(rr_ptr);
            assert!(rr_str.contains("\"ready\":false"));
            assert!(!yaime_engine_load_reranker(engine, bad_path.as_ptr()));
            yaime_engine_unload_reranker(engine);

            // Idle rerank (sync + split async FFI handles) + recent conversion history ring buffer FFI roundtrip
            let idle_ptr = yaime_session_apply_idle_rerank(sess, ptr::null(), ptr::null());
            let idle_str = CStr::from_ptr(idle_ptr).to_str().unwrap().to_string();
            yaime_string_free(idle_ptr);
            assert!(idle_str.contains("\"handled\":false"));

            assert!(yaime_session_prepare_idle_rerank(sess, ptr::null(), ptr::null()).is_null());
            yaime_rerank_job_run(ptr::null_mut());
            yaime_rerank_job_free(ptr::null_mut());
            let finish_null_ptr = yaime_session_finish_idle_rerank(sess, ptr::null_mut());
            let finish_null_str = CStr::from_ptr(finish_null_ptr).to_str().unwrap().to_string();
            yaime_string_free(finish_null_ptr);
            assert!(finish_null_str.contains("\"handled\":false"));

            let hist_ptr = yaime_engine_list_recent_conversions_json(engine);
            let hist_str = CStr::from_ptr(hist_ptr).to_str().unwrap().to_string();
            yaime_string_free(hist_ptr);
            assert!(hist_str.starts_with('['));
            yaime_engine_clear_recent_conversions(engine);
            let hist_after_ptr = yaime_engine_list_recent_conversions_json(engine);
            let hist_after_str = CStr::from_ptr(hist_after_ptr).to_str().unwrap().to_string();
            yaime_string_free(hist_after_ptr);
            assert_eq!(hist_after_str, "[]");

            let prof_json = CString::new(r#"{"version":1,"enabled":true,"roles":["engineer"],"keywords":[{"reading":"おるか","surface":"Orca"}],"avoid":[]}"#).unwrap();
            assert!(yaime_engine_update_profile(engine, prof_json.as_ptr()));
            let got_prof_ptr = yaime_engine_get_profile(engine);
            let got_prof_str = CStr::from_ptr(got_prof_ptr).to_str().unwrap().to_string();
            yaime_string_free(got_prof_ptr);
            assert!(got_prof_str.contains("\"enabled\":true"));
            assert!(got_prof_str.contains("\"engineer\""));

            // Community packs FFI roundtrip
            let tmp_pk = std::env::temp_dir().join(format!(
                "yaime_ffi_packs_{}.json",
                std::process::id()
            ));
            std::fs::write(
                &tmp_pk,
                r#"{"schema_version":1,"version":"2026.12.17-pk","packs":[{"schema_version":1,"slug":"ai-dev","title":"AI開発","description":"AI dev terms","license":"CC0-1.0","version":"2026.12.17-1","ja":[{"reading":"しんごうてすと","surface":"新語Test"}]}]}"#,
            )
            .unwrap();
            let c_pk = CString::new(tmp_pk.to_str().unwrap()).unwrap();
            assert!(yaime_engine_reload_packs_bundle(engine, c_pk.as_ptr(), ptr::null()));
            let pk_ptr = yaime_engine_list_packs_json(engine);
            let pk_str = CStr::from_ptr(pk_ptr).to_str().unwrap().to_string();
            yaime_string_free(pk_ptr);
            assert!(pk_str.contains("\"slug\":\"ai-dev\""));
            let slug_c = CString::new("ai-dev").unwrap();
            assert_eq!(yaime_engine_purge_pack_learning(engine, slug_c.as_ptr()), 0);
            yaime_engine_clear_packs_bundle(engine);
            let pk_after_ptr = yaime_engine_list_packs_json(engine);
            let pk_after = CStr::from_ptr(pk_after_ptr).to_str().unwrap().to_string();
            yaime_string_free(pk_after_ptr);
            assert_eq!(pk_after, "[]");
            let _ = std::fs::remove_file(&tmp_pk);

            yaime_session_reset_context(sess);
            yaime_session_free(sess);
            yaime_engine_free(engine);
        }
    }

    #[test]
    fn test_ffi_autosuggest_null_safety_json_and_phrase_crud() {
        unsafe {
            // Null safety
            yaime_session_set_autosuggest_allowed(ptr::null_mut(), false);
            assert!(!yaime_session_arm_ghost(ptr::null_mut(), 1));
            yaime_session_dismiss_ghost(ptr::null_mut());
            assert!(!yaime_engine_clear_phrases(ptr::null_mut()));
            assert!(!yaime_engine_remove_phrase(ptr::null_mut(), ptr::null(), ptr::null()));
            let null_phrases = yaime_engine_list_phrases_json(ptr::null());
            assert_eq!(CStr::from_ptr(null_phrases).to_str().unwrap(), "[]");
            yaime_string_free(null_phrases);

            let empty = CString::new("").unwrap();
            let engine = yaime_engine_new(empty.as_ptr(), empty.as_ptr());
            assert!(!engine.is_null());

            let sess = yaime_session_new(engine);
            let k_ch = CString::new("k").unwrap();
            let resp_no_ghost_ptr =
                yaime_session_process_key(sess, 0x28, k_ch.as_ptr(), 0, ptr::null(), ptr::null());
            let resp_no_ghost = CStr::from_ptr(resp_no_ghost_ptr).to_str().unwrap().to_string();
            yaime_string_free(resp_no_ghost_ptr);
            assert!(
                !resp_no_ghost.contains("\"ghost\""),
                "ghost field must be omitted when None: {}",
                resp_no_ghost
            );
            assert!(
                !resp_no_ghost.contains("\"commit_metrics\""),
                "commit_metrics must be omitted when None: {}",
                resp_no_ghost
            );
            let clr_ptr = yaime_session_force_commit(sess, ptr::null(), ptr::null());
            yaime_string_free(clr_ptr);
            yaime_session_reset_context(sess);

            // Enable autosuggest and seed phrase through engine
            {
                let mut cfg = (*engine).inner.get_config();
                cfg.autosuggest_enabled = true;
                let cfg_c = CString::new(cfg.to_json()).unwrap();
                assert!(yaime_engine_update_config(engine, cfg_c.as_ptr()));
            }
            {
                let now_ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs();
                let inner = &(*engine).inner;
                let mut ps = inner.phrase_store.write().unwrap();
                ps.seed_promoted_for_bench("かいぎしりょうをかくにん", "会議資料を確認", 3, now_ts);
            }

            let list_ptr = yaime_engine_list_phrases_json(engine);
            let list_str = CStr::from_ptr(list_ptr).to_str().unwrap().to_string();
            yaime_string_free(list_ptr);
            assert!(list_str.contains("会議資料を確認"));

            // Type "kaigishi" via FFI -> gets full golden ghost JSON schema
            yaime_session_set_autosuggest_allowed(sess, true);
            let mut last_json = String::new();
            for ch in "kaigishi".chars() {
                let c = CString::new(ch.to_string()).unwrap();
                let p = yaime_session_process_key(sess, 0, c.as_ptr(), 0, ptr::null(), ptr::null());
                last_json = CStr::from_ptr(p).to_str().unwrap().to_string();
                yaime_string_free(p);
            }
            assert!(last_json.contains("\"ghost\":{\"id\":"), "expected ghost in {}", last_json);
            for expected_key in [
                "\"surface\":\"会議資料を確認\"",
                "\"anchor_utf16\":0",
                "\"typed_kana\":4",
                "\"total_kana\":12",
                "\"source\":\"history\"",
            ] {
                assert!(
                    last_json.contains(expected_key),
                    "expected golden field {} in {}",
                    expected_key,
                    last_json
                );
            }
            assert!(yaime_session_arm_ghost(sess, 1));
            let empty_ch = CString::new("").unwrap();
            let acc_ptr = yaime_session_process_key(sess, 0x7C, empty_ch.as_ptr(), 0, ptr::null(), ptr::null());
            let acc_json = CStr::from_ptr(acc_ptr).to_str().unwrap().to_string();
            yaime_string_free(acc_ptr);
            assert!(acc_json.contains("\"committed\":\"会議資料を確認\""), "{}", acc_json);
            assert!(acc_json.contains("\"used_autosuggest\":true"), "{}", acc_json);
            assert!(acc_json.contains("\"ignored_ghost\":false"), "{}", acc_json);
            assert!(!acc_json.contains("\"ghost\""), "ghost must be cleared on accept: {}", acc_json);

            yaime_session_dismiss_ghost(sess);
            let pr_r = CString::new("かいぎしりょうをかくにん").unwrap();
            let pr_s = CString::new("会議資料を確認").unwrap();
            assert!(yaime_engine_remove_phrase(engine, pr_r.as_ptr(), pr_s.as_ptr()));
            assert!(yaime_engine_clear_phrases(engine));

            let list_after = yaime_engine_list_phrases_json(engine);
            assert_eq!(CStr::from_ptr(list_after).to_str().unwrap(), "[]");
            yaime_string_free(list_after);

            yaime_session_free(sess);
            yaime_engine_free(engine);
        }
    }
}
