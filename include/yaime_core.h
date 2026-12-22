#ifndef YAIME_CORE_H
#define YAIME_CORE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct YaimeEngineHandle YaimeEngineHandle;
typedef struct YaimeSessionHandle YaimeSessionHandle;
typedef struct YaimeRerankJobHandle YaimeRerankJobHandle;

#define YAIME_MOD_SHIFT   1u
#define YAIME_MOD_CONTROL 2u
#define YAIME_MOD_OPTION  4u
#define YAIME_MOD_COMMAND 8u

YaimeEngineHandle* yaime_engine_new(const char* dict_path_utf8, const char* data_dir_utf8);
void yaime_engine_free(YaimeEngineHandle* engine);

YaimeSessionHandle* yaime_session_new(const YaimeEngineHandle* engine);
void yaime_session_free(YaimeSessionHandle* session);

bool yaime_session_will_consume_macos_key(
    const YaimeSessionHandle* session,
    uint16_t mac_keycode,
    const char* chars_utf8,
    uint32_t modifiers
);

bool yaime_session_has_preedit(const YaimeSessionHandle* session);

void yaime_session_set_code_safe(YaimeSessionHandle* session, bool code_safe);
void yaime_session_set_autosuggest_allowed(YaimeSessionHandle* session, bool allowed);
bool yaime_session_arm_ghost(YaimeSessionHandle* session, uint32_t ghost_id);
void yaime_session_dismiss_ghost(YaimeSessionHandle* session);

char* yaime_session_process_key(
    YaimeSessionHandle* session,
    uint16_t mac_keycode,
    const char* chars_utf8,
    uint32_t modifiers,
    const char* left_ctx_utf8,
    const char* right_ctx_utf8
);

bool yaime_session_will_consume_win32_key(
    const YaimeSessionHandle* session,
    uint16_t win32_vk,
    const char* chars_utf8,
    uint32_t modifiers
);

char* yaime_session_process_win32_key(
    YaimeSessionHandle* session,
    uint16_t win32_vk,
    const char* chars_utf8,
    uint32_t modifiers,
    const char* left_ctx_utf8,
    const char* right_ctx_utf8
);

char* yaime_session_select_candidate(
    YaimeSessionHandle* session,
    uint32_t page_local_index,
    const char* left_ctx_utf8,
    const char* right_ctx_utf8
);

char* yaime_session_force_commit(
    YaimeSessionHandle* session,
    const char* left_ctx_utf8,
    const char* right_ctx_utf8
);

char* yaime_session_apply_idle_rerank(
    YaimeSessionHandle* session,
    const char* left_ctx_utf8,
    const char* right_ctx_utf8
);

YaimeRerankJobHandle* yaime_session_prepare_idle_rerank(
    const YaimeSessionHandle* session,
    const char* left_ctx_utf8,
    const char* right_ctx_utf8
);
void yaime_rerank_job_run(YaimeRerankJobHandle* job);
/* Consumes and frees `job` unconditionally; do not call yaime_rerank_job_free afterward. */
char* yaime_session_finish_idle_rerank(
    YaimeSessionHandle* session,
    YaimeRerankJobHandle* job
);
void yaime_rerank_job_free(YaimeRerankJobHandle* job);

void yaime_session_reset_context(YaimeSessionHandle* session);

char* yaime_session_set_direct_english(
    YaimeSessionHandle* session,
    bool direct
);

char* yaime_engine_get_config(const YaimeEngineHandle* engine);

bool yaime_engine_update_config(
    YaimeEngineHandle* engine,
    const char* json_utf8
);

void yaime_engine_reload_user_dict(YaimeEngineHandle* engine);

bool yaime_engine_reload_base_dict(
    YaimeEngineHandle* engine,
    const char* dict_path_utf8,
    const char* version_utf8
);

bool yaime_engine_reload_overlay_dict(
    YaimeEngineHandle* engine,
    const char* overlay_path_utf8
);

void yaime_engine_clear_overlay_dict(YaimeEngineHandle* engine);

bool yaime_engine_reload_packs_bundle(
    YaimeEngineHandle* engine,
    const char* bundle_path_utf8,
    const char* revoked_csv_utf8
);
void yaime_engine_clear_packs_bundle(YaimeEngineHandle* engine);
char* yaime_engine_list_packs_json(const YaimeEngineHandle* engine);
int32_t yaime_engine_purge_pack_learning(
    YaimeEngineHandle* engine,
    const char* slug_utf8
);

char* yaime_engine_get_dict_info(const YaimeEngineHandle* engine);

bool yaime_engine_clear_learning(YaimeEngineHandle* engine);
char* yaime_engine_list_user_dict(const YaimeEngineHandle* engine);
bool yaime_engine_add_user_dict_entry(
    YaimeEngineHandle* engine,
    const char* reading_utf8,
    const char* surface_utf8,
    const char* note_utf8
);
bool yaime_engine_remove_user_dict_entry(
    YaimeEngineHandle* engine,
    const char* reading_utf8,
    const char* surface_utf8
);
bool yaime_engine_update_user_dict_entry(
    YaimeEngineHandle* engine,
    const char* old_reading_utf8,
    const char* old_surface_utf8,
    const char* new_reading_utf8,
    const char* new_surface_utf8,
    const char* new_note_utf8
);
char* yaime_engine_list_learning(const YaimeEngineHandle* engine);
bool yaime_engine_remove_learning_entry(
    YaimeEngineHandle* engine,
    const char* reading_utf8,
    const char* surface_utf8
);
int32_t yaime_engine_import_user_dict_tsv(
    YaimeEngineHandle* engine,
    const char* tsv_utf8
);

bool yaime_engine_load_reranker(
    YaimeEngineHandle* engine,
    const char* model_path_utf8
);
void yaime_engine_unload_reranker(YaimeEngineHandle* engine);
char* yaime_engine_get_reranker_info(const YaimeEngineHandle* engine);

char* yaime_engine_list_recent_conversions_json(const YaimeEngineHandle* engine);
void yaime_engine_clear_recent_conversions(YaimeEngineHandle* engine);

char* yaime_engine_get_profile(const YaimeEngineHandle* engine);
bool yaime_engine_update_profile(
    YaimeEngineHandle* engine,
    const char* json_utf8
);

char* yaime_engine_list_phrases_json(const YaimeEngineHandle* engine);
bool yaime_engine_remove_phrase(
    YaimeEngineHandle* engine,
    const char* reading_utf8,
    const char* surface_utf8
);
bool yaime_engine_clear_phrases(YaimeEngineHandle* engine);

void yaime_string_free(char* ptr);

#ifdef __cplusplus
}
#endif

#endif
