// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
/* Included only by the serial CLI. Never switch cwd or environment on
   compiler workers. All fixture paths are relative to a fresh directory. */
#include <errno.h>
#ifdef _WIN32
#include <direct.h>
#include <wchar.h>
static wchar_t caller[32768], scratch[32768];
#define audit_rmdir _rmdir
static int enter_workspace(void) {
    wchar_t root[32768];
    DWORD cap = (DWORD)ARRAY_LEN(root);
    DWORD len = GetCurrentDirectoryW(cap, caller);
    if (!len || len >= cap) return 0;
    const wchar_t *dir = _wgetenv(L"TKM_AUDIT_TMPDIR");
    len = dir && *dir ? GetFullPathNameW(dir, cap, root, NULL) : GetTempPathW(cap, root);
    if (!len || len >= cap) return 0;
    for (int i = 0; i < 128; ++i) {
        int n = swprintf(scratch, cap, L"%ls\\tkm-audit-%lu-%lu-%d",
                         root, GetCurrentProcessId(), GetTickCount(), i);
        if (n <= 0 || (DWORD)n >= cap) return 0;
        if (CreateDirectoryW(scratch, NULL)) {
            if (SetCurrentDirectoryW(scratch)) return 1;
            RemoveDirectoryW(scratch);
            return 0;
        }
        if (GetLastError() != ERROR_ALREADY_EXISTS) break;
    }
    return 0;
}
static int restore_caller(void) { return SetCurrentDirectoryW(caller) != 0; }
static int drop_workspace(void) { return RemoveDirectoryW(scratch) != 0; }
static int set_option(const char *key, const char *value) { return !_putenv_s(key, value); }
#else
#include <limits.h>
#include <sys/stat.h>
static char caller[PATH_MAX], scratch[PATH_MAX];
#define audit_rmdir rmdir
static int enter_workspace(void) {
    const char *dir = getenv("TKM_AUDIT_TMPDIR");
    if (!dir || !*dir) dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = "/tmp";
    if (!getcwd(caller, sizeof(caller))) return 0;
    int n = snprintf(scratch, sizeof(scratch), "%s/tkm-audit-XXXXXX", dir);
    if (n <= 0 || (size_t)n >= sizeof(scratch) || !mkdtemp(scratch)) return 0;
    if (chdir(scratch) == 0) return 1;
    rmdir(scratch);
    return 0;
}
static int restore_caller(void) { return chdir(caller) == 0; }
static int drop_workspace(void) { return rmdir(scratch) == 0; }
static int set_option(const char *key, const char *value) { return !setenv(key, value, 1); }
#endif

static int workspace_active, no_cache;

/* L1.15 is the only case that requires caching even under TKM_NO_CACHE.
   Never clear the caller's cache, or another case's warmed artifacts. */
int tkm_audit_cache_probe(int probe) {
    return workspace_active &&
           set_option("TKM_CACHE_DIR", probe ? "probe-cache" : "run-cache") &&
           set_option("TKM_NO_CACHE", !probe && no_cache ? "1" : "0");
}

static int start_workspace(void) {
    const char *value = getenv("TKM_NO_CACHE");
    no_cache = value && (!strcmp(value, "1") || !strcmp(value, "true") || !strcmp(value, "TRUE"));
    workspace_active = enter_workspace();
    if (!workspace_active || !tkm_audit_cache_probe(0)) return 0;

    /* Deterministic cleanup fault for the CLI tests. Only write inside our
       new directory. Keep this independent of a failed case fixture. */
    const char *fault = getenv("TKM_AUDIT_FAIL_CLEANUP");
    if (fault && !strcmp(fault, "1")) {
        FILE *marker = fopen("cleanup-probe", "wbx");
        if (!marker || fclose(marker)) return 0;
    }
    return 1;
}

/* Return -1 when relative report paths cannot be resolved safely,
   0 for leftover files, and 1 on success. */
static int finish_workspace(void) {
    if (!workspace_active) return 1;
    workspace_active = 0;
    /* Only remove recognized artifacts under the two private cache paths.
       Unexpected contents must never cause recursive deletion. */
    const char *dirs[] = {"probe-cache", "run-cache"};
    for (size_t i = 0; i < ARRAY_LEN(dirs); ++i) {
#ifdef _WIN32
        DWORD attrs = GetFileAttributesA(dirs[i]);
        if (attrs == INVALID_FILE_ATTRIBUTES || !(attrs & FILE_ATTRIBUTE_DIRECTORY) ||
            (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
#else
        struct stat st;
        if (lstat(dirs[i], &st) || !S_ISDIR(st.st_mode)) continue;
#endif
        tkm_nvrtc_cache_clear(dirs[i]);
        if (audit_rmdir(dirs[i]) && errno != ENOENT)
            fprintf(stderr, "[Audit workspace] Cannot remove %s\n", dirs[i]);
    }
    if (!restore_caller()) {
        fprintf(stderr, "[Audit workspace] Cannot restore original working directory\n");
        return -1;
    }
    if (!drop_workspace()) {
#ifdef _WIN32
        fprintf(stderr, "[Audit workspace] Unremoved fixtures in %ls\n", scratch);
#else
        fprintf(stderr, "[Audit workspace] Unremoved fixtures in %s\n", scratch);
#endif
        return 0;
    }
    return 1;
}
