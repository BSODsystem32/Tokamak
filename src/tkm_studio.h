// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_studio.h -- Zero-Dependency Pure-C Local Web Studio (HTTP + JSON API)
 */
#ifndef TKM_STUDIO_H
#define TKM_STUDIO_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *host;         /* Bind address; default "127.0.0.1" */
    int         port;         /* Listen port;  default 8080        */
    int         open_browser; /* 1 to auto-launch default browser  */
    const char *token;        /* Optional bearer / X-Tokamak-Token secret (NULL = disabled) */
} TkmStudioConfig;

/* Start the embedded HTTP server (blocks until SIGINT / Ctrl+C). Returns 0 on clean exit. */
int tkm_studio_run(const TkmStudioConfig *cfg);

/* Pure-logic HTTP API dispatcher (exposed for deterministic unit tests without sockets).
 * Returns HTTP status code (200, 400, 401, 404, 405, 413, 500). Caller must free(*out_body). */
int tkm_studio_dispatch_api(const char *method, const char *path,
                            const char *req_body, size_t req_len,
                            const char **out_content_type,
                            char **out_body, size_t *out_len);

/* Extended dispatcher with optional token authentication check on /api/* routes. */
int tkm_studio_dispatch_api_ex(const char *method, const char *path,
                               const char *req_body, size_t req_len,
                               const char *provided_token,
                               const char *expected_token,
                               const char **out_content_type,
                               char **out_body, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* TKM_STUDIO_H */
