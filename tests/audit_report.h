// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Included once by audit_main.c. Only the serial runner records outcomes.
#include <stdarg.h>

typedef struct {
    const char *id, *parent, *status;
    char command[320], detail[768], skips[512], shape[96], dtype[16];
    const char *spill_id, *spill_dtype;
    int channels, spill_sm, module_count;
    long stores, loads;
    unsigned seed, requested, verified, reused;
    int has_seed, mixed_inputs, failures;
    double ms, stage[STAGE_COUNT];
    unsigned samples[STAGE_COUNT];
} Outcome;

static Outcome outcomes[ARRAY_LEN(registry)];
static size_t recorded;
static Outcome *active;
static double started;
static const char *format, *destination, *run_suite;
static int primary_sm;
static int strict_mode, require_complete, finished, run_verbose;
static const char *const stages[STAGE_COUNT] = {"compile", "gpu", "cpu_ref", "io"};

double tkm_audit_start_stage(void) {
    return destination && active ? tkm_audit_now_ms() : -1.0;
}

void tkm_audit_elapsed(AuditStage stage, double start) {
    if (start < 0 || !active) return;
    active->stage[stage] += tkm_audit_now_ms() - start;
    ++active->samples[stage];
}

void tkm_audit_problem(const char *fmt, ...) {
    if (!active || active->detail[0]) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(active->detail, sizeof(active->detail), fmt, args);
    va_end(args);
}

TkmRuntime *tkm_audit_timed_compile(const char *dsl, int batch, int peephole,
                                    int fusion, int training, int strict) {
    double start = tkm_audit_start_stage();
    TkmRuntime *rt = (tkm_audit_compile_dsl)(dsl, batch, peephole, fusion, training, strict);
    tkm_audit_elapsed(STAGE_COMPILE, start);
    return rt;
}

int tkm_audit_timed_exec(TkmRuntime *rt, const float *x, const uint8_t *labels,
                         const float *dy, int frozen, uint32_t seed, float *loss) {
    if (active && rt && !active->detail[0]) {
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        if (frozen && g && g->num_nodes && g->nodes) {
            const char *dtype = g->compute_dtype == TKM_DTYPE_BF16 ? "bf16" : "fp16";
            char shape[sizeof(active->shape)];
            snprintf(shape, sizeof(shape), "%dx%dx%dx%d", g->batch_size,
                     g->nodes[0].H, g->nodes[0].W, g->nodes[0].C);
            if (active->has_seed && (seed != active->seed || strcmp(shape, active->shape) ||
                                     strcmp(dtype, active->dtype))) active->mixed_inputs = 1;
            active->has_seed = 1;
            active->seed = seed;
            snprintf(active->shape, sizeof(active->shape), "%s", shape);
            snprintf(active->dtype, sizeof(active->dtype), "%s", dtype);
        } else {
            active->mixed_inputs = 1;
            active->has_seed = 0;
        }
    }
    double start = tkm_audit_start_stage();
    int ok = (tkm_audit_exec_fwd_bwd_only)(rt, x, labels, dy, frozen, seed, loss);
    tkm_audit_elapsed(STAGE_GPU, start);
    return ok;
}

void tkm_audit_mismatch(const char *op, const char *tensor, const TkmDiffStats *stats) {
    tkm_audit_problem("%s %s[%zu] expected=%.17g actual=%.17g%s", op, tensor,
                      stats->worst_idx, stats->worst_ref, stats->worst_got,
                      stats->has_nan_or_inf ? " (non-finite)" : "");
}

static void record_skip(const char *part, const char *reason) {
    if (!active) return;
    size_t n = strlen(active->skips);
    snprintf(active->skips + n, sizeof(active->skips) - n, "%s%s (%s)", n ? "; " : "", part, reason);
}

static void make_command(const char *id) {
    snprintf(active->command, sizeof(active->command),
             "tkm_audit --case %s %s%s%s%s%s%s%s --jobs %d --compile-memory-mb %d", id,
             g_gpu ? "--require-gpu" : "--headless", run_suite ? " " : "", run_suite ? run_suite : "",
             strict_mode ? " --strict-ieee" : "", g_all_archs ? " --all-archs" : "",
             require_complete ? " --fail-on-skip" : "", run_verbose ? " --verbose" : "", tkm_audit_jobs(), tkm_audit_compile_mb());
}

void tkm_audit_replay_part(TkmAuditPart key) {
    if (active && !active->detail[0] && key != PART_ROOT) make_command(parts[key].id);
}

/* The verifier decides the result. Decode its diagnostic only for presentation.
   Always retain the original message on errors, even if its format changes. */
void tkm_audit_spill(TkmAuditPart key, int channels, const char *dtype, const char *error) {
    if (!active || active->spill_id) return;
    active->spill_id = key == PART_ROOT ? active->id : parts[key].id;
    active->spill_dtype = dtype;
    active->channels = channels;
    const char *bytes = strstr(error, "register spill: ");
    if (!bytes || sscanf(error, "SPILL sm_%d", &active->spill_sm) != 1 ||
        sscanf(bytes, "register spill: %ld bytes spill stores, %ld bytes spill loads",
               &active->stores, &active->loads) != 2) active->spill_sm = 0;
    tkm_audit_replay_part(key);
}

static void begin_case(const AuditCase *test) {
    active = &outcomes[recorded++];
    active->id = test->id;
    active->parent = test->parent;
    make_command(test->id);
    started = tkm_audit_now_ms();
}

static void end_case(const char *status, int fails, double elapsed) {
    active->status = status;
    active->failures = fails;
    active->ms = elapsed;
    /* A successful aggregate can cover many shapes. Do not label it with
       the last one, or guess which input caused an uninstrumented error. */
    if (!active->has_seed || (active->mixed_inputs && !active->detail[0])) {
        active->has_seed = 0;
        active->shape[0] = active->dtype[0] = 0;
    }
    if (fails || strcmp(status, "PASS")) {
        if (fails && !active->detail[0]) tkm_audit_problem("See audit diagnostics for %s", active->id);
        if (active->detail[0]) fprintf(stderr, "[Audit detail] %s\n", active->detail);
        if (active->has_seed)
            fprintf(stderr, "[Audit input] seed=0x%08X shape=%s dtype=%s\n",
                    active->seed, active->shape, active->dtype);
        printf("  [Reproduce] %s\n", active->command);
    }
    active = NULL;
}

/* Report strings are identifiers and diagnostics, including compiler text.
   Keep non-ASCII bytes from a platform code page out of UTF-8 output. */
static void escaped(FILE *out, const char *s, int xml) {
    if (!s || !*s) {
        if (!xml) fputs("null", out);
        return;
    }
    if (!xml) fputc('"', out);
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (xml && c == '<') fputs("&lt;", out);
        else if (xml && c == '>') fputs("&gt;", out);
        else if (xml && c == '&') fputs("&amp;", out);
        else if (xml && c == '"') fputs("&quot;", out);
        else if (!xml && (c == '"' || c == '\\')) fprintf(out, "\\%c", c);
        else if (!xml && c < 32) fprintf(out, "\\u%04x", (unsigned)c);
        else fputc(c < 32 || c >= 127 ? '?' : c, out);
    }
    if (!xml) fputc('"', out);
}

void tkm_audit_record_compilations(unsigned requested, unsigned verified, unsigned reused) {
    TKM_AUDIT_REQUIRE(active);
    active->requested += requested;
    active->verified += verified;
    active->reused += reused;
}

/* One L1.25 batch per pass. Keep the result after the worker and source
   buffers go out of scope. The next pass writes its own report. */
static struct {
    TkmAuditPart part;
    int channels, bf16;
    int sms[TKM_AUDIT_TARGET_LIMIT];
} matrix[80]; /* 8 channel counts x 5 templates x 2 dtypes */
static int nvrtc_major, nvrtc_minor;

void tkm_audit_record_targets(const TkmCompileJob *jobs, int count, int major, int minor) {
    if (!destination) return;
    TKM_AUDIT_REQUIRE(active && count > 0 && (size_t)count <= ARRAY_LEN(matrix));
    nvrtc_major = major;
    nvrtc_minor = minor;
    for (int i = 0; i < count; ++i) {
        TKM_AUDIT_REQUIRE(jobs[i].ok && jobs[i].covered_sms[0]);
        matrix[i].part = jobs[i].part;
        matrix[i].channels = jobs[i].channels;
        matrix[i].bf16 = jobs[i].is_bf16;
        memcpy(matrix[i].sms, jobs[i].covered_sms, sizeof(matrix[i].sms));
    }
    active->module_count = count;
}

static void json_matrix(FILE *out, int count) {
    fprintf(out, ",\"zero_spill\":{\"nvrtc\":\"%d.%d\",\"all_archs\":%s,\"modules\":[",
            nvrtc_major, nvrtc_minor, g_all_archs ? "true" : "false");
    for (int i = 0; i < count; ++i) {
        fprintf(out, "%s{\"id\":\"%s\",\"channels\":%d,\"dtype\":\"%s\",\"sms\":[",
                i ? "," : "", parts[matrix[i].part].id, matrix[i].channels, matrix[i].bf16 ? "bf16" : "fp16");
        for (size_t j = 0; j < ARRAY_LEN(matrix[i].sms) && matrix[i].sms[j]; ++j)
            fprintf(out, "%s%d", j ? "," : "", matrix[i].sms[j]);
        fputs("]}", out);
    }
    fputs("]}", out);
}

static void json_case(FILE *out, const Outcome *r) {
    fputs("{\"type\":\"case\",\"id\":", out);
    escaped(out, r->id, 0);
    fputs(",\"parent_id\":", out);
    escaped(out, r->parent, 0);
    if (r->module_count) json_matrix(out, r->module_count);
    if (r->requested)
        fprintf(out, ",\"nvrtc\":{\"requested\":%u,\"verified\":%u,\"reused\":%u}",
                r->requested, r->verified, r->reused);
    fprintf(out, ",\"status\":\"%s\",\"failures\":%d,\"mode\":\"%s\",\"strict_ieee\":%s,"
                 "\"elapsed_ms\":%.6f,\"stage_wall_ms\":{",
            r->status, r->failures, g_gpu ? "gpu" : "headless",
            strict_mode ? "true" : "false", r->ms);
    double remaining = r->ms;
    for (int i = 0; i < STAGE_COUNT; ++i) {
        fprintf(out, "\"%s\":", stages[i]);
        if (r->samples[i]) fprintf(out, "%.6f,", r->stage[i]);
        else fputs("null,", out);
        remaining -= r->stage[i];
    }
    fprintf(out, "\"unattributed\":%.6f},\"seed\":", remaining > 0 ? remaining : 0.0);
    if (r->has_seed) fprintf(out, "%u", r->seed);
    else fputs("null", out);
    fputs(",\"primary_sm\":", out);
    if (primary_sm) fprintf(out, "%d", primary_sm);
    else fputs("null", out);
    fputs(",\"shape\":", out);
    escaped(out, r->shape, 0);
    fputs(",\"dtype\":", out);
    escaped(out, r->dtype, 0);
    fputs(",\"spill\":", out);
    if (!r->spill_id) fputs("null", out);
    else {
        fputs("{\"case\":", out);
        escaped(out, r->spill_id, 0);
        fprintf(out, ",\"negative_control\":%s", r->channels ? "false" : "true");
        if (r->channels) {
            fprintf(out, ",\"channels\":%d,\"dtype\":", r->channels);
            escaped(out, r->spill_dtype, 0);
        }
        if (r->spill_sm)
            fprintf(out, ",\"target_sm\":%d,\"store_bytes\":%ld,\"load_bytes\":%ld",
                    r->spill_sm, r->stores, r->loads);
        fputc('}', out);
    }
    fputs(",\"detail\":", out);
    escaped(out, r->detail, 0);
    fputs(",\"coverage_note\":", out);
    escaped(out, r->skips, 0);
    fputs(",\"reproduce\":", out);
    escaped(out, r->command, 0);
    fputc('}', out);
}

static void json_report(FILE *out, int lines, int passed, int clean) {
    if (!lines) fputs("{\"cases\":[", out);
    for (size_t i = 0; i < recorded; ++i) {
        if (i && !lines) fputc(',', out);
        json_case(out, &outcomes[i]);
        if (lines) fputc('\n', out);
    }
    if (!lines) fputs("],\"summary\":", out);
    fprintf(out, "{\"type\":\"summary\",\"version\":1,\"passed\":%s,"
                 "\"recorded\":%zu,\"partial\":%d,\"skipped\":%d,\"skipped_parts\":%d%s}%s\n",
            passed ? "true" : "false", recorded, g_partial, g_skipped, g_parts_skipped,
            clean ? "" : ",\"cleanup_failed\":true", lines ? "" : "}");
}

static const char *junit_element(const Outcome *r) {
    if (!strcmp(r->status, "ERROR")) return "error";
    if (!strcmp(r->status, "FAIL")) return "failure";
    if (!strcmp(r->status, "PASS")) return NULL;
    return require_complete || !g_cases_run ? "failure" : "skipped";
}

static void junit_report(FILE *out, int clean) {
    size_t tests = (recorded ? recorded : 1) + !clean;
    int errors = (!recorded) + (!clean), failures = 0, skipped = 0;
    for (size_t i = 0; i < recorded; ++i) {
        const char *tag = junit_element(&outcomes[i]);
        if (!tag) continue;
        if (!strcmp(tag, "error")) ++errors;
        else if (!strcmp(tag, "failure")) ++failures;
        else ++skipped;
    }
    fprintf(out, "<testsuite name=\"tkm_audit\" tests=\"%zu\" errors=\"%d\" failures=\"%d\" skipped=\"%d\">\n",
            tests, errors, failures, skipped);
    if (!recorded)
        fputs("<testcase name=\"audit\"><error message=\"No cases executed\"/></testcase>\n", out);
    for (size_t i = 0; i < recorded; ++i) {
        const Outcome *r = &outcomes[i];
        const char *tag = junit_element(r);
        fputs("<testcase classname=\"tkm_audit\" name=\"", out);
        escaped(out, r->id, 1);
        fprintf(out, "\" time=\"%.9f\">", r->ms * 0.001);
        if (tag) {
            fprintf(out, "<%s message=\"%s\">", tag, r->status);
            escaped(out, r->detail, 1);
            escaped(out, r->skips, 1);
            fprintf(out, "</%s>", tag);
        }
        fputs("<system-out>", out);
        escaped(out, r->command, 1);
        if (r->has_seed) fprintf(out, "\nseed=%u shape=%s dtype=%s", r->seed, r->shape, r->dtype);
        for (int k = 0; k < STAGE_COUNT; ++k)
            if (r->samples[k]) fprintf(out, "\n%s_wall_ms=%.6f", stages[k], r->stage[k]);
        fputs("</system-out></testcase>\n", out);
    }
    if (!clean)
        fputs("<testcase name=\"audit.workspace_cleanup\">"
              "<error message=\"Workspace cleanup failed\"/></testcase>\n", out);
    fputs("</testsuite>\n", out);
}

static int finish_report(int passed) {
    finished = 1;
    int clean = finish_workspace();
    if (clean < 0) return 0;
    if (!clean) passed = 0;
    if (!destination) return clean;
    FILE *out = fopen(destination, "wbx");
    if (!out) {
        fprintf(stderr, "[Audit report] Cannot create new file '%s'\n", destination);
        return 0;
    }
    if (!strcmp(format, "--junit")) junit_report(out, clean);
    else json_report(out, !strcmp(format, "--jsonl"), passed, clean);
    int ok = !ferror(out);
    if (fclose(out) != 0) ok = 0;
    if (!ok) fprintf(stderr, "[Audit report] Write failed for '%s'\n", destination);
    return ok && clean;
}

/* TKM_AUDIT_REQUIRE and fatal runtime checks can exit inside a case. */
static void interrupted_report(void) {
    if (finished) return;
    if (active) end_case("ERROR", 1, tkm_audit_now_ms() - started);
    finish_report(0);
}
