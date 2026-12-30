/* SPDX-License-Identifier: MPL-2.0-no-copyleft-exception */
/* Test-only scalar oracle for bound CAT_COORD groups. Match the integer
   streams, then evaluate geometry, interpolation and color in double. */
#ifndef TKM_COORD_REF_H
#define TKM_COORD_REF_H

typedef struct {
    TkmRngType type;
    uint32_t seed, index, counter;
    uint64_t state;
} CoordStream;

static uint32_t coord_next(CoordStream *r) {
    if (r->type == RNG_PCG32) {
        uint64_t old = r->state;
        r->state = old * 6364136223846793005ULL + 2ULL * r->index + 1;
        uint32_t x = (uint32_t)((old ^ (old >> 18)) >> 27), rot = (uint32_t)(old >> 59);
        return (x >> rot) | (x << ((32u - rot) & 31u));
    }
    if (r->type == RNG_PHILOX) {
        uint32_t x = r->index, y = r->counter++, k = r->seed;
        for (int i = 0; i < 7; ++i, k += 0x9e3779b9u) {
            uint64_t p = 0xd2511f53ULL * x;
            x = (uint32_t)(p >> 32) ^ y ^ k;
            y = (uint32_t)p;
        }
        return x;
    }
    uint32_t x = (uint32_t)r->state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    r->state = x;
    return x;
}

static CoordStream coord_stream(TkmRngType type, uint32_t seed, uint32_t index) {
    CoordStream r = {type, seed, index, 0, 0};
    if (type == RNG_PCG32) {
        coord_next(&r);
        r.state += seed ^ 0x853c49e6748fea9bULL;
        coord_next(&r);
    } else if (type != RNG_PHILOX) {
        uint32_t x = seed ^ index;
        if (type == RNG_XORSHIFT32) {
            x = seed ^ (index * 0x9e3779b9u + 0x7f4a7c15u);
        } else {
            TKM_AUDIT_REQUIRE(type == RNG_WANG_XORSHIFT32);
            x = (~x) + (x << 18);
            x ^= x >> 31;
            x *= 21u;
            x ^= x >> 11;
            x *= 65u;
            x ^= x >> 22;
        }
        r.state = x ? x : 1;
    }
    return r;
}

static double coord_u(CoordStream *r) { return (coord_next(r) >> 8) / 16777216.0; }
static double coord_limit(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

static int coord_reflect(int i, int size) {
    i = abs(i);
    if (i >= size) i = 2 * (size - 1) - i;
    return i < 0 ? 0 : i;
}

static double coord_sample(const double *image, const PlasmaGroup *pg,
                           double x, double y, int c, int reflect) {
    int x0 = (int)floor(x), y0 = (int)floor(y);
    double sum = 0, norm = 0;
    for (int v = y0; v <= y0 + 1; ++v) {
        for (int u = x0; u <= x0 + 1; ++u) {
            int col = reflect ? coord_reflect(u, pg->W) : u;
            int row = reflect ? coord_reflect(v, pg->H) : v;
            if (col < 0 || col >= pg->W || row < 0 || row >= pg->H) continue;
            double w = (1 - fabs(x - u)) * (1 - fabs(y - v));
            sum += w * image[(row * pg->W + col) * pg->C + c];
            norm += w;
        }
    }
    /* At a partial edge only the in-bounds samples contribute. */
    return norm > 0 ? sum / norm : 0;
}

static void coord_map(const TkmNode *n, CoordStream r, double *x, double *y) {
    const double pi = 3.141592653589793, a = n->fval;
    double cx = (n->W - 1) / 2.0, cy = (n->H - 1) / 2.0;
    double dx = *x - cx, dy = *y - cy;
    switch (n->op) {
    case OP_RAND_SHIFT: {
        int radius = (int)a, span = 2 * radius + 1;
        *x += radius - (int)(coord_next(&r) % span);
        *y += radius - (int)(coord_next(&r) % span);
        break;
    }
    case OP_RAND_ROTATE:
        if (coord_next(&r) & 1u) {
            double angle = (2 * coord_u(&r) - 1) * a * pi / 180;
            *x = cx + dx * cos(angle) + dy * sin(angle);
            *y = cy + dy * cos(angle) - dx * sin(angle);
        }
        break;
    case OP_RAND_SCALE:
        if (coord_next(&r) & 1u) {
            double scale = 1 + (2 * coord_u(&r) - 1) * a;
            *x = cx + dx / scale;
            *y = cy + dy / scale;
        }
        break;
    case OP_RAND_FLIPX:
        if (coord_u(&r) < a) *x = cx - dx;
        break;
    case OP_RAND_FLIPY:
        if (coord_u(&r) < a) *y = cy - dy;
        break;
    case OP_RAND_ELASTIC:
        if (coord_next(&r) & 1u) {
            double w = pi / fmax(1, 2 * n->fval2), p[6];
            for (int i = 0; i < 6; ++i) p[i] = 2 * pi * coord_u(&r);
            double u = *x * w, v = *y * w;
            *x += a * (.7 * sin(u+p[0]) * cos(v+p[1]) + .3 * sin(1.73205*u+p[4]));
            *y += a * (.7 * cos(u+p[2]) * sin(v+p[3]) + .3 * cos(1.73205*v+p[5]));
        }
        break;
    default: TKM_AUDIT_REQUIRE(0 && "unsupported coordinate mapping");
    }
}

static void coord_apply(const TkmNode *n, CoordStream r, double *pixel,
                        int x, int y, uint32_t seed, uint32_t offset) {
    double a = n->fval, tau = 6.283185307179586;
    int gate = 1, channels = n->C;
    switch (n->op) {
    case OP_RAND_NOISE:
    case OP_RAND_SOLARIZE: gate = coord_next(&r) & 1u; break;
    case OP_RAND_CUTOUT:
    case OP_RAND_ERASING: {
        int u = (int)(coord_next(&r) % n->W);
        int v = (int)(coord_next(&r) % n->H);
        if (abs(x-u) > (int)(a/2) || abs(y-v) > (int)(a/2)) return;
        if (n->op == OP_RAND_ERASING) gate = coord_next(&r) & 1u;
        break;
    }
    case OP_RAND_GRAYSCALE: gate = coord_u(&r) < a; break;
    default: break;
    }
    if (!gate) return;
    double rgb[3] = {0}, luma = 0;
    if (channels == 3) {
        memcpy(rgb, pixel, sizeof(rgb));
        luma = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2];
    }
    for (int c = 0; c < channels; ++c) {
        double z = pixel[c];
        CoordStream pix = coord_stream(n->rng_type, seed ^ (n->id * 31337u + 7), offset + c);
        CoordStream img = r;
        switch (n->op) {
        case OP_RAND_NOISE: {
            double mag = sqrt(-2 * log(coord_u(&pix) + 1e-7));
            z += a * mag * cos(tau * coord_u(&pix));
            break;
        }
        case OP_RAND_ERASING: z = coord_u(&pix); break;
        case OP_RAND_CUTOUT: z = 0; break;
        case OP_RAND_SOLARIZE: if (z > a) z = 1 - z; break;
        case OP_RAND_BRIGHTNESS: z += a * (2 * coord_u(&img) - 1); break;
        case OP_RAND_CONTRAST: z += (z - .5) * a * (2 * coord_u(&img) - 1); break;
        case OP_RAND_CHANNEL_SCALE: z *= 1 + a * (2 * coord_u(&r) - 1); break;
        case OP_RAND_GRAYSCALE: z = luma; break;
        case OP_RAND_SATURATION: z += (z - luma) * a * (2 * coord_u(&img) - 1); break;
        case OP_RAND_HUE: {
            double t = a * tau * (2 * coord_u(&img) - 1);
            double mean = (rgb[0] + rgb[1] + rgb[2]) / 3;
            z = mean + cos(t) * (z - mean)
                + sin(t) * (rgb[(c+2)%3] - rgb[(c+1)%3]) / sqrt(3);
            break;
        }
        default: TKM_AUDIT_REQUIRE(0 && "unsupported pixel operation");
        }
        pixel[c] = coord_limit(z);
    }
}

static void coord_forward(TkmCpuRef *ref, const TkmNode *node, int is_eval) {
    const TkmGraph *g = ref->graph;
    TKM_AUDIT_REQUIRE(node->plasma_grp >= 0 && node->plasma_grp < g->num_groups);
    const PlasmaGroup *pg = &g->groups[node->plasma_grp];
    TKM_AUDIT_REQUIRE(pg->is_coord_group);
    if (pg->out_node_id != node->id) return;
    int size = pg->H * pg->W * pg->C;
    const double *in = ref->acts[pg->anchor_id];
    double *out = ref->acts[node->id];
    if (is_eval) {
        memcpy(out, in, (size_t)g->batch_size * size * sizeof(double));
        return;
    }
    int first_pixel = pg->count, reflect = 0;
    for (int j = 0; j < pg->count; ++j) {
        const TkmNode *n = &g->nodes[pg->node_ids[j]];
        const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
        TKM_AUDIT_REQUIRE(spec && (!(spec->res_flags & RES_AUG_COLOR) || pg->C == 3));
        if (spec->res_flags & (RES_AUG_PIXEL | RES_AUG_COLOR)) {
            if (first_pixel == pg->count) first_pixel = j;
        } else {
            TKM_AUDIT_REQUIRE(first_pixel == pg->count);
            if (n->op == OP_BORDER_REFLECT) reflect = 1;
        }
    }
    for (int b = 0; b < g->batch_size; ++b) {
        CoordStream streams[TKM_MAX_GROUP_OPS];
        for (int j = 0; j < pg->count; ++j) {
            const TkmNode *n = &g->nodes[pg->node_ids[j]];
            streams[j] = coord_stream(n->rng_type, ref->coord_seed ^ (19937u * n->id + 1), b);
        }
        for (int y = 0; y < pg->H; ++y) {
            for (int x = 0; x < pg->W; ++x) {
                double u = x, v = y;
                for (int j = 0; j < first_pixel; ++j) {
                    const TkmNode *n = &g->nodes[pg->node_ids[j]];
                    if (n->op != OP_BORDER_REFLECT) coord_map(n, streams[j], &u, &v);
                }
                int offset = b * size + (y * pg->W + x) * pg->C;
                for (int c = 0; c < pg->C; ++c)
                    out[offset+c] = coord_sample(in + b * size, pg, u, v, c, reflect);
                for (int j = first_pixel; j < pg->count; ++j)
                    coord_apply(&g->nodes[pg->node_ids[j]], streams[j], out + offset,
                                x, y, ref->coord_seed, (uint32_t)offset);
            }
        }
    }
}
#endif
