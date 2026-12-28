/* Exercise private session bookkeeping without loading a model. */
#include "../ds4.c"
#include <assert.h>

static void test_mistral5_area_patches(void) {
    ds4_mistral5_vision_weights vw = {.patch_size = 2, .std = {1, 1, 1}};
    uint8_t rgb[] = {0,0,0, 50,0,0, 100,0,0, 150,0,0, 200,0,0,
                     0,0,0, 50,0,0, 100,0,0, 150,0,0, 200,0,0};
    ds4_image im = {.width = 5, .height = 2, .rgb = rgb};
    /* INTER_AREA averages 2.5 source pixels per column unless the other axis grows. */
    float *p = m5_vis_patches(&vw, &im, 2, 2);
    assert(fabsf(p[0] * 255 - 40) < 1e-4f && fabsf(p[1] * 255 - 160) < 1e-4f);
    free(p);
    im.height = 1;
    p = m5_vis_patches(&vw, &im, 2, 2);
    assert(fabsf(p[0] * 255 - 30) < 1e-4f && fabsf(p[3] * 255 - 140) < 1e-4f);
    free(p);
    im.width = 3;
    p = m5_vis_patches(&vw, &im, 4, 2);
    assert(fabsf(p[1] * 255 - 100.f / 3) < 1e-4f && fabsf(p[12] * 255 - 200.f / 3) < 1e-4f);
    free(p);

    /* At 1280 -> 1288, OpenCV samples column 639 for output column 644. */
    uint8_t stripe[1280 * 3] = {0};
    stripe[639 * 3] = 255;
    im = (ds4_image){.width = 1280, .height = 1, .rgb = stripe};
    p = m5_vis_patches(&vw, &im, 1288, 2);
    assert(p[(644 / 2) * 12] == 1.f);
    free(p);
}

static void test_vision_prefix(void) {
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->checkpoint_valid = true;
    s->checkpoint.len = 100;
    ds4_vision_span images[2] = {
        {.token_start = 100, .embedding = {.token_count = 10, .fingerprint = {1}}},
        {.token_start = 150, .embedding = {.token_count = 10, .fingerprint = {2}}},
    };
    assert(ds4_session_vision_prefix_matches(s, NULL, 0));
    assert(ds4_session_vision_prefix_matches(s, images, 1));
    assert(!ds4_session_vision_state_matches(s, images, 1));
    images[0].token_start = 99;
    assert(!ds4_session_vision_prefix_matches(s, images, 1));
    ds4_vision_identity old = {.token_start = 50, .token_count = 10, .fingerprint = {1}};
    s->checkpoint_images = &old;
    s->checkpoint_image_count = 1;
    images[0].token_start = 50;
    assert(ds4_session_vision_state_matches(s, images, 1));
    assert(ds4_session_vision_prefix_matches(s, images, 2));
    assert(!ds4_session_vision_state_matches(s, images, 2));
    assert(!ds4_session_vision_prefix_matches(s, NULL, 0));
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].token_start++;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    images[0].token_start--;
    images[0].token_start = 7;
    assert(ds4_session_rebase_vision_state(s, images, 1));
    assert(images[0].token_start == 50);
    images[0].token_start = 7;
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 7);
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_rebase_vision_state(s, images, 1));
    assert(images[0].token_start == 7);
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].embedding.token_count++;
    assert(!ds4_session_rebase_vision_state(s, images, 1));
    images[0].embedding.token_count--;
    images[0].token_start = 50;
    images[1].token_start = 99;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    ds4_vision_identity pair[2] = {
        {.token_start = 50, .token_count = 10, .fingerprint = {1}},
        {.token_start = 70, .token_count = 10, .fingerprint = {2}},
    };
    s->checkpoint_images = pair;
    s->checkpoint_image_count = 2;
    images[0].token_start = 7;
    images[1].token_start = 8;
    images[1].embedding.fingerprint[31] ^= 1;
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 7 && images[1].token_start == 8);
    images[1].embedding.fingerprint[31] ^= 1;
    assert(ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 50 && images[1].token_start == 70);
    assert(ds4_session_vision_state_matches(s, images, 2));
    ds4_vision_span swapped[2] = {images[1], images[0]};
    assert(!ds4_session_rebase_vision_state(s, swapped, 2));
    assert(!ds4_session_vision_prefix_matches(s, swapped, 2));
    s->checkpoint_valid = false;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    free(s);
}

/* Fingerprint-prefix reuse: positions may differ (hidden reasoning shifts them
 * and rebase repairs them), appended images are allowed, but a fingerprint or
 * row-count change is never reusable.  This predicate gates the server's live
 * reuse probe, so a mismatch must never look reusable. */
static void test_vision_fingerprint_prefix(void) {
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->checkpoint_valid = true;
    s->checkpoint.len = 100;
    ds4_vision_identity ckpt = {.token_start = 50, .token_count = 10,
                                .fingerprint = {1}};
    s->checkpoint_images = &ckpt;
    s->checkpoint_image_count = 1;

    ds4_vision_span images[2] = {
        {.token_start = 50, .embedding = {.token_count = 10, .fingerprint = {1}}},
        {.token_start = 90, .embedding = {.token_count = 10, .fingerprint = {2}}},
    };
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    /* Appended image: allowed, as long as the historical one still matches. */
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    /* Shifted historical position (rebase's job), same identity: still reusable. */
    images[0].token_start = 7;
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    /* Different pixels: never reusable. */
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    /* Different row count is a different image to the model. */
    images[0].embedding.token_count++;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    images[0].embedding.token_count--;
    /* Dropping the historical image (or any image) is not a prefix extension. */
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, NULL, 0));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images + 1, 1));
    /* A text-only request cannot reuse an image-conditioned checkpoint. */
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 0));
    /* Invalid checkpoints never match. */
    s->checkpoint_valid = false;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    assert(!ds4_session_vision_fingerprint_prefix_matches(NULL, images, 2));
    free(s);
}

static void test_rewind(void) {
    ds4_engine e = { .backend = DS4_BACKEND_CPU };
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 1024;
    for (int i = 0; i < 260; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = true;
    s->checkpoint_images = calloc(1, sizeof(*s->checkpoint_images));
    assert(s->checkpoint_images);
    s->checkpoint_image_count = 1;
    ds4_vision_identity *images = s->checkpoint_images;

    ds4_session_rewind(s, 260);
    assert(s->checkpoint_valid && s->mtp_draft_valid);
    ds4_session_rewind(s, 300);
    assert(s->checkpoint.len == 260 && s->checkpoint_valid);
    const int boundaries[] = {259, 256, 255, 128, 127, 4, 3, 0};
    for (size_t i = 0; i < sizeof(boundaries) / sizeof(*boundaries); i++) {
        s->checkpoint_valid = true;
        ds4_session_rewind(s, boundaries[i]);
        assert(s->checkpoint.len == boundaries[i]);
        assert(!s->checkpoint_valid && !s->mtp_draft_valid);
        assert(s->checkpoint_images == images && s->checkpoint_image_count == 1);
        assert(ds4_session_common_prefix(s, &s->checkpoint) == 0);
        assert(ds4_session_argmax(s) == -1);
        assert(ds4_session_argmax_excluding(s, 1) == -1);
        assert(ds4_session_argmax_ignoring_eos(s, DS4_THINK_NONE) == -1);
        uint64_t rng = 1;
        assert(ds4_session_sample(s, 1, 0, 1, 0, &rng) == -1);
        char err[256] = "";
        int accepted[2];
        assert(ds4_session_eval(s, 1, err, sizeof(err)) != 0);
        assert(strstr(err, "synchronized checkpoint"));
        assert(ds4_session_eval_speculative(s, 1, 2, -1, 1, 0, 1, 0,
                    &rng, accepted, 2, err, sizeof(err)) == -1);
    }
    ds4_session_rewind(s, -1);
    ds4_session_rewind(NULL, 0);
    ds4_session_free(s);
}

static void test_payload_tokens(void) {
    FILE *fp = tmpfile();
    assert(fp);
    char err[256] = "";
    const uint32_t ids[] = {71, 19, 900, 4};
    for (size_t i = 0; i < 4; i++)
        assert(payload_write_u32(fp, ids[i], err, sizeof(err)) == 0);
    /* Opaque cache bytes are skipped, but the caller's trailer stays unread. */
    for (int i = 0; i < 65539; i++) assert(fputc('x', fp) != EOF);
    const long end = ftell(fp);
    assert(fputs("TRAILER", fp) >= 0);
    rewind(fp);
    ds4_tokens tokens = {0};
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) == 0);
    assert(tokens.len == 4);
    for (int i = 0; i < 4; i++) assert(tokens.v[i] == (int)ids[i]);
    assert(ftell(fp) == end && fgetc(fp) == 'T');
    ds4_tokens_free(&tokens);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, 15,
                                           &tokens, err, sizeof(err)) != 0);
    assert(ftell(fp) == 0 && tokens.len == 0);
    assert(payload_read_tokens_for_rebuild(fp, 0, end,
                                           &tokens, err, sizeof(err)) != 0);
    rewind(fp);
    assert(payload_write_u32(fp, DS4_N_VOCAB, err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) != 0);
    assert(tokens.len == 0);
    rewind(fp);
    assert(payload_write_u32(fp, ids[0], err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end + 8,
                                           &tokens, err, sizeof(err)) != 0);
    ds4_tokens_free(&tokens);
    fclose(fp);
}

/* A tool call can finish on the first token of an accepted Mistral pair.
 * The following tool result must extend that checkpoint directly. */
static void test_m5_mtp_rewind(void) {
    const ds4_shape shape = g_ds4_shape;
    const ds4_mistral5_cfg cfg = g_ds4_m5;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    g_ds4_shape.n_nextn_predict = 1;
    g_ds4_m5 = (ds4_mistral5_cfg){
        .n_blocks = 2, .block = {{.mixer = 'M'}, {.mixer = '*'}},
        .gdp_v_head = 1, .gdp_qk_head = 1, .gdp_qk_head_dim = 2,
        .gdp_v_head_dim = 2, .gdp_num_householder = 2, .gdp_conv_kernel = 3,
    };
    ds4_engine e = {.backend = DS4_BACKEND_CPU};
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 16;
    s->logits = xcalloc(DS4_N_VOCAB, sizeof(float));
    s->m5_verify_logits = xcalloc(2 * DS4_N_VOCAB, sizeof(float));
    s->m5_state_ready = true;
    mistral5_ref_state *st = &s->m5_state;
    mistral5_ref_state_init(st, s->ctx_size);
    for (int i = 0; i < 9; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;
    s->m5_rewind_end = 9;
    s->m5_rewind_mtp_pos = 2;
    st->mtp_pos = 3;
    st->last_h_prev[0] = 4;
    st->snap_gdp_state[0][0] = 5;
    st->snap_gdp_k_hist[0][0] = 6;
    s->m5_verify_logits[11] = 7;
    s->logits[12] = 8;
    assert(!ds4_session_rewind_speculative(s, 7));
    assert(ds4_session_pos(s) == 9 && ds4_session_argmax(s) == 12);
    ds4_session_rewind(s, 8);
    assert(ds4_session_common_prefix(s, &s->checkpoint) == 8);
    assert(st->mtp_pos == 2 && st->last_h[0] == 4);
    assert(st->gdp_state[0][0] == 5 && st->gdp_k_hist[0][0] == 6);
    assert(ds4_session_argmax(s) == 11);
    ds4_session_snapshot snap = {0};
    char err[192] = {0};
    st->kv_v[1][0] = 9;
    assert(!ds4_session_save_snapshot(s, &snap, err, sizeof(err)));
    st->kv_v[1][0] = 0;
    st->gdp_state[0][0] = 0;
    st->last_h_valid = true;
    s->logits[11] = 0;
    assert(!ds4_session_load_snapshot(s, &snap, err, sizeof(err)));
    assert(st->kv_v[1][0] == 9 && st->gdp_state[0][0] == 5);
    assert(!st->last_h_valid && st->mtp_pos == 0 && ds4_session_argmax(s) == 11);
    ds4_session_snapshot_free(&snap);
    /* A replacement at the same position must not revive the old pair. */
    ds4_tokens_push(&s->checkpoint, 13);
    assert(!ds4_session_rewind_speculative(s, 8));
    ds4_session_rewind(s, 8);
    assert(!ds4_session_checkpoint_valid(s));
    ds4_session_free(s);
    g_ds4_m5 = cfg;
    g_ds4_shape = shape;
}

#ifndef DS4_NO_GPU
/* Greedy verification normally keeps both score rows on the device. */
static void test_m5_greedy_scores(void) {
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    assert(ds4_gpu_init());
    ds4_engine e = {.backend = DS4_BACKEND_METAL};
    ds4_session *s = xcalloc(1, sizeof(*s));
    s->engine = &e;
    s->ctx_size = 16;
    const size_t bytes = DS4_N_VOCAB * sizeof(float);
    s->logits = xcalloc(1, bytes);
    s->sample_probs = xcalloc(1, bytes);
    s->m5_graph_ready = true;
    s->m5_graph.logits = ds4_gpu_tensor_alloc(2 * bytes);
    float *scores = xcalloc(2, bytes);
    scores[11] = 100;
    scores[DS4_N_VOCAB + 12] = 100;
    assert(ds4_gpu_tensor_write(s->m5_graph.logits, 0, scores, 2 * bytes));
    ds4_tokens_push(&s->checkpoint, 1);
    ds4_tokens_push(&s->checkpoint, 2);
    s->checkpoint_valid = true;
    s->m5_graph.pos = s->m5_graph.mtp_h_rows = 2;
    s->m5_graph.ctx_cap = s->m5_graph.kv_rows = s->ctx_size; /* nothing to grow in this child's sync */
    s->m5_argmax_valid = true;
    s->m5_argmax_tok = 12;
    s->m5_rewind_end = 2;
    s->m5_rewind_gpu = true;
    uint64_t rng = 42;
    assert(ds4_session_sample(s, 0, 0, 1, 0, &rng) == 12);
    assert(ds4_session_sample(s, 1, 1, 1, 0, &rng) == 12);
    assert(ds4_session_rewind_speculative(s, 1));
    assert(ds4_session_argmax(s) == 11);

    /* A sync with no new tokens must not expose stale host scores. */
    s->logits[11] = 0;
    s->m5_argmax_valid = true;
    s->m5_argmax_tok = 11;
    char err[128];
    assert(!ds4_session_sync(s, &s->checkpoint, err, sizeof(err)));
    assert(ds4_session_argmax(s) == 11);
    assert(ds4_session_copy_logits(s, scores, DS4_N_VOCAB) == (int)DS4_N_VOCAB);
    assert(scores[11] == 100);
    free(scores);
    ds4_session_free(s);
    ds4_gpu_cleanup();
    g_ds4_shape = saved;
}
/* Decode read-ahead: a guess may only take a slot nobody needs, a right one is
 * used once it is read and a wrong or failed one never becomes a hit. */
static void test_m5_read_ahead(void) {
    enum { SLOTS = 32, UP = 64, DOWN = 32, NE = 16, K = 4 };
    const ds4_shape saved = g_ds4_shape;
    const ds4_mistral5_cfg cfg = g_ds4_m5;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    g_ds4_m5.router_bias_logit = true;
    assert(DS4_N_EXPERT == NE && DS4_N_EXPERT_USED == K && ds4_gpu_init());

    /* One layer on disk: every byte of expert e's up is e, of its down 100 + e. */
    uint8_t disk[NE * (UP + DOWN)];
    for (int e = 0; e < NE; e++) {
        memset(disk + e * UP, e, UP);
        memset(disk + NE * UP + e * DOWN, 100 + e, DOWN);
    }
    FILE *f = tmpfile();
    assert(f && fwrite(disk, 1, sizeof(disk), f) == sizeof(disk) && fflush(f) == 0);
    float bias[NE] = {0};
    const ds4_model m = {.map = (const uint8_t *)bias, .size = sizeof(bias)};
    ds4_tensor up = {.abs_offset = 0}, down = {.abs_offset = NE * UP};
    ds4_tensor probs_b = {.type = DS4_TENSOR_F32};
    const ds4_layer_weights l = {.ffn_up_exps = &up, .ffn_down_exps = &down, .ffn_exp_probs_b = &probs_b};

    ds4_m5_gpu_graph g = {.ssd_streaming = true, .ssd_direct_ptr = true, .ssd_direct_fd = -1,
        .ssd_fd = fileno(f), .ssd_n_slots = SLOTS, .ssd_free_next = SLOTS, .ssd_clock = 5,
        .ssd_up_exp_bytes = UP, .ssd_dn_exp_bytes = DOWN, .ssd_lru_head = -1, .ssd_lru_tail = -1};
    g.ssd_up_pool = ds4_gpu_tensor_alloc(SLOTS * UP);
    g.ssd_dn_pool = ds4_gpu_tensor_alloc(SLOTS * DOWN);
    g.ssd_slots_gpu = ds4_gpu_tensor_alloc(2 * K * sizeof(int32_t));
    g.ssd_guess_logits = ds4_gpu_tensor_alloc(2 * NE * sizeof(float));
    g.ssd_slot_key = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_slot_lru = xcalloc(SLOTS, sizeof(uint64_t));
    g.ssd_lru_prev = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_lru_next = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_layer_slot = xmalloc(3 * NE * sizeof(int32_t));
    g.ssd_worth = xcalloc(3 * NE, sizeof(double));
    g.ssd_rank = xmalloc(SLOTS * sizeof(*g.ssd_rank));
    g.ssd_top_idx_host = xmalloc(2 * K * sizeof(int32_t));
    g.ssd_slots_host = xmalloc(2 * K * sizeof(int32_t));
    g.ssd_early = xcalloc(M5_SSD_EARLY, sizeof(*g.ssd_early));
    for (uint32_t i = 0; i < M5_SSD_EARLY; i++) g.ssd_early[i].slot = -1;
    for (int i = 0; i < 3 * NE; i++) g.ssd_layer_slot[i] = -1;
    /* A full cache, oldest slot first: two experts the GPU is using, one that
     * layer 1 already has, then experts of layers 0 and 2. */
    for (int s = 0; s < SLOTS; s++) {
        const int il = s == 2 ? 1 : s < 16 ? 0 : 2, e = s == 2 ? 0 : s % NE;
        g.ssd_slot_key[s] = il << 16 | e;
        g.ssd_layer_slot[il * NE + e] = s;
        g.ssd_slot_lru[s] = s < 2 ? g.ssd_clock : 1;
        m5_ssd_lru_insert_head(&g, s);
    }

    /* Layer 1 will probably choose 0 (in RAM), 3, 5 and 9 (9 for one row only). */
    float *logits = ds4_gpu_tensor_contents(g.ssd_guess_logits);
    memset(logits, 0, 2 * NE * sizeof(float));
    logits[0] = logits[NE] = 9;
    logits[3] = logits[NE + 3] = 8;
    logits[5] = logits[NE + 5] = 7;
    logits[9] = 6;
    m5_ssd_early_start(&g, &m, &l, 1, 2);
    assert(g.ssd_predicted == 3);
    for (int s = 0; s < 3; s++) assert(g.ssd_slot_key[s] >= 0);  /* in use, or layer 1's */
    int32_t taken[3], n = 0;
    for (uint32_t i = 0; i < M5_SSD_EARLY; i++) {
        const m5_ssd_early *a = &g.ssd_early[i];
        if (a->slot < 0) continue;
        assert(n < 3 && a->layer == 1 && g.ssd_layer_slot[NE + a->expert] < 0);
        assert(g.ssd_slot_key[a->slot] < 0 && g.ssd_slot_lru[a->slot] == UINT64_MAX);
        taken[n++] = a->slot;
    }
    assert(n == 3 && taken[0] != taken[1] && taken[1] != taken[2] && taken[0] != taken[2]);

    /* The router takes 0, 3 and 5 as guessed, 12 instead of 9. */
    const int32_t real[2 * K] = {3, 0, 12, 5, 5, 3, 0, 12};
    memcpy(g.ssd_top_idx_host, real, sizeof(real));
    assert(m5_ssd_prepare_layer_from_host(&g, &l, 1, 2, NULL, NULL, NULL));
    assert(g.ssd_useful == 2 && g.ssd_misses == 1);
    const uint8_t *u = ds4_gpu_tensor_contents(g.ssd_up_pool), *d = ds4_gpu_tensor_contents(g.ssd_dn_pool);
    for (int i = 0; i < 2 * K; i++) {
        const int32_t s = g.ssd_slots_host[i];
        assert(s == g.ssd_layer_slot[NE + real[i]] && g.ssd_slot_key[s] == (1 << 16 | real[i]));
        if (real[i] == 0) continue; /* was in RAM before the test */
        assert(u[s * UP] == real[i] && u[s * UP + UP - 1] == real[i]);
        assert(d[s * DOWN] == 100 + real[i] && d[s * DOWN + DOWN - 1] == 100 + real[i]);
    }
    assert(m5_ssd_early_end(&g, false));
    assert(g.ssd_layer_slot[NE + 9] < 0 && g.ssd_slot_key[g.ssd_lru_tail] < 0);
    for (uint32_t i = 0; i < M5_SSD_EARLY; i++) assert(g.ssd_early[i].slot < 0);

    /* The same guess, but its read fails: the pass fails and a retry reads again. */
    g.ssd_layer_slot[NE + 3] = g.ssd_slot_key[g.ssd_slots_host[0]] = -1;
    up.abs_offset = 1 << 20;
    m5_ssd_early_start(&g, &m, &l, 1, 1);
    assert(m5_ssd_early_find(&g, 1, 3));
    up.abs_offset = 0;
    assert(!m5_ssd_prepare_layer_from_host(&g, &l, 1, 1, NULL, NULL, NULL));
    assert(g.ssd_layer_slot[NE + 3] < 0);
    assert(m5_ssd_prepare_layer_from_host(&g, &l, 1, 1, NULL, NULL, NULL));
    assert(u[g.ssd_layer_slot[NE + 3] * UP] == 3);
    assert(m5_ssd_early_end(&g, false));

    fclose(f);
    m5_graph_free(&g);
    ds4_gpu_cleanup();
    g_ds4_m5 = cfg;
    g_ds4_shape = saved;
    puts("m5 decode read-ahead: ok");
}

/* Experts read by several threads, in pieces, from one drive or two. Expert e of layer
 * il is filled with il * NE + e in the model, with 128 more in the copy, so that a byte
 * tells where it came from. */
static void test_m5_reads(void) {
    enum { NE = 16, LAYERS = 2, SLOTS = 24, UP = 5000, DOWN = 3000, EXPERT = UP + DOWN };
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    assert(DS4_N_EXPERT == NE && ds4_gpu_init());
    FILE *f = tmpfile(), *copy = tmpfile();
    uint8_t line[NE * UP];
    ds4_tensor up[LAYERS], down[LAYERS];
    ds4_layer_weights l[LAYERS];
    for (int il = 0; il < LAYERS; il++) {
        up[il] = (ds4_tensor){.abs_offset = il * NE * EXPERT};
        down[il] = (ds4_tensor){.abs_offset = il * NE * EXPERT + NE * UP};
        l[il] = (ds4_layer_weights){.ffn_up_exps = &up[il], .ffn_down_exps = &down[il]};
        for (int part = 0; part < 2; part++) {
            const int bytes = part ? DOWN : UP;
            for (int i = 0; i < NE * bytes; i++) line[i] = il * NE + i / bytes;
            assert(fwrite(line, bytes, NE, f) == NE);
            for (int i = 0; i < NE * bytes; i++) line[i] |= 128;
            /* The copy ends inside layer 1, like a drive that goes away. */
            if (!il) assert(fwrite(line, bytes, NE, copy) == NE);
        }
    }
    assert(fflush(f) == 0 && fflush(copy) == 0);
    ds4_m5_gpu_graph g = {.ssd_streaming = true, .ssd_direct_fd = -1, .ssd_fd = fileno(f), .ssd_copy_fd = fileno(copy),
        .ssd_n_slots = SLOTS, .ssd_free_next = SLOTS, .ssd_up_exp_bytes = UP, .ssd_dn_exp_bytes = DOWN};
    g.ssd_up_pool = ds4_gpu_tensor_alloc(SLOTS * UP);
    g.ssd_dn_pool = ds4_gpu_tensor_alloc(SLOTS * DOWN);
    g.ssd_slot_key = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_slot_lru = xcalloc(SLOTS, sizeof(uint64_t));
    g.ssd_lru_prev = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_lru_next = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_layer_slot = xmalloc(LAYERS * NE * sizeof(int32_t));
    g.ssd_top_idx_host = xmalloc(NE * sizeof(int32_t));
    uint8_t *u = ds4_gpu_tensor_contents(g.ssd_up_pool), *d = ds4_gpu_tensor_contents(g.ssd_dn_pool);

    /* Only the copy's thread: layer 0 comes from the copy, layer 1 from the model. */
    m5_ssd_read r[SLOTS];
    g.ssd_io = m5_io_open(0, 1);
    g.ssd_io->piece = 999;
    for (int s = 0; s < SLOTS; s++) m5_ssd_read_start(&g, &r[s], &l[s / NE], s / NE, s % NE, s, false);
    for (int s = 0; s < SLOTS; s++) {
        assert(m5_ssd_read_end(&r[s], false) && m5_ssd_read_end(&r[s], true));
        const uint8_t want = s < NE ? s | 128 : s;
        for (int i = 0; i < UP; i++) assert(u[s * UP + i] == want);
        for (int i = 0; i < DOWN; i++) assert(d[s * DOWN + i] == want);
    }
    /* A read that fails on both drives says so, and stops neither thread nor queue. */
    down[1].abs_offset = 1 << 30;
    m5_ssd_read_start(&g, &r[0], &l[1], 1, 0, 0, false);
    m5_ssd_read_end(&r[0], false);
    assert(!m5_ssd_read_end(&r[0], true));
    down[1].abs_offset = NE * EXPERT + NE * UP;
    m5_io_close(g.ssd_io);

    /* Guesses for layer 1 while layer 0 is in use. Whatever the threads had begun when
     * the router answers, an expert in the cache is whole, one that was asked for is
     * there or plainly missing, and a slot nobody wrote to keeps its expert. The slots
     * never used so far are taken in order: a gap would hand out one of them twice. */
    g.ssd_io = m5_io_open(3, 0);
    g.ssd_io->piece = 512;
    m5_ssd_ahead *a = xcalloc(1, sizeof(*a) + 2 * NE * sizeof(int32_t));
    int useful = 0, dropped = 0;
    for (int round = 0; round < 800; round++) {
        const int used = round / 2 % 2 ? NE : SLOTS; /* still filling up, or full */
        g.ssd_free_next = used;
        g.ssd_lru_head = g.ssd_lru_tail = -1;
        g.ssd_clock = 7;
        for (int i = 0; i < LAYERS * NE; i++) g.ssd_layer_slot[i] = -1;
        for (int s = used; s < SLOTS; s++) g.ssd_slot_key[s] = g.ssd_lru_prev[s] = g.ssd_lru_next[s] = -1;
        for (int s = 0; s < used; s++) { /* all of layer 0, half of it in use, and half of layer 1 */
            g.ssd_slot_key[s] = (s / NE) << 16 | s % NE;
            g.ssd_layer_slot[s] = s;
            g.ssd_slot_lru[s] = s % 2 ? 7 : 1;
            memset(u + s * UP, s, UP);
            memset(d + s * DOWN, s, DOWN);
            m5_ssd_lru_insert_head(&g, s);
        }
        for (int i = 0; i < 2 * NE; i++) a->ids[i] = (i * 5 + round) % NE;
        m5_ssd_ahead_start(&g, a, &l[1], 1, 2 * NE);
        assert(a->count == (used == SLOTS ? NE / 2 : NE)); /* the others are in the cache */
        if (round % 3 == 0) m5_ssd_read_end(&a->reads[round / 3 % (NE / 2)], round % 2);
        else for (int i = 0; i < round * 40; i++) __asm__ volatile("");
        uint32_t wanted = 0;
        for (int i = 0; i < NE; i++) wanted |= 1u << (g.ssd_top_idx_host[i] = (i * i + round) % NE);
        m5_ssd_ahead_finish(&g, a, NE);
        int mapped = 0;
        for (int s = 0; s < SLOTS; s++) {
            const int32_t key = g.ssd_slot_key[s];
            if (key < 0) { dropped += s < used; continue; }
            assert(s < (int)g.ssd_free_next);
            const int e = (key >> 16) * NE + (key & 0xffff);
            assert(g.ssd_layer_slot[e] == s && !(s < NE && s % 2 && e != s));
            for (int i = 0; i < UP; i++) assert(u[s * UP + i] == e);
            for (int i = 0; i < DOWN; i++) assert(d[s * DOWN + i] == e);
            if (e >= SLOTS) { assert(wanted >> (e - NE) & 1); useful++; }
            mapped++;
        }
        for (int i = 0; i < LAYERS * NE; i++) mapped -= g.ssd_layer_slot[i] >= 0;
        assert(mapped == 0);
        int listed = 0;
        for (int s = g.ssd_lru_head; s >= 0; s = g.ssd_lru_next[s]) listed++;
        assert(listed == (int)g.ssd_free_next);
    }
    assert(useful && dropped);
    free(a);
    fclose(f);
    fclose(copy);
    m5_graph_free(&g);
    ds4_gpu_cleanup();
    g_ds4_shape = saved;
    puts("m5 expert reads: ok");
}

/* A cache that keeps only the live weights, in pages, against a plain cache with
 * every expert in RAM: same bits for one row, two rows and a prompt, while the
 * experts take each other's pages, and after a read that fails. The live weights
 * are in a file of their own, or at the end of a GGUF without those experts. */
static void test_m5_paged_cache(bool single_file) {
    enum { NE = 16, K = 4, T = 32, LD = 256, FE = 2048, ROW = LD / 32 * 17, BANK = FE * ROW, SLOTS = 12, PAGES = 100 };
    assert(BANK == LD * (FE / 32 * 17));
    const ds4_shape saved = g_ds4_shape;
    const ds4_mistral5_cfg cfg = g_ds4_m5;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    g_ds4_shape.n_ff_exp = FE;
    g_ds4_m5.expert_latent_dim = LD;
    g_ds4_m5.sqrelu_clamp = 100;
    assert(DS4_N_EXPERT == NE && DS4_N_EXPERT_USED == K && ds4_gpu_init());

    /* Experts 0, 4, 8 and 12 have 90, 60, 30 and 100% of dead columns; a dead one may hold -0. */
    srand(118);
    uint8_t *disk = xmalloc(2 * NE * BANK);
    for (int i = 0; i < 2 * NE * BANK; i++) disk[i] = i % 17 ? rand() >> 8 : 0x78 | (rand() >> 8 & 7);
    static const int dead[] = {90, 60, 30, 100};
    for (int e = 0; e < NE; e += 4) {
        for (int c = 0; c < FE; c++) {
            if (rand() % 100 >= dead[e / 4]) continue;
            for (int r = 0; r < LD; r++)
                disk[(NE + e) * BANK + r * (FE / 32 * 17) + c / 32 * 17 + 1 + c % 16] &= c % 32 < 16 ? 0xf8 : 0x8f;
        }
    }
    FILE *f = tmpfile(), *live = tmpfile();
    assert(f && live && fwrite(disk, 2 * NE * BANK, 1, f) == 1 && fflush(f) == 0);
    ds4_tensor up = {.type = DS4_TENSOR_MXFP4}, down = {.type = DS4_TENSOR_MXFP4, .abs_offset = NE * BANK};
    const ds4_layer_weights l = {.ffn_up_exps = &up, .ffn_down_exps = &down};

    ds4_m5_gpu_graph g[2];
    for (int j = 0; j < 2; j++) {
        const uint32_t slots = j ? SLOTS : NE;
        g[j] = (ds4_m5_gpu_graph){.ssd_streaming = true, .ssd_direct_ptr = true, .ssd_direct_fd = -1, .live_fd = -1,
            .ssd_fd = fileno(f), .ssd_n_slots = slots, .ssd_up_exp_bytes = BANK, .ssd_dn_exp_bytes = BANK,
            .ssd_lru_head = -1, .ssd_lru_tail = -1};
        g[j].ssd_up_pool = ds4_gpu_tensor_alloc(j ? PAGES * (BANK / M5_PAGES) : NE * BANK);
        if (!j) g[j].ssd_dn_pool = ds4_gpu_tensor_alloc(NE * BANK);
        g[j].ssd_slots_gpu = ds4_gpu_tensor_alloc(T * K * 4);
        g[j].top_idx = ds4_gpu_tensor_alloc(T * K * 4);
        g[j].top_w = m5_alloc_f32(T * K);
        g[j].latent = m5_alloc_f32(T * LD);
        g[j].router_logits = ds4_gpu_tensor_alloc(NE * T * 4);
        g[j].rx = ds4_gpu_tensor_alloc(NE * 4);
        g[j].moe_h = m5_alloc_f32(T * K * FE);
        g[j].ffn_h = m5_alloc_f32(T * K * LD);
        g[j].routed_acc = m5_alloc_f32(T * LD);
        g[j].ssd_slot_key = xmalloc(slots * sizeof(int32_t));
        g[j].ssd_slot_lru = xcalloc(slots, sizeof(uint64_t));
        g[j].ssd_lru_prev = xmalloc(slots * sizeof(int32_t));
        g[j].ssd_lru_next = xmalloc(slots * sizeof(int32_t));
        g[j].ssd_layer_slot = xmalloc(NE * sizeof(int32_t));
        g[j].ssd_worth = xcalloc(NE, sizeof(double));
        g[j].ssd_rank = xmalloc(slots * sizeof(*g[j].ssd_rank));
        g[j].ssd_top_idx_host = ds4_gpu_tensor_contents(g[j].top_idx);
        g[j].ssd_slots_host = xmalloc(T * K * sizeof(int32_t));
        g[j].ssd_early = xcalloc(M5_SSD_EARLY, sizeof(*g[j].ssd_early));
        for (uint32_t i = 0; i < M5_SSD_EARLY; i++) g[j].ssd_early[i].slot = -1;
        for (uint32_t i = 0; i < slots; i++) g[j].ssd_slot_key[i] = -1;
        for (int i = 0; i < NE; i++) g[j].ssd_layer_slot[i] = -1;
    }
    ds4_m5_gpu_graph *p = &g[1];
    const uint32_t whole = single_file ? NE / 4 * 3 : NE;
    if (single_file) {
        for (int e = 0; e < 2 * NE; e++) assert(e % 4 == 0 || fwrite(disk + e * BANK, BANK, 1, live) == 1);
        p->live_base = 2 * whole * BANK;
        p->ssd_fd = fileno(live);
    }
    p->live_fd = single_file ? fileno(live) : dup(fileno(live));
    p->ssd_io = m5_io_open(2, 2);
    p->ssd_io->piece = 7000;
    p->live_index = xmalloc(NE * sizeof(int32_t));
    p->live_entry = xcalloc(NE / 4, sizeof(*p->live_entry));
    p->live_group = ds4_gpu_tensor_alloc(NE / 4 * (FE / 8) * sizeof(uint32_t));
    p->ssd_table = ds4_gpu_tensor_alloc(SLOTS * sizeof(m5_slot));
    p->ssd_slot_pages = xcalloc(SLOTS, 1);
    p->ssd_free_page = xmalloc(PAGES * sizeof(uint32_t));
    p->ssd_n_pages = p->ssd_n_free_pages = PAGES;
    for (int i = 0; i < PAGES; i++) p->ssd_free_page[i] = i * 7 % PAGES; /* scattered */
    uint64_t at = 0;
    uint16_t order[FE];
    uint8_t *packed = xmalloc(BANK);
    for (int e = 0; e < NE; e++) {
        p->live_index[e] = e % 4 ? -1 : e / 4;
        if (e % 4) continue;
        const uint8_t *weights = disk + (NE + e) * BANK;
        const uint32_t n = m5_live_groups(weights, LD, FE, (uint32_t *)ds4_gpu_tensor_contents(p->live_group) + e / 4 * (FE / 8), order);
        assert(e == 12 ? n == 0 : n > FE * (95u - dead[e / 4]) / 100 && n < FE * (105u - dead[e / 4]) / 100);
        m5_live_entry *a = &p->live_entry[e / 4];
        *a = (m5_live_entry){.key = e, .live = n, .offset = at};
        for (uint32_t r = 0; r < n; r++) assert(fwrite(disk + e * BANK + order[r] * ROW, ROW, 1, live) == 1);
        assert(m5_live_pack(weights, LD, FE, order, n, packed, false) && m5_live_pack(weights, LD, FE, order, n, packed, true));
        assert(fseek(live, (long)(p->live_base + m5_live_down(a, ROW)), SEEK_SET) == 0);
        assert(fwrite(packed, LD / 4 * m5_live_stride(FE, n), 1, live) == 1);
        at = (ftell(live) - p->live_base + M5_LIVE_ALIGN - 1) / M5_LIVE_ALIGN * M5_LIVE_ALIGN;
        assert(fseek(live, (long)(p->live_base + at), SEEK_SET) == 0);
        if (n) { packed[FE / 8] ^= 1; assert(!m5_live_pack(weights, LD, FE, order, n, packed, true)); }
    }
    free(packed);
    m5_live_places(p->live_index, 1, NE, single_file);
    assert(fflush(live) == 0);
    /* A second drive with the GGUF alone, gone after its first two thirds. */
    FILE *copy = tmpfile();
    struct stat st;
    assert(copy && fstat(p->ssd_fd, &st) == 0);
    uint8_t *gguf = xmalloc(st.st_size);
    assert(pread(p->ssd_fd, gguf, st.st_size, 0) == st.st_size && fwrite(gguf, st.st_size / 3 * 2, 1, copy) == 1 && fflush(copy) == 0);
    free(gguf);
    p->ssd_copy_fd = fileno(copy);

    for (int i = 0; i < T * LD; i++) {
        const float v = (float)(rand() % 2001 - 1000) / 500;
        for (int j = 0; j < 2; j++) ((float *)ds4_gpu_tensor_contents(g[j].latent))[i] = v;
    }
    for (int j = 0; j < 2; j++) assert(ds4_gpu_tensor_fill_f32(g[j].top_w, 0.25f, T * K));
    int failed = 0;
    for (int run = 0; run < 60; run++) {
        const uint32_t t = run % 3 == 2 ? T : 1 + run % 3, first = rand() % NE, step = 1 + 2 * (rand() % 8);
        const bool fail = run % 10 == 9;
        for (int j = 0; j < 2; j++) {
            for (uint32_t i = 0; i < t * K; i++) /* at most six experts, or the pages cannot hold them */
                g[j].ssd_top_idx_host[i] = (first + (i / K + i % K) % 6 * step) % NE;
            for (int again = 0; again < 2; again++) {
                const bool broken = j && fail && !again;
                bool up_done = false, ok;
                up.abs_offset = broken ? 1u << 30 : 0;
                down.abs_offset = (j ? whole : NE) * BANK;
                /* Whatever the last experts left there, NaN included, must not show. */
                memset(ds4_gpu_tensor_contents(g[j].moe_h), 0xff, T * K * FE * 4);
                assert(ds4_gpu_begin_commands());
                ok = m5_ssd_prepare_layer_from_host(&g[j], &l, 0, t, NULL, t <= 2 ? &up_done : NULL, NULL);
                if (ok && t == T) ok = ds4_gpu_qwen4_moe_build_lists_tensor(g[j].router_logits, g[j].rx, g[j].top_idx, T, K, NE, T) &&
                                       m5_grouped_experts(&g[j], NULL, &l, g[j].rx, T);
                if (ok && t < T) ok = (up_done || m5_ssd_up(&g[j], g[j].moe_h, g[j].latent, g[j].ssd_slots_gpu, up.type, t, K)) &&
                                      m5_ssd_down(&g[j], down.type, t);
                assert(ds4_gpu_end_commands());
                failed += !ok;
                assert(ok || broken);
                if (ok) break;
            }
        }
        if (t == T) assert(!memcmp(ds4_gpu_tensor_contents(g[0].ffn_h), ds4_gpu_tensor_contents(g[1].ffn_h), T * K * LD * 4));
        else assert(!memcmp(ds4_gpu_tensor_contents(g[0].routed_acc), ds4_gpu_tensor_contents(g[1].routed_acc), t * LD * 4));

        /* Every page has one owner, and every expert in RAM the pages it needs. */
        uint32_t owned = p->ssd_n_free_pages;
        bool seen[PAGES] = {0};
        const m5_slot *table = ds4_gpu_tensor_contents(p->ssd_table);
        for (uint32_t i = 0; i < p->ssd_n_free_pages; i++) seen[p->ssd_free_page[i]] = true;
        for (int i = 0; i < SLOTS; i++) {
            owned += p->ssd_slot_pages[i];
            for (int j = 0; j < p->ssd_slot_pages[i]; j++) seen[table[i].page[j]] = true;
            if (p->ssd_slot_key[i] >= 0)
                assert(p->ssd_layer_slot[p->ssd_slot_key[i]] == i && p->ssd_slot_pages[i] == m5_expert_pages(p, 0, p->ssd_slot_key[i]));
        }
        assert(owned == PAGES);
        for (int i = 0; i < PAGES; i++) assert(seen[i]);
        /* What the next expert finds after its live weights is NaN. */
        for (uint32_t i = 0; i < p->ssd_n_free_pages; i++)
            memset((uint8_t *)ds4_gpu_tensor_contents(p->ssd_up_pool) + p->ssd_free_page[i] * (BANK / M5_PAGES), 0xff, BANK / M5_PAGES);
    }
    /* Eight whole experts in one pass need 128 pages: an error, never a page taken from one of them. */
    static const int32_t many[2 * K] = {1, 2, 3, 5, 6, 7, 9, 10};
    memcpy(p->ssd_top_idx_host, many, sizeof(many));
    assert(!m5_ssd_prepare_layer_from_host(p, &l, 0, 2, NULL, NULL, NULL));
    assert(failed > 0 && p->ssd_misses > 60);

    free(disk);
    fclose(f);
    fclose(live);
    fclose(copy);
    for (int j = 0; j < 2; j++) {
        g[j].ssd_top_idx_host = NULL; /* the tensor's own memory */
        m5_graph_free(&g[j]);
    }
    ds4_gpu_cleanup();
    g_ds4_m5 = cfg;
    g_ds4_shape = saved;
    printf("m5 live weights in pages, %s: ok\n", single_file ? "one GGUF" : "two files");
}

/* The six inputs of a mixer in one launch give the bits of six. */
static void test_m5_q8_projections(void) {
    enum { COLS = 256, STRIDE = COLS / 32 * 34, BYTES = 65536 };
    assert(ds4_gpu_init());
    uint8_t *model = mmap(NULL, BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(model != MAP_FAILED);
    const uint32_t rows[] = {32, 16, 8, 4, 12, 16};
    uint64_t offsets[6], end = 0;
    ds4_gpu_tensor *out[6], *ref = m5_alloc_f32(64), *x = m5_alloc_f32(2 * COLS);
    assert(ref && x);
    for (int i = 0; i < 6; i++) {
        offsets[i] = end;
        end += rows[i] * STRIDE;
        out[i] = m5_alloc_f32(2 * rows[i]);
        assert(out[i]);
    }
    for (uint64_t j = 0; j < end; j += 34) {
        model[j] = 0;
        model[j+1] = 0x30;
        for (int b = 2; b < 34; b++) model[j+b] = (uint8_t)(j * 13 + b);
    }
    assert(ds4_gpu_set_model_map(model, BYTES));
    float *input = ds4_gpu_tensor_contents(x);
    for (int i = 0; i < 2 * COLS; i++) input[i] = sinf((i + 1) * 0.013f);
    for (unsigned n = 3; n <= 6; n += 3) for (unsigned t = 1; t <= 2; t++) {
        int rc = ds4_gpu_m5_project_q8_tensor(out, x, model, BYTES, offsets, rows, n, t, COLS);
        if (!ds4_gpu_device_is_m5_apple_silicon() || (t == 2 && getenv("DS4_METAL_MV_EXT_NSG") && !rc)) {
            assert(!rc);
            continue;
        }
        assert(rc == 1);
        for (unsigned i = 0; i < n; i++) {
            assert(ds4_gpu_qwen4_matmul_q8_0_tensor(ref, model, BYTES, offsets[i], COLS, rows[i], x, t));
            assert(!memcmp(ds4_gpu_tensor_contents(out[i]), ds4_gpu_tensor_contents(ref), t * rows[i] * sizeof(float)));
        }
    }
    offsets[1] += 32;
    assert(!ds4_gpu_m5_project_q8_tensor(out, x, model, BYTES, offsets, rows, 6, 1, COLS));
    for (int i = 0; i < 6; i++) ds4_gpu_tensor_free(out[i]);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(ref);
    ds4_gpu_cleanup();
    munmap(model, BYTES);
    puts("m5 joined projections: ok");
}

/* A prompt chunk computes the experts in RAM while the others are read: the
 * result must be that of one group, also after a read that fails. */
/* Which experts leave the cache first: the least used, in a window that fades. */
static void test_m5_keep_most_used(void) {
    enum { SLOTS = 40, NE = 16 };
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    ds4_m5_gpu_graph g = {.ssd_n_slots = SLOTS, .ssd_free_next = SLOTS, .ssd_clock = 5,
        .ssd_lru_head = -1, .ssd_lru_tail = -1};
    g.ssd_slot_key = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_slot_lru = xcalloc(SLOTS, sizeof(uint64_t));
    g.ssd_lru_prev = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_lru_next = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_worth = xcalloc(3 * NE, sizeof(double));
    g.ssd_rank = xmalloc(SLOTS * sizeof(*g.ssd_rank));
    assert(DS4_N_EXPERT == NE);

    /* Eight uses in a prompt are worth one after three half lives, and less than
     * one new use after that. A use in an answer is worth M5_SSD_ANSWER. */
    const uint32_t eight[NE] = {[1] = 8}, one[NE] = {[2] = 1}, answer[NE] = {[3] = 1};
    m5_ssd_count_uses(&g, 0, eight, 100);
    g.ssd_tokens = 2.9 * M5_SSD_HALF;
    m5_ssd_count_uses(&g, 0, one, 100);
    m5_ssd_count_uses(&g, 0, answer, 1);
    assert(g.ssd_worth[1] > g.ssd_worth[2] && g.ssd_worth[3] > g.ssd_worth[1]);
    assert(fabs(exp2(g.ssd_worth[3] - 2.9) - M5_SSD_ANSWER) < 0.2);
    g.ssd_tokens = 3.1 * M5_SSD_HALF;
    m5_ssd_count_uses(&g, 1, one, 100);
    assert(g.ssd_worth[NE + 2] > g.ssd_worth[1]);

    /* A full cache, some experts equally used, two in use now, one slot empty. */
    for (int round = 0; round < 200; round++) {
        g.ssd_lru_head = g.ssd_lru_tail = -1;
        for (int s = 0; s < SLOTS; s++) {
            g.ssd_slot_key[s] = (s / NE) << 16 | s % NE;
            g.ssd_worth[s] = (s * 7 + round * 13) % (round % 2 ? 5 : 41);
            g.ssd_slot_lru[s] = s == 4 || s == 33 ? g.ssd_clock : 1;
            m5_ssd_lru_insert_head(&g, s);
        }
        g.ssd_slot_key[20] = -1;
        m5_ssd_line_up(&g);
        assert(g.ssd_lru_tail == 20);
        double last = -1, lowest_left = 1e9;
        int n = 0;
        for (int32_t s = g.ssd_lru_tail; s >= 0; s = g.ssd_lru_prev[s], n++) {
            const double worth = s == 20 ? -1 : g.ssd_worth[s];
            if (n >= NE) { if (s != 4 && s != 33 && worth < lowest_left) lowest_left = worth; continue; }
            assert(s != 4 && s != 33 && worth >= last);
            last = worth;
        }
        assert(n == SLOTS && lowest_left >= last);
    }
    m5_graph_free(&g);
    g_ds4_shape = saved;
}

static void test_m5_ram_first(void) {
    enum { SLOTS = 32, NE = 16, K = 4, T = 64, D = 256, BYTES = D * (D / 32 * 17), OUT = T * K * D * 4 };
    const ds4_shape saved = g_ds4_shape;
    const ds4_mistral5_cfg cfg = g_ds4_m5;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    g_ds4_shape.n_ff_exp = g_ds4_m5.expert_latent_dim = D;
    g_ds4_m5.sqrelu_clamp = 100;
    assert(DS4_N_EXPERT == NE && DS4_N_EXPERT_USED == K && ds4_gpu_init());

    srand(112);
    uint8_t *disk = xmalloc(2 * NE * BYTES);
    for (int i = 0; i < 2 * NE * BYTES; i++) disk[i] = 0x70 | (rand() >> 8 & 15); /* no NaN scale */
    FILE *f = tmpfile();
    assert(f && fwrite(disk, 2 * NE * BYTES, 1, f) == 1 && fflush(f) == 0);
    ds4_tensor up = {.type = DS4_TENSOR_MXFP4}, down = {.type = DS4_TENSOR_MXFP4, .abs_offset = NE * BYTES};
    const ds4_layer_weights l = {.ffn_up_exps = &up, .ffn_down_exps = &down};

    ds4_m5_gpu_graph g = {.ssd_streaming = true, .ssd_direct_ptr = true, .ssd_direct_fd = -1,
        .ssd_fd = fileno(f), .ssd_n_slots = SLOTS, .ssd_up_exp_bytes = BYTES, .ssd_dn_exp_bytes = BYTES,
        .ssd_lru_head = -1, .ssd_lru_tail = -1};
    g.ssd_up_pool = ds4_gpu_tensor_alloc(SLOTS * BYTES);
    g.ssd_dn_pool = ds4_gpu_tensor_alloc(SLOTS * BYTES);
    g.ssd_slots_gpu = ds4_gpu_tensor_alloc(T * K * 4);
    g.ssd_split_counts = ds4_gpu_tensor_alloc(2 * m5_split_counts(T) * 4);
    g.top_idx = ds4_gpu_tensor_alloc(T * K * 4);
    g.latent = ds4_gpu_tensor_alloc(T * D * 4);
    g.router_logits = ds4_gpu_tensor_alloc(NE * T * 4);
    g.rx = ds4_gpu_tensor_alloc(NE * 4);
    g.moe_h = ds4_gpu_tensor_alloc(OUT);
    g.ffn_h = ds4_gpu_tensor_alloc(OUT);
    g.ssd_slot_key = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_slot_lru = xcalloc(SLOTS, sizeof(uint64_t));
    g.ssd_lru_prev = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_lru_next = xmalloc(SLOTS * sizeof(int32_t));
    g.ssd_layer_slot = xmalloc(NE * sizeof(int32_t));
    g.ssd_worth = xcalloc(NE, sizeof(double));
    g.ssd_rank = xmalloc(SLOTS * sizeof(*g.ssd_rank));
    g.ssd_top_idx_host = ds4_gpu_tensor_contents(g.top_idx);
    g.ssd_slots_host = xmalloc(T * K * sizeof(int32_t));
    g.ssd_early = xcalloc(M5_SSD_EARLY, sizeof(*g.ssd_early));
    for (uint32_t i = 0; i < M5_SSD_EARLY; i++) g.ssd_early[i].slot = -1;
    g.ssd_io = m5_io_open(3, 0);
    for (int i = 0; i < SLOTS; i++) g.ssd_slot_key[i] = -1;
    for (int i = 0; i < NE; i++) g.ssd_layer_slot[i] = -1;
    for (int i = 0; i < T * K; i++) g.ssd_top_idx_host[i] = (i / K * 3 + i % K * (1 + i / K % 5)) % NE;
    float *x = ds4_gpu_tensor_contents(g.latent);
    for (int i = 0; i < T * D; i++) x[i] = (float)(rand() % 2001 - 1000) / 500;

    /* Everything is missing, nothing is, half is, half is but a read fails, and again. */
    uint8_t *want = xmalloc(OUT), *pool = ds4_gpu_tensor_contents(g.ssd_up_pool);
    for (int run = 0; run < 5; run++) {
        for (int e = 1; run >= 2 && run <= 3 && e < NE; e += 2) {
            const int32_t s = g.ssd_layer_slot[e];
            memset(pool + s * BYTES, 0xff, BYTES);
            g.ssd_layer_slot[e] = g.ssd_slot_key[s] = -1;
        }
        bool split = false;
        const uint64_t misses = g.ssd_misses;
        memset(ds4_gpu_tensor_contents(g.ffn_h), 0, OUT);
        down.abs_offset = run == 3 ? 1u << 30 : NE * BYTES;
        assert(ds4_gpu_begin_commands());
        const bool ok = m5_ssd_prepare_layer_from_host(&g, &l, 0, T, NULL, NULL, &split);
        assert(ok == (run != 3) && split == (run >= 2));
        assert(g.ssd_misses - misses == (run == 0 ? NE : run == 1 ? 0 : NE / 2));
        ds4_gpu_tensor *rest = ds4_gpu_tensor_view(g.ssd_split_counts, m5_split_counts(T) * 4, m5_split_counts(T) * 4);
        if (ok && !split) assert(ds4_gpu_qwen4_moe_build_lists_tensor(g.router_logits, g.rx, g.top_idx, T, K, NE, T));
        if (ok) assert(m5_grouped_experts(&g, NULL, &l, split ? rest : g.rx, T));
        ds4_gpu_tensor_free(rest);
        assert(ds4_gpu_end_commands());
        if (run == 0) memcpy(want, ds4_gpu_tensor_contents(g.ffn_h), OUT);
        else if (ok) assert(!memcmp(want, ds4_gpu_tensor_contents(g.ffn_h), OUT));
    }
    bool zero = true;
    for (int i = 0; i < T * K * D; i++) zero &= ((float *)want)[i] == 0;
    assert(!zero);

    /* Two rows that need the same missing experts, 1 and 3: with the up products
     * started one matrix at a time, the results are those of one pass, also after
     * a read that fails. */
    const int32_t two[2 * K] = {1, 0, 2, 3, 3, 1, 4, 5};
    memcpy(g.ssd_top_idx_host, two, sizeof(two));
    for (int run = 0; run < 4; run++) {
        for (int e = 1; run < 3 && e <= 3; e += 2) g.ssd_layer_slot[e] = g.ssd_slot_key[g.ssd_layer_slot[e]] = -1;
        for (int i = 0; i < SLOTS; i++) if (g.ssd_slot_key[i] < 0) memset(pool + i * BYTES, 0xff, BYTES);
        bool up_done = false;
        const uint64_t misses = g.ssd_misses;
        assert(ds4_gpu_begin_commands());
        up.abs_offset = run == 2 ? 1u << 30 : 0;
        const bool ok = m5_ssd_prepare_layer_from_host(&g, &l, 0, 2, NULL, run ? &up_done : NULL, NULL);
        assert(ok == (run != 2) && up_done == (run == 1 || run == 3) && g.ssd_misses - misses == 2);
        if (!ok) {
            assert(ds4_gpu_end_commands() && g.ssd_layer_slot[1] < 0 && g.ssd_layer_slot[3] < 0);
            continue;
        }
        if (!up_done) assert(ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(g.moe_h, g.latent, g.ssd_slots_gpu,
                g.ssd_up_pool, up.type, 2, SLOTS, K, g.ssd_max_rows, D, D, g_ds4_m5.sqrelu_clamp));
        assert(ds4_gpu_end_commands());
        assert(m5_ssd_routes(&g, g.ssd_layer_slot[1], 2 * K) == (1u << 0 | 1u << 5));
        assert(m5_ssd_routes(&g, g.ssd_layer_slot[3], 2 * K) == (1u << 3 | 1u << 4));
        if (!run) memcpy(want, ds4_gpu_tensor_contents(g.moe_h), 2 * K * D * sizeof(float));
        else assert(!memcmp(want, ds4_gpu_tensor_contents(g.moe_h), 2 * K * D * sizeof(float)));
    }

    free(want);
    free(disk);
    fclose(f);
    g.ssd_top_idx_host = NULL; /* the tensor's own memory */
    m5_graph_free(&g);
    ds4_gpu_cleanup();
    g_ds4_m5 = cfg;
    g_ds4_shape = saved;
    puts("m5 experts in RAM first, two rows: ok");
}
#endif
/* The image encoder's threaded product must give the bits of the reference. */
static void test_m5_vis_mm(void) {
    enum { IN = 96, OUT = 70, TOK = 9 };
    static const uint32_t types[] = {DS4_TENSOR_BF16, DS4_TENSOR_F32, DS4_TENSOR_Q8_0};
    static const uint32_t tokens[] = {1, 7, 8, TOK};
    static float w[OUT * IN], x[TOK * IN], want[OUT], got[(TOK + 1) * OUT];
    uint32_t seed = 7;
    for (int i = 0; i < TOK * IN; i++) x[i] = (float)(seed = seed * 1664525u + 1013904223u) / 1e9f - 2.0f;
    for (int t = 0; t < 3; t++) {
        for (int i = 0; i < OUT * IN; i++) w[i] = (float)(seed = seed * 1664525u + 1013904223u) / 1e9f - 2.0f;
        uint8_t *b = (uint8_t *)w;
        if (types[t] == DS4_TENSOR_BF16)
            for (int i = 0; i < OUT * IN; i++) memmove(b + 2 * i, b + 4 * i + 2, 2);
        if (types[t] == DS4_TENSOR_Q8_0)
            for (int i = 0; i < OUT * IN / 32; i++) memcpy(b + 34 * i, &(uint16_t){(uint16_t)(0x3000 + i)}, 2);
        const ds4_model m = {.map = b, .size = sizeof(w)};
        const ds4_tensor a = {.type = types[t], .ndim = 2, .dim = {IN, OUT}};
        for (int c = 0; c < 4; c++) {
            for (int i = 0; i < (TOK + 1) * OUT; i++) got[i] = 42.0f;
            m5_vis_mm_mt(&m, &a, x, got, tokens[c]);
            for (uint32_t i = 0; i < tokens[c]; i++) {
                qwen4_ref_matvec(&m, &a, x + i * IN, want);
                assert(memcmp(want, got + i * OUT, sizeof(want)) == 0);
            }
            for (int i = 0; i < OUT; i++) assert(got[tokens[c] * OUT + i] == 42.0f);
        }
    }
    puts("m5 vision matrix product: ok");
}

int main(void) {
    /* sf-ablate(tests): the DeepSeek KV snapshot, GPT-2/Qwen tokenizer, GLM, DSpark
     * and Qwen sampling cases tested other models; the generic ones stay. */
    test_mistral5_area_patches();
    test_vision_prefix();
    test_vision_fingerprint_prefix();
    test_rewind();
    test_m5_mtp_rewind();
    test_m5_vis_mm();
#ifndef DS4_NO_GPU
    test_m5_greedy_scores();
    test_m5_keep_most_used();
    test_m5_read_ahead();
    test_m5_ram_first();
    test_m5_reads();
    test_m5_paged_cache(false);
    test_m5_paged_cache(true);
    test_m5_q8_projections();
#endif
    test_payload_tokens();
    puts("session state tests: ok");
    return 0;
}
