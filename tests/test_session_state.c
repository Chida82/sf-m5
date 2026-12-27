/* Exercise private session bookkeeping without loading a model. */
#include "../ds4.c"
#include <assert.h>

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
#endif
int main(void) {
    /* sf-ablate(tests): the DeepSeek KV snapshot, GPT-2/Qwen tokenizer, GLM, DSpark
     * and Qwen sampling cases tested other models; the generic ones stay. */
    test_vision_prefix();
    test_vision_fingerprint_prefix();
    test_rewind();
    test_m5_mtp_rewind();
#ifndef DS4_NO_GPU
    test_m5_greedy_scores();
#endif
    test_payload_tokens();
    puts("session state tests: ok");
    return 0;
}
