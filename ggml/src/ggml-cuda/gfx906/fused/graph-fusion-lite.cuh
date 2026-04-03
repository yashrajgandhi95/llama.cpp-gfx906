#pragma once

// Lightweight graph fusion for GFX906 - decoupled from Q8 cache arena
// Fuses RMS_NORM → MUL → MUL_MAT patterns into single kernel launches
// Uses pool allocation instead of persistent arena (no cross-graph caching)

#include "norm-fused-q8-mmvq.cuh"
#include "../../common.cuh"
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <memory>

#if defined(GGML_USE_HIP) && GFX906_GRAPH_FUSION_ENABLED

// Cached fusion decision for a node
struct fusion_decision_lite {
    const ggml_tensor * mul_node;
    const ggml_tensor * mul_weight_src;
    int mul_weight_src_idx; // 0 or 1 - which src of MUL is the weight
};

// Thread-local cache of fusion decisions per graph
struct fusion_cache_lite {
    const ggml_cgraph * graph_ptr = nullptr;
    int n_nodes = 0;
    std::unordered_map<int, fusion_decision_lite> decisions;
};
static thread_local fusion_cache_lite g_fusion_cache_lite;

// Analyze graph for fusible patterns
static void analyze_graph_for_fusion_lite(ggml_cgraph * cgraph, int cc) {
    g_fusion_cache_lite.graph_ptr = cgraph;
    g_fusion_cache_lite.n_nodes = cgraph->n_nodes;
    g_fusion_cache_lite.decisions.clear();

    // Build consumer map
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<ggml_tensor *, int>>> consumer_map;
    for (int j = 0; j < cgraph->n_nodes; j++) {
        ggml_tensor * node = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; s++) {
            consumer_map[node->src[s]].push_back({node, s});
        }
    }

    for (int i = 0; i < cgraph->n_nodes - 1; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (node->op != GGML_OP_RMS_NORM) {
            continue;
        }

        ggml_tensor * rms_norm = node;
        ggml_tensor * mul = cgraph->nodes[i + 1];

        // Check pattern: RMS_NORM -> MUL
        if (mul->op != GGML_OP_MUL || (mul->src[0] != rms_norm && mul->src[1] != rms_norm)) {
            continue;
        }

        // Get all consumers of the MUL output
        auto it = consumer_map.find(mul);
        if (it == consumer_map.end()) {
            continue;
        }
        const auto & mul_consumers = it->second;

        // Check all consumers are quantized MUL_MAT operations using src[1]
        bool all_ok = true;
        int mat_count = 0;
        for (const auto & [consumer, src_idx] : mul_consumers) {
            if (consumer->op == GGML_OP_MUL_MAT && src_idx == 1 &&
                ggml_is_quantized(consumer->src[0]->type)) {
                mat_count++;
            } else {
                all_ok = false;
                break;
            }
        }

        if (mat_count < 1 || !all_ok) {
            continue;
        }

        // Verify types are F32
        if (rms_norm->src[0]->type != GGML_TYPE_F32 ||
            rms_norm->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            continue;
        }

        // Record fusion decision (MMVQ format — no layout restriction)
        fusion_decision_lite decision;
        decision.mul_node = mul;
        decision.mul_weight_src_idx = (mul->src[0] == rms_norm) ? 1 : 0;
        decision.mul_weight_src = mul->src[decision.mul_weight_src_idx];

        g_fusion_cache_lite.decisions[i] = decision;
    }
}

static inline bool is_fusion_cache_valid(const ggml_cgraph * cgraph) {
    return g_fusion_cache_lite.graph_ptr == cgraph &&
           g_fusion_cache_lite.n_nodes == cgraph->n_nodes;
}

// Fusion state per graph evaluation
struct graph_fusion_state {
    std::unordered_set<const ggml_tensor *> handled_mul_nodes;
    std::vector<std::unique_ptr<ggml_cuda_pool_alloc<char>>> fusion_buffers;

    void clear() {
        handled_mul_nodes.clear();
        fusion_buffers.clear();
    }
};

// Try to fuse RMS_NORM + MUL at node_idx
static inline bool try_rms_mul_mmq_fusion_lite(
    ggml_backend_cuda_context * cuda_ctx,
    ggml_cgraph * cgraph,
    int node_idx,
    graph_fusion_state & state,
    bool use_cuda_graph,
    bool cuda_graph_update_required
) {
    if (!is_fusion_cache_valid(cgraph)) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        analyze_graph_for_fusion_lite(cgraph, cc);
    }

    auto it = g_fusion_cache_lite.decisions.find(node_idx);
    if (it == g_fusion_cache_lite.decisions.end()) {
        return false;
    }

    // Skip during CUDA graph capture
    if (use_cuda_graph && cuda_graph_update_required) {
        return false;
    }

    const fusion_decision_lite & decision = it->second;

    ggml_tensor * rms_norm = cgraph->nodes[node_idx];
    const ggml_tensor * input = rms_norm->src[0];
    const int64_t ne10 = input->ne[0];
    const int64_t ne11 = input->ne[1];
    const int64_t ne12 = input->ne[2];
    const int64_t ne13 = input->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    // Allocate MMVQ-format Q8_1 buffer from pool
    const size_t nbytes_q8_1 = ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    auto pool_alloc = std::make_unique<ggml_cuda_pool_alloc<char>>();
    pool_alloc->alloc(cuda_ctx->pool(), nbytes_q8_1);
    char * buffer_ptr = pool_alloc->get();
    state.fusion_buffers.push_back(std::move(pool_alloc));

    // Execute fused kernel: RMS_NORM + MUL → Q8_1 (MMVQ format)
    const float * mul_weights = (const float *)decision.mul_weight_src->data;
    ggml_cuda_op_rms_norm_fused_q8_1_mmvq(
        *cuda_ctx, rms_norm, buffer_ptr,
        mul_weights, decision.mul_weight_src,
        ne10_padded, ne11);

    // Store the fused Q8_1 buffer in the Q8 activation cache.
    // When the MUL_MAT consumers run through normal MMVQ dispatch,
    // they'll find the cached Q8_1 data and skip re-quantization.
    // The MUL output pointer is what src1->data will point to in the consumers.
    const void * mul_output_data = decision.mul_node->data;

    // Store in the activation cache for ALL weight types that might consume it.
    // Different consumers may use different src0 types (Q4_K, Q6_K, etc.),
    // but the Q8_1 format from quantize_row_q8_1_cuda is the same regardless
    // of src0 type — the ds_layout differences only matter for MMQ format.
    // For MMVQ, block_q8_1 is always the same layout.
    // We store with a special "wildcard" src0_type to match any consumer.
    // Use GGML_TYPE_COUNT as wildcard.

    // Actually, the cache key is src1_data pointer and validates src0_type.
    // But different consumers have different src0_type (Q4_K vs Q6_K).
    // Solution: store one entry per consumer src0_type we expect.
    // For now, just store with the first consumer's type — consumers with
    // different src0_type will miss cache and quantize normally.
    // This still saves 1 quantize per layer (V proj reuses Q proj's quantization).

    // The MUL node's output data pointer will be src1->data for the MUL_MAT consumers
    if (mul_output_data != nullptr) {
        // Store for each possible consumer type — but we don't know them here.
        // Instead, store multiple entries with different src0_types.
        // Use GGML_TYPE_F32 as a special "any type" marker — we'll modify
        // the cache lookup to accept it.

        // Actually the simplest fix: store with src0_type=GGML_TYPE_COUNT (sentinel)
        // and make the cache lookup treat GGML_TYPE_COUNT as "match any"
        cuda_ctx->q8_activation_cache[mul_output_data] = {
            buffer_ptr, nbytes_q8_1, GGML_TYPE_COUNT, ne10_padded, ne11, ne12, ne13
        };
        // Keep the pool allocation alive
        cuda_ctx->q8_cache_pool_allocs.push_back(std::move(pool_alloc));
    } else {
        state.fusion_buffers.push_back(std::move(pool_alloc));
    }

    state.handled_mul_nodes.insert(decision.mul_node);

    return true;
}

// Check if a MUL node was handled by fusion (should be skipped)
static inline bool is_mul_handled_by_fusion_lite(graph_fusion_state & state, ggml_tensor * node) {
    if (node->op != GGML_OP_MUL) {
        return false;
    }
    return state.handled_mul_nodes.count(node) > 0;
}

static inline void clear_fusion_state_lite(graph_fusion_state & state) {
    state.clear();
}

#endif // GGML_USE_HIP && GFX906_GRAPH_FUSION_ENABLED
