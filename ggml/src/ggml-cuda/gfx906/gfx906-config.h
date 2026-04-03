#pragma once

// GFX906 (Vega 20 / MI50) kernel configuration

#ifdef GGML_HIP_GFX906

// ============================================
// MMQ Kernel Configuration
// ============================================
#define GFX906_MMQ_NWARPS 2

// ============================================
// Q8 Cache Configuration
// ============================================
#define GFX906_KVQ_MOE_CACHE_ENABLED 0
// Layer-cycling: N cycles, slot size = TOTAL / N
#define GFX906_Q8_CACHE_TOTAL_SIZE      (128 * 1024 * 1024)  // Total cache size: 128MB
#define GFX906_Q8_CACHE_NUM_SLOTS       1                    // Number of cycles
#define GFX906_Q8_CACHE_LAYERS_PER_SLOT 1                    // 1 layer per slot

// ============================================
// Graph Fusion (RMS_NORM + MUL → Q8_1)
// ============================================
// Fuses RMS_NORM → MUL → MUL_MAT patterns into a single kernel launch.
// Decoupled from the Q8 cache - uses pool allocation for fusion buffers.
#define GFX906_GRAPH_FUSION_ENABLED 1

// ============================================
// ROPE Optimization
// ============================================
#define GFX906_ROPE_ENABLED 1

#endif // GGML_HIP_GFX906
