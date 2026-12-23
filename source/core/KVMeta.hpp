//
//  KVMeta.hpp
//  MNN
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef KVMeta_hpp
#define KVMeta_hpp

#include <vector>
#include <string>

namespace MNN {

struct KVMeta {
    enum {
        NoChange,
        PendingWrite,
        PendingRead
    } file_operation;
    size_t block = 4096;
    size_t previous = 0;
    size_t remove = 0;
    int* reserve = nullptr;
    int n_reserve = 0;
    size_t add = 0;
    std::string file_name = "";
    int file_flag = NoChange;
    int seqlen_in_disk = 0;
    int layer_index = 0;
    int layer_nums = 0;
    size_t prefix_session_id = 0;
    std::vector<int> reserveHost;
    // Attention scaling override (gemma4 uses 1.0 instead of 1/sqrt(head_dim))
    float attn_scale = 0.0f; // 0 means use default 1/sqrt(head_dim)
    // Verify block length for this forward; recurrent-state ops must defer their state update
    int spec_block = 0; // 0 means an ordinary prefill/decode
    // PlayTranslate: a snapshot of the linear-attention (gated delta rule)
    // state at one history position, for a caller that keeps a prefix (a
    // system prompt) and erases back to it before every turn. The recurrent
    // state folds every past token and cannot drop a span, so without this
    // such an erase replays the kept tokens (Llm::replayKeptHistory): correct,
    // at the cost of prefilling the prefix again on every turn. With it the
    // linear layers copy their state at the position once and copy it back on
    // each erase to that position.
    //   Snapshot: armed by Llm::snapshotLinearState(); each layer copies its
    //             state on the next forward, once per linear_snapshot_serial.
    //   Restore:  set by Llm::eraseHistory() for an erase back to
    //             linear_snapshot_at through the end of the history; each
    //             layer copies its state back on the forward that carries the
    //             erase (remove > 0).
    //   Noop:     nothing armed (never armed, Llm::reset(), or a replay that
    //             rebuilt the state and made the snapshot stale).
    // Any other partial erase keeps upstream's behaviour.
    enum LinearStateOp { LinearStateNoop = 0, LinearStateSnapshot = 1, LinearStateRestore = 2 };
    int linear_state_op = LinearStateNoop;
    size_t linear_snapshot_at = 0;
    unsigned linear_snapshot_serial = 0;
    int computeReverseSize() const {
        int sum = 0;
        for (int i=0; i<n_reserve; ++i) {
            int reserveUnit = reserve[2*i+1];
            if (reserveUnit <= 0) {
                // Invalid
                return -1;
            }
            sum += reserveUnit;
        }
        return sum;
    }
    void sync() {
        int revertNumber = 0;
        for (int i=0; i<n_reserve; ++i) {
            revertNumber += reserve[2*i+1];
        }
        previous = previous - remove + add + revertNumber;
        n_reserve = 0;
        reserve = nullptr;
        remove = 0;
        add = 0;
    }
};

} // namespace MNN
#endif // KVMeta_hpp
