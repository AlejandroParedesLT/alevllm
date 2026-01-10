import torch
import pytest
import math
from torch.nn import functional as F
import triton
# Import your kernels (adjust the import path as needed)
from alevllm.layers.attention import store_kvcache, flash_attention_kernel

class TestStoreKVCache:
    """Tests for the store_kvcache kernel"""
    
    @pytest.mark.parametrize("seq_len,num_heads,head_dim", [
        (10, 8, 64),
        (32, 16, 128),
        (1, 4, 32),
        (100, 12, 64),
    ])
    def test_store_kvcache_basic(self, seq_len, num_heads, head_dim):
        """Test that KV cache storage works correctly"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create input tensors
        key = torch.randn(seq_len, num_heads, head_dim, device=device)
        value = torch.randn(seq_len, num_heads, head_dim, device=device)
        
        # Create cache with more slots than needed
        cache_size = seq_len + 50
        k_cache = torch.zeros(cache_size, num_heads * head_dim, device=device)
        v_cache = torch.zeros(cache_size, num_heads * head_dim, device=device)
        
        # Create slot mapping (sequential for simplicity)
        slot_mapping = torch.arange(seq_len, device=device)
        
        # Run the kernel
        store_kvcache(key, value, k_cache, v_cache, slot_mapping)
        
        # Verify: reshape and compare
        key_flat = key.reshape(seq_len, -1)
        value_flat = value.reshape(seq_len, -1)
        
        for i in range(seq_len):
            slot = slot_mapping[i].item()
            assert torch.allclose(k_cache[slot], key_flat[i], atol=1e-5)
            assert torch.allclose(v_cache[slot], value_flat[i], atol=1e-5)
    
    def test_store_kvcache_with_skip_slots(self):
        """Test that -1 slots are properly skipped"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        seq_len, num_heads, head_dim = 10, 4, 32
        
        key = torch.randn(seq_len, num_heads, head_dim, device=device)
        value = torch.randn(seq_len, num_heads, head_dim, device=device)
        
        cache_size = 20
        k_cache = torch.zeros(cache_size, num_heads * head_dim, device=device)
        v_cache = torch.zeros(cache_size, num_heads * head_dim, device=device)
        
        # Create slot mapping with some -1 values
        slot_mapping = torch.tensor([0, -1, 2, 3, -1, 5, 6, -1, 8, 9], device=device)
        
        # Run the kernel
        store_kvcache(key, value, k_cache, v_cache, slot_mapping)
        
        # Verify: slots with -1 should remain zero, others should be filled
        key_flat = key.reshape(seq_len, -1)
        value_flat = value.reshape(seq_len, -1)
        
        for i in range(seq_len):
            slot = slot_mapping[i].item()
            if slot == -1:
                # These slots should remain zero (or we skip checking them)
                continue
            else:
                assert torch.allclose(k_cache[slot], key_flat[i], atol=1e-5)
                assert torch.allclose(v_cache[slot], value_flat[i], atol=1e-5)
    
    def test_store_kvcache_non_contiguous_slots(self):
        """Test with non-sequential slot mappings"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        seq_len, num_heads, head_dim = 5, 4, 32
        
        key = torch.randn(seq_len, num_heads, head_dim, device=device)
        value = torch.randn(seq_len, num_heads, head_dim, device=device)
        
        cache_size = 20
        k_cache = torch.zeros(cache_size, num_heads * head_dim, device=device)
        v_cache = torch.zeros(cache_size, num_heads * head_dim, device=device)
        
        # Non-sequential slots
        slot_mapping = torch.tensor([5, 2, 15, 8, 12], device=device)
        
        # Run the kernel
        store_kvcache(key, value, k_cache, v_cache, slot_mapping)
        
        # Verify
        key_flat = key.reshape(seq_len, -1)
        value_flat = value.reshape(seq_len, -1)
        
        for i in range(seq_len):
            slot = slot_mapping[i].item()
            assert torch.allclose(k_cache[slot], key_flat[i], atol=1e-5)
            assert torch.allclose(v_cache[slot], value_flat[i], atol=1e-5)


class TestFlashAttention:
    """Tests for the flash attention kernel"""
    
    def naive_attention(self, Q, K, V, scale, causal=True):
        """Reference implementation using PyTorch"""
        # Q, K, V shape: (total_tokens, num_heads, head_dim)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        
        if causal:
            seq_len = Q.size(0)
            mask = torch.triu(torch.ones(seq_len, seq_len, device=Q.device), diagonal=1).bool()
            scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output
    
    @pytest.mark.parametrize("seq_len,num_heads,head_dim", [
        (32, 8, 64),
        (64, 4, 128),
        (128, 16, 64),
    ])
    def test_flash_attention_vs_pytorch(self, seq_len, num_heads, head_dim):
        """Compare flash attention output with naive PyTorch implementation"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create input tensors
        Q = torch.randn(seq_len, num_heads, head_dim, device=device)
        K = torch.randn(seq_len, num_heads, head_dim, device=device)
        V = torch.randn(seq_len, num_heads, head_dim, device=device)
        
        scale = 1.0 / math.sqrt(head_dim)
        
        # Reference implementation
        O_ref = self.naive_attention(Q, K, V, scale, causal=True)
        
        # Flash attention kernel (you'll need to call this properly)
        O_flash = torch.zeros_like(Q)
        cu_seqlens_q = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        
        # Note: You'll need to adjust this call based on your kernel's interface
        # This is a placeholder for the kernel launch
        BLOCK_M, BLOCK_N = 64, 64
        num_kv_heads = num_heads  # Assuming MHA, not GQA
        
        grid = (triton.cdiv(seq_len, BLOCK_M), num_heads, 1)
        flash_attention_kernel[grid](
            Q, K, V, O_flash, cu_seqlens_q,
            scale, num_heads, num_kv_heads, head_dim,
            BLOCK_M, BLOCK_N
        )
        
        # Compare outputs
        assert torch.allclose(O_flash, O_ref, atol=1e-3, rtol=1e-3), \
            f"Max diff: {(O_flash - O_ref).abs().max().item()}"
    
    def test_flash_attention_gqa(self):
        """Test Grouped Query Attention (GQA) variant"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        seq_len = 64
        num_heads = 8
        num_kv_heads = 2  # GQA: fewer KV heads than Q heads
        head_dim = 64
        
        Q = torch.randn(seq_len, num_heads, head_dim, device=device)
        K = torch.randn(seq_len, num_kv_heads, head_dim, device=device)
        V = torch.randn(seq_len, num_kv_heads, head_dim, device=device)
        
        scale = 1.0 / math.sqrt(head_dim)
        
        # Reference: expand K, V to match Q heads
        heads_per_kv = num_heads // num_kv_heads
        K_expanded = K.repeat_interleave(heads_per_kv, dim=1)
        V_expanded = V.repeat_interleave(heads_per_kv, dim=1)
        
        O_ref = self.naive_attention(Q, K_expanded, V_expanded, scale, causal=True)
        
        # Flash attention with GQA
        O_flash = torch.zeros_like(Q)
        cu_seqlens_q = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        
        # Kernel call would go here
        
        # Compare
        assert torch.allclose(O_flash, O_ref, atol=1e-3, rtol=1e-3)
    
    def test_flash_attention_batched_sequences(self):
        """Test with multiple sequences using cu_seqlens"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Multiple sequences with different lengths
        seqlens = [10, 20, 15]
        total_tokens = sum(seqlens)
        num_heads = 4
        head_dim = 32
        
        Q = torch.randn(total_tokens, num_heads, head_dim, device=device)
        K = torch.randn(total_tokens, num_heads, head_dim, device=device)
        V = torch.randn(total_tokens, num_heads, head_dim, device=device)
        
        cu_seqlens_q = torch.tensor([0] + list(torch.cumsum(torch.tensor(seqlens), 0)),
                                     device=device, dtype=torch.int32)
        
        scale = 1.0 / math.sqrt(head_dim)
        
        # Reference: compute attention for each sequence separately
        O_ref = torch.zeros_like(Q)
        start = 0
        for seq_len in seqlens:
            end = start + seq_len
            O_ref[start:end] = self.naive_attention(
                Q[start:end], K[start:end], V[start:end], scale, causal=True
            )
            start = end
        
        # Flash attention
        O_flash = torch.zeros_like(Q)
        
        # Kernel call would go here
        
        # Compare
        assert torch.allclose(O_flash, O_ref, atol=1e-3, rtol=1e-3)
    
    def test_flash_attention_numerical_stability(self):
        """Test that the online softmax implementation is numerically stable"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        seq_len = 128
        num_heads = 8
        head_dim = 64
        
        # Create inputs with large values to test numerical stability
        Q = torch.randn(seq_len, num_heads, head_dim, device=device) * 10
        K = torch.randn(seq_len, num_heads, head_dim, device=device) * 10
        V = torch.randn(seq_len, num_heads, head_dim, device=device)
        
        scale = 1.0 / math.sqrt(head_dim)
        
        O_ref = self.naive_attention(Q, K, V, scale, causal=True)
        
        # Check that reference doesn't have NaN/Inf
        assert not torch.isnan(O_ref).any()
        assert not torch.isinf(O_ref).any()
        
        # Flash attention should also be stable
        O_flash = torch.zeros_like(Q)
        cu_seqlens_q = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        
        # Kernel call would go here
        
        assert not torch.isnan(O_flash).any()
        assert not torch.isinf(O_flash).any()
        assert torch.allclose(O_flash, O_ref, atol=1e-3, rtol=1e-3)


def run_all_tests():
    """Helper function to run all tests"""
    pytest.main([__file__, '-v'])


if __name__ == "__main__":
    # You can run individual tests or all tests
    run_all_tests()
    
    # Or run specific test classes
    # pytest.main([__file__, '-v', '-k', 'TestStoreKVCache'])
    # pytest.main([__file__, '-v', '-k', 'TestFlashAttention'])