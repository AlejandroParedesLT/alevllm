import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from alevllm.utils.context import get_context

@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride: tl.constexpr,
    value_ptr,
    value_stride: tl.constexpr,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D:tl.constexpr
):
    idx=tl.program_id(0)
    slot=tl.load(slot_mapping_ptr+idx)
    if slot==-1: return
    key_offsets=idx*key_stride + tl.arange(0,D)
    value_offsets=idx*value_stride + tl.arange(0,D)
    # Loaded key value
    key=tl.load(key_ptr+key_offsets)
    value=tl.load(value_ptr+value_offsets)

    cache_offsets=slot*D+tl.arange(0,D)
    tl.store(k_cache_ptr+cache_offsets,key)
    tl.store(v_cache_ptr+cache_offsets,value)

def store_kvcache(key:torch.Tensor,value:torch.Tensor,k_cache:torch.Tensor,v_cache:torch.Tensor,slot_mapping:torch.Tensor):
    seq,num_heads,head_dim=key.shape
    D=num_heads*head_dim
    assert key.stride(-1)==1 and value.stride(-1)==1
    assert key.stride(1)==head_dim and value.stride(1)==head_dim
    assert k_cache.stride(1)==1 and v_cache.stride(1)==1
    assert k_cache.stride(0)==D and v_cache.stride(0)==D
    assert slot_mapping.numel()==seq
    # function[(parelel jobs launched)](call)
    store_kvcache_kernel[(seq,)](
        key_ptr=key,
        key_stride=key.stride(0),
        value_ptr=value,
        value_stride=value.stride(0),
        k_cache_ptr=k_cache,
        v_cache_ptr=v_cache,
        slot_mapping_ptr=slot_mapping,
        D=seq)
   

class SelfAttention(nn.Module):
    def __init__(
            self,
            num_heads,
            head_dim,
            scale,
            num_kv_heads
        ):
        super().__init__()
        self.num_heads=num_heads
        self.head_dim=head_dim
        self.scale=scale
        self.num_kv_heads=num_kv_heads
        self.k_cache=self.v_cache=torch.tensor([])

    def forward(self,q:torch.Tensor,k:torch.Tensor,v:torch.Tensor):
        context=get_context()
        k_cache,v_cache=self.k_cache,self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k,v,k_cache,v_cache,context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:
                k,v=k_cache,v_cache
        
            o=flash_attn_varlen_func(q,k,v,
                max_seqlen_q=context.max_seqlen_q,cu_seqlens_k=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k,cu_seqlens_q=context.cu_seqlens_k,
                softmax_scale=self.scale,causal=True,block_table=context.block_tables                         
            )
        else:
            o=flash_attn_with_kvcache(q.unsqueeze(1),k_cache,v_cache,
                cache_seqlens=context.context_lens,block_table=context.block_tables,
                softmax_scale=self.scale,causal=True
            )

        return o












####################################################################################
#### Manual implementation of flash attention
 
# @triton.jit
# def flash_attention_kernel(
#     Q:torch.Tensor,
#     k:torch.Tensor,
#     V:torch.Tensor,
#     O:torch.Tensor,
#     cu_seqlens_q_ptr,
#     scale,
#     num_heads:tl.constexpr,
#     num_kv_heads:tl.constexpr,
#     head_dim:tl.constexpr,
#     BLOCK_M:tl.constexpr,
#     BLOCK_N:tl.constexpr
#     ):
#     # Program IDs
#     start_m=tl.program_id(0) #block index
#     off_h=tl.program_id(1) # head index
#     seq_idx=tl.program_id(2) # Seq index

#     # Determine which KV head to use (for GQA)
#     kv_head_idx=off_h//(num_heads//num_kv_heads)

#     # Load sequence boundaries
#     seq_start=tl.load(cu_seqlens_q_ptr+seq_idx)
#     seq_end=tl.load(cu_seqlens_q_ptr+seq_idx+1)
#     seq_len=seq_end+seq_start

#     if start_m*BLOCK_M >=seq_len:
#         return
#     # Offset for this block of queries
#     offs_m=start_m*BLOCK_M + tl.arange(0,BLOCK_M)
#     offs_d=tl.arange(0,head_dim)

#     # Q pointer: Q with shape (tokens, num_heads, head_dim)
#     q_ptrs=Q+(seq_start+offs_m[:,None])*num_heads*head_dim * off_h*head_dim + offs_d[None,:]

#     # Load Q block
#     mask_m=offs_m<seq_len
#     q=tl.load(q_ptrs,mask=mask_m[:,None],other=0.0)

#     # Initialize output accumulators
#     l_i = tl.zeros([BLOCK_M],dtype=tl.float32)
#     m_i = tl.zeros([BLOCK_M],dtype=tl.float32)
#     acc = tl.zeros([BLOCK_M,head_dim],dtype=tl.float32)

#     num_blocks=tl.cdiv(seq_len,BLOCK_N)
#     # Loop over K,V blocks
#     for block_n in range(num_blocks):
#         start_n=block_n*BLOCK_N
#         offs_n=start_n+tl.arange(0,BLOCK_N)
#         # Mask for valid positions
#         mask_n=offs_n<seq_len

#         # K pointers
#         k_ptrs=K+(seq_start+offs_n[None,:])*num_kv_heads*head_dim+kv_head_idx*head_dim+offs_d[:,None]

#         # Load K block
#         k=tl.load(k_ptrs,mask=mask_n[None,:],other=0.0)

#         # Compute Q K^T
#         qk=tl.dot(q,k)
#         qk=qk*scale

#         # Apply causal mask: attent to positions that are less to current position
#         mask_causal=(offs_m[:,None]+seq_start)>=(offs_n[None,:]+seq_start)
#         qk=tl.where(mask_causal&mask_n[None,:], qk,-1e10)

#         # Online Softmax update
#         m_ij=tl.max(qk,axis=1)
#         m_i_new=tl.maximum(m_i,m_ij)
#         alpha=tl.exp(m_i-m_i_new)
#         p=tl.exp(qk-m_i_new[:,None])

#         # Rescale Previous accumulator
#         acc=acc*alpha[:,None]

#         # Load V block - shape (BLOCK_N,head_dim)
#         v_ptrs=V+(seq_start+offs_n[:,None])*num_kv_heads * head_dim + kv_head_idx*head_dim+offs_d[None,:]
#         v=tl.load(v_ptrs,mask=mask_n[:,None],other=0.0)
        
#         acc=acc+tl.dot(p.to(v.dtype),v)

#         # Normalizer
#         l_i=l_i*alpha + tl.sum(p,axis=1)
#         m_i=m_i_new

    
#     acc=acc/l_i[:,None]

#     o_ptrs=O+(seq_start+offs_m[:,None])*num_heads*head_dim + off_h*head_dim+offs_d[None,:]
#     tl.store(o_ptrs,acc.to(O.dtype.element_ty),mask=mask_m[:,None])

# def flash_attention_prefill(
#     q: torch.Tensor,
#     k: torch.Tensor,
#     v: torch.Tensor,
#     cu_seqlens: torch.Tensor,
#     scale: float,
#     num_heads: int,
#     num_kv_heads: int,
#     head_dim: int,
#     )->torch.Tensor:
#     # Contiguous
#     q=q.contiguous()
#     k=k.contiguous()
#     v=v.contiguous()

#     output=torch.empty_like(q)

#     # Conservative block sizes 
#     if head_dim<=64:
#         BLOCK_M=64
#         BLOCK_N=64
#     elif head_dim<=128:
#         BLOCK_M=32
#         BLOCK_N=32
#     else:
#         BLOCK_M=16
#         BLOCK_N=16
    
#     num_seq=cu_seqlens.shape[0]-1
#     seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
#     max_seq_len = seq_lens.max().item()  # Only .item() moves a scalar to CPU
#     grid = (triton.cdiv(max_seq_len, BLOCK_M), num_heads, num_seqs)
    
#     flash_attention_kernel[grid](
#         q, k, v, output,
#         cu_seqlens,
#         scale,
#         num_heads=num_heads,
#         num_kv_heads=num_kv_heads,
#         head_dim=head_dim,
#         BLOCK_M=BLOCK_M,
#         BLOCK_N=BLOCK_N,
#     )
    
#     return output


# @triton.jit
# def paged_attention_decode_kernel(
#     output_ptr,
#     query_ptr,
#     k_cache_ptr,
#     v_cache_ptr,
#     block_tables_ptr,
#     context_lens_ptr,
#     scale,
#     num_heads,
#     num_kv_heads,
#     head_dim,
#     block_size,
#     max_num_blocks,
#     BLOCK_N
# ):
#     # Processing kv_caching in chunks
#     batch_idx=tl.program_id(0)
#     head_idx=tl.program_id(1)

#     kv_head_idx=head_idx//(num_heads//num_kv_heads)

#     context_len=tl.load(context_lens_ptr+batch_idx)

#     offs_d=tl.arange(0,head_dim)
#     q_offset=batch_idx*num_heads*head_dim + head_idx*head_dim*offs_d
#     q = tl.load(query_ptr + q_offset)
#     # Accumulators
#     acc=tl.zeros([head_dim],dtype=tl.float32)
#     l_i=0.0
#     m_i=-1e10

#     max_chunks=tl.cdiv(max_num_blocks*block_size,BLOCK_N)

#     for chunk_idx in range(max_chunks):
#         token_start=chunk_idx*BLOCK_N

#         if token_start<context_len:

#             offs_n=token_start+tl.arange(0,BLOCK_N)
#             mask_n=offs_n<context_len

#             qk=tl.zeros([BLOCK_N],dtype=tl.float32)-1e10

#             for i in range(BLOCK_N):
#                 token_idx=token_start+i
#                 if token_idx<context_len:
#                     block_num=token_idx//block_size
#                     block_offset=token_idx%block_size

#                     if block_num<max_num_blocks:
#                         block_table_offset=batch_idx*max_num_blocks+block_num
#                         physical_block_idx=tl.load(block_tables_ptr+block_table_offset)

#                         if physical_block_idx!=-1:
#                             k_offset=(physical_block_idx*block_size*num_kv_heads*head_dim+
#                                       block_offset*num_kv_heads*head_dim+
#                                       kv_head_idx*head_dim+offs_d)
#                             k_vec=tl.load(k_cache_ptr+k_offset)

#                             score=tl.sum(q*k_vec)*scale

#                             mask_i=tl.arange(0,BLOCK_N)==i
#                             qk=tl.where(mask_i,score,qk)
                    
#             qk=tl.where(mask_n,qk,-1e10)

#             m_ij=tl.max(qk)
#             m_i_new=tl.maximum(m_i,m_ij)
#             alpha=tl.exp(m_i-m_i_new)
#             p=tl.exp(qk-m_i_new)

#             acc=acc*alpha
#             l_i=l_i*alpha

#             for i in range(BLOCK_N):
#                 token_idx=token_start+i
#                 if token_idx<context_len:
#                     block_num=token_idx//block_size
#                     block_offset=token_idx%block_size

#                     if block_num<max_num_blocks:
#                         block_table_offset=batch_idx*max_num_blocks+block_num
#                         physical_block_idx=tl.load(block_tables_ptr+block_table_offset)
#                         if physical_block_idx!=-1:
#                             v_offset=(physical_block_idx * block_size * num_kv_heads * head_dim +
#                                        block_offset * num_kv_heads * head_dim +
#                                        kv_head_idx * head_dim + offs_d)
#                             v_vec=tl.load(v_cache_ptr+v_offset)

#                             mask_i=tl.arange(0,BLOCK_N)==i
#                             weight=tl.sum(tl.where(mask_i,p,0.0))

#                             acc=acc+weight*v_vec
#                             l_i=l_i+weight
#             m_i=m_i_new
#         output=acc/l_i

#         output_offset=batch_idx*num_heads*head_dim + head_idx*head_dim+offs_d
#         tl.store(output_ptr+output_offset,output)