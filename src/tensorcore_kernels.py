"""BF16 inputs/outputs, FP32 Tensor Core accumulation; guarded opt-in only."""
import triton
import triton.language as tl


@triton.jit
def projection(X, W, O, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    rows = tl.program_id(0)*16 + tl.arange(0,16)
    cols = tl.program_id(1)*64 + tl.arange(0,64)
    kk = tl.arange(0,64)
    acc = tl.full((16,64), 0, tl.float32)
    for start in range(tl.cdiv(K,64)):
        k = start*64+kk
        a = tl.load(X+rows[:,None]*K+k[None,:], (rows[:,None]<M)&(k[None,:]<K), 0)
        b = tl.load(W+cols[None,:]*K+k[:,None], (cols[None,:]<N)&(k[:,None]<K), 0)
        acc = tl.dot(a,b,acc)
    tl.store(O+rows[:,None]*N+cols[None,:],acc.to(tl.bfloat16),
             (rows[:,None]<M)&(cols[None,:]<N))


@triton.jit
def feed_forward(X, W1, W3, O, M: tl.constexpr):
    rows = tl.program_id(0)*16 + tl.arange(0,16)
    cols = tl.program_id(1)*64 + tl.arange(0,64)
    kk = tl.arange(0,64)
    first = tl.full((16,64), 0, tl.float32)
    third = tl.full((16,64), 0, tl.float32)
    for start in range(12):
        k = start*64+kk
        x = tl.load(X+rows[:,None]*768+k[None,:],rows[:,None]<M,0)
        w1 = tl.load(W1+cols[None,:]*768+k[:,None])
        w3 = tl.load(W3+cols[None,:]*768+k[:,None])
        first = tl.dot(x,w1,first)
        third = tl.dot(x,w3,third)
    # Preserve the original linear -> BF16, SiLU -> BF16, product -> BF16.
    first = first.to(tl.bfloat16).to(tl.float32)
    third = third.to(tl.bfloat16).to(tl.float32)
    silu = (first/(1+tl.exp(-first))).to(tl.bfloat16).to(tl.float32)
    tl.store(O+rows[:,None]*2048+cols[None,:],(silu*third).to(tl.bfloat16),rows[:,None]<M)


def launch(name, tensors, batch):
    if name == 'ffn':
        return feed_forward[(triton.cdiv(batch,16),32)](*tensors,M=batch,num_warps=4,num_stages=3)
    x, weight, output = tensors
    return projection[(triton.cdiv(batch,16),triton.cdiv(weight.shape[0],64))](
        x,weight,output,M=batch,K=weight.shape[1],N=weight.shape[0],num_warps=4,num_stages=3)
