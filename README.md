# Machine Learning on NVIDIA CMP

There exist NVIDIA CMP (Cryptocurrency Mining Processor) card series --  a specialised series of GPUs designed for Ethash mining. Inside, it they have full Ampere generation dice but throttled through VBIOS. 

Since Etherium switched to PoS algorithm, they are nearly useless in mining -- even the major card, CMP170HX, does not bring profit above the electricity costs. This is why they are sold on near-metal prices. I bought mine 90HX (crippled 3080) for 60\$ and CMP170HX (A100 dice!) for 160\$.

These devices will not work out of the box for any ML application (see details below). This post summarises my current findings oh when thy **can be applied** and how to achieve that.

Microbenchmarking code can be found [here](https://github.com/arabel1a/gpu-micro-bench). Llamacpp for is in progress.

#  TL;DR: 

What is known up to now:
* **Memory subsystem:** throughput/latencies remain completely untouched; L1 cache size is the same per SM as for non-mining GPU, L2 is restricted for CMP90HX to 2560KB(?) from 8MB, 170HX has full 32MB L2 cache. In-block and in-SM concurrency remains untouched.
* **TensorCores** are slowed down 16x and scheduler is restricted to launch 1 warp per SM, making them completely useless.
* **Fused Multiply Accumulate (FMA)** is thottled 8x, but can be replaced with FADD+FMUL on CMP170HX. On CMP90HX, any fp32 instructions are throttled 8x.
* **Dot Product Accumulate (DP4A)** is throttled on both card 16x, but can be replaced with native 4 multiplications, 6 additions, and 6 bit shifts. This means any quantization unpacking will be slow. Howerver, this possibly can be overcomed via packing weigths with 2x sparsity and using unthrottled DP2A.
### What may also work
* For 90HX, every fp32 accumulate will be slow -> no matmuls at all. I am not sure whether TF32 will work for that (in progress). One possible usage is to use Product Quantisation which effectively replaces matmuls with table lookups.
# LLamaCpp results for now
> Note, that they both mining cards still severely underutilize their memory bandwidth, meaning that they are in compute-bound decode. E.g. for 9BQ4 Qwen one may expect 1500GB/s / 4.5GB ~ 300tps on CMP170HX decode and ~200 tps for CMP90HX.

Qwen3.5-9B Q4
![](assets/qwen35__B_Q4_0.webp)
Bonsai-1bit-8B
![](assets/qwen3_8B_Q1_0_g128.webp)

# Memory subsystem

ca - cache all
cn - cache none
cg - cache global (L1 cleared, L2 used)


![](assets/lat_multi_cross.png)
![](assets/lat_single_cross.png)
![](assets/bw_cross_gpu.png)

![](assets/conc_block.png)
![](assets/conc_warp.png)

# Instructions microbenchmarking

| Op | CMP90HX ns/op | 2080S ns/op | CMP170HX ns/op | CMP90HX ratio | CMP170HX ratio |
|---|---|---|---|---|---|
| b32_and | 0.123 | 0.102 | 0.157 | 1.2x | 1.5x |
| b32_bfi | 0.131 | 0.114 | 0.168 | 1.1x | 1.5x |
| b32_brev | 1.186 | 0.951 | 1.514 | 1.2x | 1.6x |
| b32_clz | 1.624 | 1.346 | 2.074 | 1.2x | 1.5x |
| b32_cnot | 0.122 | 0.102 | 0.157 | 1.2x | 1.5x |
| b32_lop3 | 0.318 | 0.280 | 0.406 | 1.1x | 1.4x |
| b32_not | 0.123 | 0.102 | 0.157 | 1.2x | 1.5x |
| b32_or | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| b32_popc | 1.186 | 0.951 | 1.514 | 1.2x | 1.6x |
| b32_prmt | 0.314 | 0.280 | 0.400 | 1.1x | 1.4x |
| b32_shl | 0.453 | 0.406 | 0.578 | 1.1x | 1.4x |
| b32_shr | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| b32_xor | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| dp2a_hi_ss | 0.313 | 0.280 | 0.401 | 1.1x | 1.4x |
| dp2a_lo_ss | 0.314 | 0.280 | 0.401 | 1.1x | 1.4x |
| dp4a_ss | 4.450 | 0.280 | 5.681 | 15.9x | 20.3x |
| dp4a_su | 4.451 | 0.280 | 5.689 | 15.9x | 20.3x |
| dp4a_us | 4.451 | 0.280 | 5.681 | 15.9x | 20.3x |
| dp4a_uu | 4.451 | 0.280 | 5.682 | 15.9x | 20.3x |
| f16_abs | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| f16_add | 0.314 | 0.399 | 0.400 | 0.8x | 1.0x |
| f16_ex2 | 1.186 | 0.951 | 1.514 | 1.2x | 1.6x |
| f16_fma | 0.314 | 0.399 | 0.400 | 0.8x | 1.0x |
| f16_max | 0.313 | — | 0.400 | - | - |
| f16_min | 0.313 | — | 0.400 | - | - |
| f16_mul | 0.313 | 0.398 | 0.401 | 0.8x | 1.0x |
| f16_neg | 0.005 | 0.004 | 0.007 | 1.2x | 1.8x |
| f16_sub | 0.313 | 0.398 | 0.400 | 0.8x | 1.0x |
| f16_tanh | 1.186 | 0.951 | 1.514 | 1.2x | 1.6x |
| f16x2_abs | 0.122 | 0.102 | 0.157 | 1.2x | 1.5x |
| f16x2_add | 0.314 | 0.395 | 0.722 | 0.8x | 1.8x |
| f16x2_ex2 | 1.269 | 1.081 | 1.620 | 1.2x | 1.5x |
| f16x2_fma | 0.314 | 0.398 | 0.744 | 0.8x | 1.9x |
| f16x2_max | 0.313 | — | 0.400 | - | - |
| f16x2_min | 0.314 | — | 0.400 | - | - |
| f16x2_mul | 0.313 | 0.399 | 0.744 | 0.8x | 1.9x |
| f16x2_neg | 0.123 | 0.102 | 0.157 | 1.2x | 1.5x |
| f16x2_sub | 0.314 | 0.395 | 0.722 | 0.8x | 1.8x |
| f16x2_tanh | 1.269 | 1.081 | 1.620 | 1.2x | 1.5x |
| f32_abs | 0.152 | 0.102 | 0.157 | 1.5x | 1.5x |
| f32_add | 2.346 | 0.336 | 0.401 | 7.0x | 1.2x |
| f32_cos | 2.274 | 1.320 | 2.035 | 1.7x | 1.5x |
| f32_div_approx | 0.561 | 0.102 | 0.157 | 5.5x | 1.5x |
| f32_div_rn | 90.096 | 21.451 | 226.970 | 4.2x | 10.6x |
| f32_ex2 | 1.913 | 1.398 | 2.135 | 1.4x | 1.5x |
| f32_fma | 2.228 | 0.278 | 5.681 | 8.0x | 20.4x |
| f32_lg2 | 4.503 | 2.464 | 3.598 | 1.8x | 1.5x |
| f32_max | 0.313 | 0.278 | 0.400 | 1.1x | 1.4x |
| f32_min | 0.314 | 0.278 | 0.401 | 1.1x | 1.4x |
| f32_mul | 2.228 | 0.278 | 0.401 | 8.0x | 1.4x |
| f32_neg | 0.005 | 0.004 | 0.007 | 1.2x | 1.8x |
| f32_rcp_approx | 4.533 | 2.542 | 3.819 | 1.8x | 1.5x |
| f32_rcp_rn | 63.264 | 28.327 | 91.251 | 2.2x | 3.2x |
| f32_rsqrt | 4.503 | 2.464 | 3.598 | 1.8x | 1.5x |
| f32_sin | 2.274 | 1.320 | 2.035 | 1.7x | 1.5x |
| f32_sqrt_approx | 4.507 | 2.464 | 3.605 | 1.8x | 1.5x |
| f32_sqrt_rn | 73.479 | 18.991 | 90.818 | 3.9x | 4.8x |
| f32_sub | 2.228 | 0.278 | 0.401 | 8.0x | 1.4x |
| f32_tanh | 1.186 | 0.944 | 1.514 | 1.3x | 1.6x |
| s32_abs | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| s32_add | 0.344 | 0.308 | 0.462 | 1.1x | 1.5x |
| s32_add_cc | 0.344 | 0.308 | 0.462 | 1.1x | 1.5x |
| s32_addcc_addc | 0.821 | 0.730 | 1.049 | 1.1x | 1.4x |
| s32_bfe | 0.383 | 0.343 | 0.489 | 1.1x | 1.4x |
| s32_bfind | 1.186 | 0.951 | 1.514 | 1.2x | 1.6x |
| s32_div | 9.434 | 8.590 | 11.776 | 1.1x | 1.4x |
| s32_mad24_lo | 0.730 | 0.655 | 0.933 | 1.1x | 1.4x |
| s32_mad_hi | 0.670 | 0.592 | 0.866 | 1.1x | 1.5x |
| s32_mad_lo | 0.322 | 0.280 | 0.412 | 1.1x | 1.5x |
| s32_max | 0.318 | 0.280 | 0.406 | 1.1x | 1.4x |
| s32_min | 0.314 | 0.280 | 0.400 | 1.1x | 1.4x |
| s32_mul24_lo | 0.731 | 0.655 | 0.932 | 1.1x | 1.4x |
| s32_mul_hi | 0.999 | 0.908 | 1.276 | 1.1x | 1.4x |
| s32_mul_lo | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| s32_neg | 0.005 | 0.004 | 0.007 | 1.2x | 1.8x |
| s32_rem | 9.486 | 8.515 | 12.020 | 1.1x | 1.4x |
| s32_sad | 0.314 | 0.280 | 0.400 | 1.1x | 1.4x |
| s32_shr | 0.123 | 0.102 | 0.157 | 1.2x | 1.5x |
| s32_sub | 0.123 | 0.103 | 0.157 | 1.2x | 1.5x |
| s32_sub_cc | 0.122 | 0.103 | 0.157 | 1.2x | 1.5x |
| u32_add | 0.344 | 0.308 | 0.462 | 1.1x | 1.5x |
| u32_bfe | 0.383 | 0.343 | 0.489 | 1.1x | 1.4x |
| u32_div | 3.809 | 3.402 | 4.861 | 1.1x | 1.4x |
| u32_mad_lo | 0.322 | 0.280 | 0.412 | 1.1x | 1.5x |
| u32_max | 0.318 | 0.280 | 0.406 | 1.1x | 1.4x |
| u32_min | 0.314 | 0.280 | 0.401 | 1.1x | 1.4x |
| u32_mul_hi | 1.000 | 0.907 | 1.276 | 1.1x | 1.4x |
| u32_mul_lo | 0.123 | 0.102 | 0.157 | 1.2x | 1.5x |
| u32_rem | 3.704 | 3.309 | 4.728 | 1.1x | 1.4x |
| u32_sub | 0.123 | 0.102 | 0.157 | 1.2x | 1.5x |
# Roadmap
1. Tensor cores microbenchmarking
2. TF32 arithmetics microbenchmarking
3. GGUF re-packing into 2x16 bits from 4x8 bits per 32-bit block 
4. Verify that my current LLamaCPP patcing 
5. Maybe patch triton to enforce compilation without fma and dp4a
6. Product Quantization

