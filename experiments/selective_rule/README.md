# Choosing which operators to compute in FP32

Computing a whole model in FP32 on one GPU brings its logits closer to another vendor's BF16
logits, but costs time and memory. Computing only some operators in FP32 can keep most of the
gain. This experiment tests a rule that picks those operators **without access to the other
vendor's GPU**.

## Why a second execution on the same GPU can stand in for the other vendor

Write X for the exact (FP32) logits, A for this GPU's BF16 logits and R for the other vendor's
BF16 logits. The squared difference between the two vendors splits into

    ||A - R||^2 = a + r - 2c,   a = ||A - X||^2,  r = ||R - X||^2,  c = <A - X, R - X>

(`metrics.case_stats` reports a, r and c as `dec_a`, `dec_r`, `dec_c` when given `exact`
logits). Computing a set S of operators in FP32 changes A into A_S, which lowers a but also
lowers c, the rounding error both vendors share. Upcasting S helps only if
`a - a_S > 2 (c - c_S)`.

The shared part c comes from both executions rounding to the same BF16 format at the same
places. The rule therefore replaces the other vendor with a simulated second BF16 execution on
the same GPU, P: every matmul is computed by a Triton kernel that splits the reduction into
chunks of 32, adds the FP32 partial sums in reverse order and rounds once to BF16
(`crova.accsim`, `matmul_order: reverse-chunks-32`). P rounds at the same places as the native
execution but accumulates in another order, as another vendor's matrix units do.

## The rule

1. Compute J for FP32 against P, where J is the mean of the relative reductions of the logit
   MSE and the forward KL from native BF16. If J <= 0, keep BF16.
2. Otherwise start from the empty set and repeatedly add the operator type that most increases
   J of the set (measured by running the set), until the set reaches 90% of FP32's J or no type
   adds 0.02.

The selection reads only P. The other vendor's logits are used only to evaluate the chosen set.

## Running it

Reference logits from the other vendor are brought into crova's layout first:

    crova import-reference --config import.yaml      # output, model, eos_token_id, logits, prompts

Then, with GPUs listed in `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES`
(a job queue such as `gpu-pool` sets them per job):

    crova forward --config configs/llama.yaml --set 'references={}' \
        --set output=/tmp/crova-u1/llama/simulated --set matmul_order=reverse-chunks-32
    crova forward --config configs/llama.yaml --set 'references={}' \
        --set output=/tmp/crova-u1/llama/exact --set precision=sites --set sites=fp32
    python experiments/selective_rule/rule.py singles  --model llama --output runs/llama/u1 --time
    python experiments/selective_rule/rule.py select   --model llama --output runs/llama/u1
    python experiments/selective_rule/rule.py evaluate --model llama --output runs/llama/u1
    python experiments/selective_rule/rule.py report   --model llama --output runs/llama/u1

`singles` measures every operator type alone against both references. `select` applies the rule.
`evaluate` runs the chosen set and fixed comparison sets against the other vendor on responses
the selection did not see. `report` writes `report.json`, with 95% bootstrap intervals over
responses. Each stage resumes where it stopped. A stage spreads its settings over the visible
GPUs, one process per GPU.

Responses: Jais selects on its 200 development responses (prefix mode) and is evaluated on 1,200
held-out responses. Llama selects on half of its development responses (sorted case IDs at even
positions) and is evaluated on the other half. OLMoE uses all 128 for both, since the selection
never reads the other vendor.
